import os
os.environ['CUDA_VISIBLE_DEVICES']='0'

import sys
original_stdout = sys.stdout
original_stderr = sys.stderr

from datetime import datetime

from time import sleep
from random import randint
import random
import torch
import torch.nn as nn
import numpy as np
from matplotlib import pyplot as plt

from custom_src.utils.file_io import PathManager
from custom_src.models.vit_models import ViT
from custom_utils.launch import default_argument_parser
from custom_src.configs.config import get_cfg
from custom_src.models.build_model import build_model
from custom_src.engine.trainer import Trainer
from server import GMMA
from custom_utils.loader import prepare_caltech

from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

is_common = True
guidance = 'globalguide' if is_common else 'personguide'
def pre_setup(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    return cfg

def setup(args, cfg):
    # cfg = get_cfg()
    # cfg.merge_from_file(args.config_file)
    # cfg.merge_from_list(args.opts)
    # cfg.DIST_INIT_PATH = 'env://'
    output_dir = cfg.OUTPUT_DIR + cfg.ALGORITHM 
    lr = cfg.SOLVER.BASE_LR
    wd = cfg.SOLVER.WEIGHT_DECAY
    output_folder = os.path.join(
        cfg.DATA.NAME, f"seed_{cfg.SEED}_client_lr{lr}_wd{wd}_server_lr{args.lr}_wd{args.weight_decay}_NUMEPOCH=5_layer_shallow+10_20epoch_{guidance}_fold{cfg.FOLD}")
    count = 1
    while count <= cfg.RUN_N_TIMES:
        output_path = os.path.join(output_dir, output_folder, f"run{count}")
        # pause for a random time, so concurrent process with same setting won't interfere with each other. # noqa
        sleep(randint(3, 30))
        if not PathManager.exists(output_path):
            PathManager.mkdirs(output_path)
            cfg.OUTPUT_DIR = output_path
            break
        else:
            count += 1
    if count > cfg.RUN_N_TIMES:
        raise ValueError(
            f"Already run {cfg.RUN_N_TIMES} times for {output_folder}, no need to run more")
    cfg.freeze()
    return cfg

class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", buffering=1, encoding='utf-8')
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()
        
def tensor_to_one_hot(one_dim_tensor, device):
    one_dim_tensor = one_dim_tensor.long()
    num_classes = one_dim_tensor.max().item() + 1
    one_hot_labels = torch.nn.functional.one_hot(one_dim_tensor, num_classes=num_classes)
    one_hot_labels = one_hot_labels.float().to(device)
    return one_hot_labels
    
def cal_global_gd(client_mean, client_cov, client_length):
    """
    :param client_mean: 各参与方数据特征均值, 字典
    :param client_cov:  各参与方特征协方差矩阵，字典
    :param client_length: 各参与方各个类别数据量， 字典
    :return:
    """

    g_mean = []
    g_cov = []

    clients = list(client_mean.keys())
    for c in range(len(client_mean[clients[0]])):
        mean_c = np.zeros_like(client_mean[clients[0]][0])
        n_c = 0
        for k in clients:
            n_c += client_length[k][c]
        
        cov_ck = np.zeros_like(client_cov[clients[0]][0])
        mul_mean = np.zeros_like(client_cov[clients[0]][0])
        
        for k in clients:
            mean_ck = np.array(client_mean[k][c])
            mean_c += (client_length[k][c] / n_c) * mean_ck # 公式（3）
            mul_mean += ((client_length[k][c]) / (n_c - 1)) * np.dot(mean_ck[None, :].T, mean_ck[None, :])
            cov_ck += ((client_length[k][c] - 1) / (n_c - 1)) * np.array(client_cov[k][c])
        
        g_mean.append(mean_c)
        cov_c = cov_ck + mul_mean - (n_c / (n_c - 1)) * np.dot(mean_c[None, :].T, mean_c[None, :])

        g_cov.append(cov_c)

    return g_mean, g_cov
    
def train(cfg, args):
    log_file = Path(cfg.OUTPUT_DIR) / f"log_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = Logger(log_file)
    sys.stdout = logger
    sys.stderr = sys.stdout
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if cfg.SEED is not None:
        torch.manual_seed(cfg.SEED)
        np.random.seed(cfg.SEED)
        random.seed(0)
    assert torch.cuda.is_available()
    args.device = cfg.DEVICE
    device = f'cuda:{args.device}'
    # DataLoader
    print(f'Train Ratio: {cfg.DATA.TRAIN_RATIO}')
    # assert cfg.DATA.NAME in ["OfficeCaltech10", "DomainNet10", "Dermoscopic", "FiveDataset"]
    if cfg.DATA.NAME == "OfficeCaltech10":
        site, train_loaders, val_loaders, test_loaders = prepare_caltech(cfg) # B 3 224 224 
    
    client_samples = [len(i.dataset) for i in train_loaders]
    client_agg_weight = [i / sum(client_samples) for i in client_samples]

    # Use pFedPG or SingleVPT
    num_clients = len(train_loaders)
    mode = True if args.server_epoch > 1 else False
    print('pFedDP') if mode else print('SingleVPT')
    
    # Each Client have vpt
    clients = [build_model(cfg, device) for _ in range(num_clients)] # Freezed except prompt, head
    clients = [Trainer(cfg=cfg, model=clients[i], device=device, 
                       index=i, client_save_path=os.path.join(cfg.OUTPUT_DIR, f'client_{site[i]}')) 
                       for i in range(num_clients)]
    
    server_epochs = args.server_epoch


    aggregated_head = None
    for server_epoch in range(server_epochs):
        print('$$$'*10)
        print(f'Start server {server_epoch+1} / {server_epochs} training')
        
        if server_epoch == 0 and aggregated_head is None:
            global_head_wight, global_head_bias = clients[0].model.global_head.last_layer.weight, clients[0].model.global_head.last_layer.bias
        else:
            global_head_wight, global_head_bias = aggregated_head.weight, aggregated_head.bias
            
        heads = []
        # SOLVER.TOTAL_EPOCH : communication round
        for client_index, client in enumerate(clients):
            if mode:
                client.assign_global_head(global_head_wight, global_head_bias, is_global=True)
                
            print(f'Start client {site[client_index]} training')
            client.train_classifier(train_loader=train_loaders[client_index],
                                    val_loader=val_loaders[client_index],
                                    server_epoch=server_epoch+1)
            
            heads.append(clients[client_index].model.global_head.last_layer)
        
        # ===== GMM Agg模块 =====
        # 获取每个client的feature的mean和cov
        personalized_client_mean_dict, personalized_client_cov_dict = {}, {}
        common_client_mean_dict, common_client_cov_dict = {}, {}
        client_length_dict = {}
        for client_index, client in enumerate(clients):
            common_client_mean, common_client_cov, personalized_client_mean, personalized_client_cov, client_length = client.calculate_mean_cov(train_loader=train_loaders[client_index])
            
            common_client_mean_dict[client_index] = common_client_mean
            common_client_cov_dict[client_index] = common_client_cov
            
            personalized_client_mean_dict[client_index] = personalized_client_mean
            personalized_client_cov_dict[client_index] = personalized_client_cov
            client_length_dict[client_index] = client_length
        
        
        # 根据client feature mean & cov 计算global feature mean & cov
        if is_common:
            g_mean, g_cov = cal_global_gd(common_client_mean_dict, common_client_cov_dict, client_length_dict)
        else:
            g_mean, g_cov = cal_global_gd(personalized_client_mean_dict, personalized_client_cov_dict, client_length_dict)
        print("完成全局均值和协方差计算")
        
        # 生成虚拟特征
        retrain_vr = []
        label_retrain_vr = []
        eval_vr = []
        label_eval_vr = []
        for i in range(cfg.DATA.NUMBER_CLASSES):
            mean = np.squeeze(np.array(g_mean[i]))
            vr = np.random.multivariate_normal(mean, g_cov[i], cfg.SOLVER.NUM_VIR*2)
            retrain_vr.extend(vr.tolist()[:cfg.SOLVER.NUM_VIR])
            eval_vr.extend(vr.tolist()[cfg.SOLVER.NUM_VIR:])
            label_retrain_vr.extend([i]*cfg.SOLVER.NUM_VIR)
            label_eval_vr.extend([i]*cfg.SOLVER.NUM_VIR)
        print("完成虚拟特征生成")    

        # 转换为 GPU 张量
        retrain_vr = torch.from_numpy(np.array(retrain_vr)).float().to(device)
        label_retrain_vr = torch.from_numpy(np.array(label_retrain_vr)).long().to(device)
        eval_vr = torch.from_numpy(np.array(eval_vr)).float().to(device)
        label_eval_vr = torch.from_numpy(np.array(label_eval_vr)).long().to(device)

        # 转换为 one-hot 编码
        label_retrain_vr = tensor_to_one_hot(label_retrain_vr, device)
        label_eval_vr = tensor_to_one_hot(label_eval_vr, device)

        # 创建 TensorDataset
        train_dataset = TensorDataset(retrain_vr, label_retrain_vr)
        val_dataset = TensorDataset(eval_vr, label_eval_vr)
        server_train_loader = DataLoader(train_dataset, batch_size=20, drop_last=False, shuffle=True)
        server_val_loader = DataLoader(val_dataset, batch_size=1, drop_last=False, shuffle=False)
        # ===== GMM Agg模块 END=====
        
        # 初始化自适应学习器
        adaptive_learner = GMMA(heads, mode='layer', device=device)
        adaptive_learner.train_weights(server_train_loader, 
                                       server_val_loader, 
                                       epochs=100, 
                                       lr=1e-3)
        aggregated_head = adaptive_learner.combine_heads()
        # print("Optimized Weights:", W)
    
    print('END' * 10)
    print('All Training is ended')
    f = open(os.path.join(cfg.OUTPUT_DIR, 'val_test_acc.txt'), 'w')
    # f.write(f'Train ratio: {cfg.DATA.TRAIN_RATIO} \n')
    # f.write(f'Is this pFedHead?: {mode} \n')

    all_test_global = []
    all_test_personalized = []
    all_test_total = []
    for i, client in enumerate(clients):
        global_test_acc, personalized_test_acc, total_test_acc = client.eval_classifier(test_loaders[i], test=True)
        
        f.write(f'client_{site[i]} val total ((per_logits+glo_logits)/2]: {client.best_metric["acc_t"]} \n')
        f.write(f'client_{site[i]} best val at epoch: {client.best_metric["epoch"]} \n')
        f.write(f'client_{site[i]} val personalized: {client.best_metric["acc_p"]} \n')
        f.write(f'client_{site[i]} val global: {client.best_metric["acc_g"]} \n')
        
        f.write(f'client_{site[i]} total test: {total_test_acc} \n')
        f.write(f'client_{site[i]} global test: {global_test_acc} \n')
        f.write(f'client_{site[i]} personalized test: {personalized_test_acc} \n')
        f.write('==='*10 + '\n')

        print(f'client_{site[i]} total: {total_test_acc}')
        print(f'client_{site[i]} global: {global_test_acc}')
        print(f'client_{site[i]} personalized: {personalized_test_acc}')
        print('==='*10 + '\n')
        all_test_global.append(global_test_acc)
        all_test_personalized.append(personalized_test_acc)
        all_test_total.append(total_test_acc)
    
    f.write(f'Mean acc Total: {sum(all_test_total)/len(all_test_total)} \n')
    f.write(f'Mean acc Global: {sum(all_test_global)/len(all_test_global)} \n')
    f.write(f'Mean acc Personalized: {sum(all_test_personalized)/len(all_test_personalized)} \n')
    # plt.subplots_adjust(hspace=0.7)
    # plt.savefig(os.path.join(cfg.OUTPUT_DIR,'loss.png'))
    f.write(f'seed: {cfg.SEED} \n')
    f.close()
    
    sys.stdout = original_stdout
    sys.stderr = original_stderr
    logger.close()  # 关闭当前日志文件
    

def main(args):
    cfg = pre_setup(args)
    cfg.FOLD = cfg.SEED
    
    cfg = setup(args, cfg)
    train(cfg, args)
    
    # 清理 CUDA 显存
    torch.cuda.empty_cache()
    

if __name__ == '__main__':
    args = default_argument_parser().parse_args()
    # args.device = 0
    args.config_file = "custom_configs/office_caltech10.yaml"
    
    main(args)