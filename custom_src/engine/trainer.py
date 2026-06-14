#!/usr/bin/env python3
"""
a trainer class
"""
from tqdm import tqdm
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from collections import defaultdict
import numpy as np
import copy

from fvcore.common.config import CfgNode
from fvcore.common.checkpoint import Checkpointer
from sklearn.metrics import f1_score, roc_auc_score, recall_score, confusion_matrix, matthews_corrcoef


from ..engine.evaluator import Evaluator
from ..solver.lr_scheduler import make_scheduler
from ..solver.optimizer import make_optimizer
from ..solver.losses import build_loss
from ..utils import logging
from ..utils.train_utils import AverageMeter, gpu_mem_usage

logger = logging.get_logger("visual_prompt")

class RegLoss(nn.Module):
    def __init__(self, cfg=None):
        super(RegLoss, self).__init__()

    def forward(self, classifier1, classifier2, kwargs=None):
        """
        计算两个 classifier 的权重矩阵的叉积，使得它们的权重尽量正交。
        
        Args:
            classifier1 (nn.Module): 第一个分类器，包含一个 `fc` 层。
            classifier2 (nn.Module): 第二个分类器，包含一个 `fc` 层。
            kwargs (dict): 可能包含的其他参数。

        Returns:
            torch.Tensor: 计算出的正交约束损失。
        """
        weight1 = classifier1.last_layer.weight  # shape: [num_classes, dim]
        weight2 = classifier2.last_layer.weight  # shape: [num_classes, dim]
        assert weight1.shape == weight2.shape, "两个 classifier 的权重矩阵形状不一致"

        loss_reg = torch.norm(weight1 @ weight2.T, p='fro')

        return loss_reg

class Trainer():
    """
    a trainer with below logics:

    1. Build optimizer, scheduler
    2. Load checkpoints if provided
    3. Train and eval at each epoch
    """
    def __init__(
        self,
        cfg: CfgNode,
        model: nn.Module,
        device: torch.device,
        index : int,
        client_save_path : str,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.device = device
        self.index = index # Identify which client
        self.train_loss_list = list()
        self.val_loss_list = list()
        
        self.global_val_acc_list = list()
        self.personalized_val_acc_list = list()
        self.total_val_acc_list = list()
        
        self.max_val_loss = 1e5
        self.best_metric = dict()
        self.best_metric['acc_g'] = 0
        self.best_metric['acc_p'] = 0
        self.best_metric['acc_t'] = 0
        self.client_save_path = client_save_path
        self.update = 0
        os.makedirs(self.client_save_path, exist_ok=True)

        # solver related
        self.optimizer = make_optimizer([self.model], cfg.SOLVER)
        self.scheduler = make_scheduler(self.optimizer, cfg.SOLVER)
        self.cls_criterion = build_loss(self.cfg)

        self.checkpointer = Checkpointer(
            self.model,
            save_dir=cfg.OUTPUT_DIR,
            save_to_disk=True
        )

        if len(cfg.MODEL.WEIGHT_PATH) > 0:
            # only use this for vtab in-domain experiments
            checkpointables = [key for key in self.checkpointer.checkpointables if key not in ["head.last_layer.bias",  "head.last_layer.weight"]]
            self.checkpointer.load(cfg.MODEL.WEIGHT_PATH, checkpointables)

        self.cpu_device = torch.device("cpu")

    def forward_one_batch(self, inputs, targets, is_train, global_protos=None):
        """Train a single (full) epoch on the model using the given
        data loader.

        Args:
            X: input dict
            targets
            is_train: bool
        Returns:
            loss
            outputs: output logits
        """
        # move data to device
        inputs = inputs.to(self.device, non_blocking=True)    # (batchsize, 2048)
        targets = targets.to(self.device, non_blocking=True)  # (batchsize, )

        # forward
        with torch.set_grad_enabled(is_train):
            global_features, global_outputs, personalized_features, personalized_outputs = self.model(inputs)  # (batchsize, num_cls)

            if self.cls_criterion.is_local() and is_train:
                self.model.eval()
                loss = self.cls_criterion(
                    global_outputs, targets, self.cls_weights,
                    self.model, inputs
                )
            elif self.cls_criterion.is_local():
                return torch.tensor(1), global_outputs
            else:
                #  === Training Loss V1 ===
                global_loss_prompt = self.cls_criterion(
                    global_outputs, targets, self.cls_weights)
                personalized_loss_prompt = self.cls_criterion(
                    personalized_outputs, targets, self.cls_weights)
                
                # loss_origin = self.cls_criterion(origin_outputs, targets, self.cls_weights)
                reg_loss = RegLoss(self.cfg)
                loss_reg = reg_loss(self.model.global_head, self.model.personalized_head)
                loss = 0.45*global_loss_prompt + 0.45*personalized_loss_prompt + 0.1*loss_reg
                # #  === Training Loss===
                
                # # === Ablation Training ====
                # loss = 0.5*global_loss_prompt + 0.5*personalized_loss_prompt

        # =======backward and optim step only if in training phase... =========
        if is_train:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return loss, global_outputs, personalized_outputs

    def forward_one_batch_global_prompt(self, inputs, targets, is_train, global_protos=None):
        """Train a single (full) epoch on the model using the given
        data loader.

        Args:
            X: input dict
            targets
            is_train: bool
        Returns:
            loss
            outputs: output logits
        """
        # move data to device
        inputs = inputs.to(self.device, non_blocking=True)    # (batchsize, 2048)
        targets = targets.to(self.device, non_blocking=True)  # (batchsize, )

        # forward
        with torch.set_grad_enabled(is_train):
            global_features, global_outputs, personalized_features, personalized_outputs = self.model(inputs)  # (batchsize, num_cls)

            if self.cls_criterion.is_local() and is_train:
                self.model.eval()
                loss = self.cls_criterion(
                    global_outputs, targets, self.cls_weights,
                    self.model, inputs
                )
            elif self.cls_criterion.is_local():
                return torch.tensor(1), global_outputs
            else:
                #  === Training Loss V1 ===
                global_loss_prompt = self.cls_criterion(
                    global_outputs, targets, self.cls_weights)

                loss = global_loss_prompt
                #  === Training Loss V1 ===

        # =======backward and optim step only if in training phase... =========
        if is_train:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        return loss, global_outputs, personalized_outputs

    def assign_global_head(self, global_head_weight, global_head_bias, is_global=True):
        if is_global:
            with torch.no_grad():
                self.model.global_head.last_layer.weight.copy_(global_head_weight)
                self.model.global_head.last_layer.bias.copy_(global_head_bias)
        else:
            with torch.no_grad():
                self.model.personalized_head.last_layer.weight.copy_(global_head_weight)
                self.model.personalized_head.last_layer.bias.copy_(global_head_bias)
        test = 1
        
        
    def train_classifier(self, train_loader, server_epoch, val_loader=None, global_protos=None):
        """
        Train a classifier using epoch
        """
        # save the model prompt if required before training
        self.model.eval()

        # setup training epoch params
        total_epoch = self.cfg.SOLVER.TOTAL_EPOCH

        best_epoch = -1
        # log_interval = self.cfg.SOLVER.LOG_EVERY_N

        losses = AverageMeter('Loss', ':.4e')
        # batch_time = AverageMeter('Time', ':6.3f')
        # data_time = AverageMeter('Data', ':6.3f')
        # TODO, Consider the F.crossentropy cls weight 
        self.cls_weights = None
        self.patience = 0  # if > self.cfg.SOLVER.PATIENCE, stop training

        print('==='*10)
        for epoch in range(total_epoch):
            # reset averagemeters to measure per-epoch results
            losses.reset()
            # batch_time.reset()
            # data_time.reset()
            self.update += 1
            lr = self.scheduler.get_last_lr()
            print(f'Training {epoch+1} / {total_epoch} epoch, with client {self.index}')

            # Enable training mode
            self.model.train()

            if server_epoch == 1:
                for images, labels in tqdm(train_loader):
                    train_loss, global_logits, personalized_logits = self.forward_one_batch(images, labels, is_train=True, global_protos=global_protos)
                    losses.update(train_loss.item(), images.shape[0])
                print(f'Training {epoch+1} loss: {losses.avg:3f}')
                
                self.model_eval(val_loader)
                self.model.train()
                # self.train_loss_list.append(losses.avg)
            else:
                for k, p in self.model.named_parameters():
                    if "global_prompt" not in k:
                        p.requires_grad = False
                for images, labels in tqdm(train_loader):
                    train_loss, global_logits, personalized_logits = self.forward_one_batch_global_prompt(images, labels, is_train=True, global_protos=global_protos)
                    losses.update(train_loss.item(), images.shape[0])
                print(f'Step 1: global prompt Training {epoch+1} loss: {losses.avg:3f}')
                
                self.model_eval(val_loader)
                self.model.train()
                
                for k, p in self.model.named_parameters():
                    p.requires_grad = False
                    if "personalized_prompt" in k or 'global_head' in k or 'personalized_head' in k:
                        p.requires_grad = True
                for images, labels in tqdm(train_loader):
                    train_loss, global_logits, personalized_logits = self.forward_one_batch(images, labels, is_train=True)
                    losses.update(train_loss.item(), images.shape[0])
                print(f'Step 2: Training {epoch+1} loss: {losses.avg:3f}')
                
                self.model_eval(val_loader)
                self.model.train()
                
                for k, p in self.model.named_parameters():
                    if "global_prompt" in k or "personalized_prompt" in k or 'global_head' in k or 'personalized_head' in k:
                        p.requires_grad = True
                        
                self.scheduler.step()
         
        # save the last checkpoints
        # if self.cfg.MODEL.SAVE_CKPT:
        #     Checkpointer(
        #         self.model,
        #         save_dir=self.cfg.OUTPUT_DIR,
        #         save_to_disk=True
        #     ).save("last_model")
        
    def model_eval(self, val_loader):
        # Enable eval mode
        self.model.eval()

        # eval at each epoch for single gpu training
        val_loss, global_val_acc, personalized_val_acc, total_val_acc = self.eval_classifier(val_loader, test=False)

        if total_val_acc > self.best_metric['acc_t']:
            best_epoch = self.update + 1 
            self.best_metric['acc_p'] = personalized_val_acc
            self.best_metric['epoch'] = best_epoch

            self.best_metric['acc_g'] = global_val_acc
            self.best_metric['acc_t'] = total_val_acc
            print(f'Best epoch {best_epoch}: best metric: {self.best_metric["acc_t"]:.3f}')

            self.patience = 0
            # if self.cfg.MODEL.SAVE_CKPT:
            #     out_path = os.path.join(
            #         self.cfg.OUTPUT_DIR, f"best_for_client{self.index}.pth")
            #     torch.save(self.model.parameters(), out_path)
            self.save_client_param()
        else:
            self.patience += 1
   
    @torch.no_grad()
    def calculate_mean_cov(self, train_loader):
        common_feature_dict = defaultdict(list)
        personalized_feature_dict = defaultdict(list)
        label_length_dict = defaultdict(int)
        for images, labels in train_loader:
            # move data to device
            images = images.to(self.device, non_blocking=True)    # (batchsize, 2048)
            labels = labels.to(self.device, non_blocking=True)  # (batchsize, )
            
            _, common_features, _, personalized_features = self.model.enc(images)

            
            for label, common_feature, personalized_feature in zip(labels, common_features, personalized_features):
                common_feature_dict[label.cpu().item()].append(common_feature.cpu().numpy())
                personalized_feature_dict[label.cpu().item()].append(personalized_feature.cpu().numpy())
                
                label_length_dict[label.cpu().item()] += 1
        common_feature_dict = dict(sorted(common_feature_dict.items(), key=lambda x: x[0]))
        personalized_feature_dict = dict(sorted(personalized_feature_dict.items(), key=lambda x: x[0]))
        label_length_dict = dict(sorted(label_length_dict.items(), key=lambda x: x[0]))
        assert len(common_feature_dict.keys()) == self.cfg.DATA.NUMBER_CLASSES  and len(personalized_feature_dict.keys()) == self.cfg.DATA.NUMBER_CLASSES # 判断10个类别时不是全
        
        common_class_feature_mean, common_class_feature_cov = [], []
        for key, value in common_feature_dict.items():
            common_class_feature_mean.append(np.mean(np.array(value), axis=0))
            common_class_feature_cov.append(np.cov(np.array(value).T, bias=1))
            
        personalized_class_feature_mean, personalized_class_feature_cov = [], []
        for key, value in personalized_feature_dict.items():
            personalized_class_feature_mean.append(np.mean(np.array(value), axis=0))
            personalized_class_feature_cov.append(np.cov(np.array(value).T, bias=1))
        return common_class_feature_mean, common_class_feature_cov, personalized_class_feature_mean, personalized_class_feature_cov, list(label_length_dict.values())
    
    @torch.no_grad()
    def save_prompt(self):
        # only save the prompt embed if below conditions are satisfied
        if self.cfg.MODEL.PROMPT.SAVE_FOR_EACH_EPOCH:
            if self.cfg.MODEL.TYPE == "vit" and "prompt" in self.cfg.MODEL.TRANSFER_TYPE:
                prompt_embds = self.model.enc.transformer.prompt_embeddings.cpu().numpy()
                out = {"shallow_prompt": prompt_embds}
                if self.cfg.MODEL.PROMPT.DEEP:
                    deep_embds = self.model.enc.transformer.deep_prompt_embeddings.cpu().numpy()
                    out["deep_prompt"] = deep_embds
                torch.save(out, os.path.join(
                    self.cfg.OUTPUT_DIR, f"prompt_{self.index}.pth"))

    
    @torch.no_grad()
    def eval_classifier(self, data_loader, test=False):
        """evaluate classifier"""
        if test:
            self.model.load_state_dict(torch.load(os.path.join(self.client_save_path, 'best_val.pth')))

        losses = AverageMeter('Loss', ':.4e')

        total = len(data_loader.dataset)

        all_targets = []
        all_preds_global = []
        all_preds_personal = []
        all_preds_total = []
        all_probs_global = []
        all_probs_personal = []
        all_probs_total = []

        acc_global = 0
        acc_personalized = 0
        acc_total = 0
        total_samples = 0

        for images, labels in data_loader:
            loss, global_outputs, personalized_outputs = self.forward_one_batch(images, labels, False)
            losses.update(loss.item(), images.shape[0])

            preds_global = torch.argmax(global_outputs, dim=1)
            preds_personal = torch.argmax(personalized_outputs, dim=1)
            preds_total = torch.argmax((global_outputs + personalized_outputs) / 2, dim=1)

            acc_global += torch.sum(preds_global.cpu() == labels.cpu()).item()
            acc_personalized += torch.sum(preds_personal.cpu() == labels.cpu()).item()
            acc_total += torch.sum(preds_total.cpu() == labels.cpu()).item()

            total_samples += images.shape[0]

            all_targets.append(labels.cpu())
            all_preds_global.append(preds_global.cpu())
            all_preds_personal.append(preds_personal.cpu())
            all_preds_total.append(preds_total.cpu())

            all_probs_global.append(torch.softmax(global_outputs, dim=1).cpu())
            all_probs_personal.append(torch.softmax(personalized_outputs, dim=1).cpu())
            all_probs_total.append(torch.softmax((global_outputs + personalized_outputs)/2, dim=1).cpu())

        all_targets = torch.cat(all_targets).numpy()
        all_preds_global = torch.cat(all_preds_global).numpy()
        all_preds_personal = torch.cat(all_preds_personal).numpy()
        all_preds_total = torch.cat(all_preds_total).numpy()

        all_probs_global = torch.cat(all_probs_global).numpy()
        all_probs_personal = torch.cat(all_probs_personal).numpy()
        all_probs_total = torch.cat(all_probs_total).numpy()

        global_val_acc = acc_global / total_samples
        personalized_val_acc = acc_personalized / total_samples
        total_val_acc = acc_total / total_samples

        if test:
            metrics_dict = {}

            for name, preds, probs, acc in [
                ('global', all_preds_global, all_probs_global, global_val_acc),
                ('personal', all_preds_personal, all_probs_personal, personalized_val_acc),
                ('total', all_preds_total, all_probs_total, total_val_acc)
            ]:
                # F1 (macro)
                f1 = f1_score(all_targets, preds, average='macro')

                # Sensitivity = Recall
                recall = recall_score(all_targets, preds, average='macro')

                # Specificity（针对多分类，取平均）
                cm = confusion_matrix(all_targets, preds)
                TN = np.diag(cm)
                FP = cm.sum(axis=0) - np.diag(cm)
                FN = cm.sum(axis=1) - np.diag(cm)
                TP = np.diag(cm)
                specificity = np.mean(TN / (TN + FP + 1e-12))

                try:
                    if probs.shape[1] == 2:
                        auc = roc_auc_score(all_targets, probs[:, 1])
                    else:
                        auc = roc_auc_score(all_targets, probs, multi_class='ovr')
                except:
                    auc = np.nan
                    
                try:
                    mcc = matthews_corrcoef(all_targets, preds)
                except:
                    mcc = np.nan

                metrics_dict[name] = {
                    'ACC': acc,
                    'F1': f1,
                    'AUC': auc,
                    'MCC': mcc, 
                    'Sensitivity': recall,
                    'Specificity': specificity
                }

            print("\n===== 🔍 Test Metrics =====")
            for k, v in metrics_dict.items():
                print(f"[{k}]  ACC: {v['ACC']:.6f}  "
                    f"F1: {v['F1']:.6f}  AUC: {v['AUC']:.6f}  "
                    f"MCC: {v['MCC']:.6f}  "
                    f"Recall: {v['Sensitivity']:.6f}  Spec: {v['Specificity']:.6f}")
            print("===========================\n")

            return global_val_acc, personalized_val_acc, total_val_acc

        self.global_val_acc_list.append(global_val_acc)
        self.personalized_val_acc_list.append(personalized_val_acc)
        self.total_val_acc_list.append(total_val_acc)
        self.val_loss_list.append(losses.avg)

        return self.val_loss_list[-1], self.global_val_acc_list[-1], self.personalized_val_acc_list[-1], self.total_val_acc_list[-1]
    
    @torch.no_grad()
    def calculate_accuracy(self, logits : torch.tensor, target : torch.tensor):
        target = target.cpu()
        logits = logits.cpu()
        logits = torch.argmax(logits, dim=1)
        return torch.sum(logits == target).item()
    
    @torch.no_grad()
    def initialize_prompt(self, client_specific_prompt : torch.tensor):
        cnt = 0
        self.initial_prompt = None
        client_specific_prompt = torch.unsqueeze(client_specific_prompt, dim=0)

        for key, param in self.model.named_parameters():
            if 'prompt' in key:
                assert param.shape == client_specific_prompt.shape
                param = client_specific_prompt.clone().detach()
                param.requires_grad = True
                self.initial_prompt = param.clone().detach()
                print('~~~'*10)
                print(f'Initialize client {self.index} prompt with server')
                cnt+=1
        assert cnt == 1

    @torch.no_grad()
    def calculate_delta_prompt(self):
        cnt = 0
        delta = None
        
        for key, param in self.model.named_parameters():
            if 'prompt' in key:
                delta = param - self.initial_prompt
                cnt += 1
        assert cnt == 1
        
        return delta
    
    @torch.no_grad()
    def save_client_param(self):
        torch.save(self.model.state_dict(), os.path.join(self.client_save_path, 'best_val.pth'))
        