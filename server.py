import torch
import torch.nn as nn
from functools import reduce
import math
from operator import mul
from torch.nn.modules.utils import _pair
from torch.utils.data import DataLoader
from typing import List, Tuple
import torch.optim as optim

class ReTrainModel(nn.Module):

    def __init__(self, config, hidden_dims=768,):
        super(ReTrainModel, self).__init__()

        #Layer 7  classifier layer
        self.classifier = nn.Linear(hidden_dims, config.DATA.NUMBER_CLASSES)

    def forward(self, input):

        return self.classifier(input)


class GMMA(nn.Module):
    def __init__(self, heads, device='cuda', mode='layer'):
        """
        自适应学习模块
        :param heads: List[nn.Module]，用户的 N 个分类头
        :param device: 计算设备 ('cuda' 或 'cpu')
        """
        super(GMMA, self).__init__()
        self.heads = nn.ModuleList(heads)  # N 个用户的分类头
        self.num_heads = len(heads)       # N
        self.device = device
        self.mode = mode
        self.input_dim = self.heads[0].weight.shape[0]
        self.output_dim = self.heads[0].weight.shape[1]
        
        if mode == 'layer':
            # 初始化权重 W
            self.weights = nn.Parameter(torch.ones(self.num_heads, device=self.device))  # 初始值全为 1
            self.weights = nn.Parameter(self.weights / self.weights.sum())  # 初始归一化
        elif 'parameter' in mode:
            # 初始化 Parameter-wise 权重 (分别加权每个头的 weight 和 bias)
            self.weights = nn.ParameterList([
                    nn.Parameter(torch.ones_like(head.weight, device=self.device) / len(heads)) for head in heads
            ])
            self.weights_bias = nn.ParameterList([
                nn.Parameter(torch.ones_like(head.bias, device=self.device) / len(heads)) for head in heads
            ])
            

    def forward(self, x):
        """
        前向传播：组合分类头生成加权输出
        :param x: 输入特征 (batch_size, feature_dim)
        :return: 加权分类头的输出 (batch_size, num_classes)
        """
        if self.mode == 'layer':
            # normalized_weights = torch.softmax(self.weights, dim=0)
            output = 0
            for i, head in enumerate(self.heads):
                output += self.weights[i] * head(x)  # 按权重组合每个头的输出
            return output
        elif 'parameter' in self.mode:
            # Parameter-wise 加权：对每个头的 weight 和 bias 进行加权
            agg_head_weight, agg_head_bias = torch.zeros_like(self.heads[0].weight), torch.zeros_like(self.heads[0].bias)
            for i, head in enumerate(self.heads):
                # 对每个分类头的 weight 和 bias 进行加权
                agg_head_weight += head.weight * self.weights[i]  # 对 weight 进行加权
                agg_head_bias += head.bias * self.weights_bias[i]    # 对 bias 进行加权

            agg_head = nn.Linear(self.input_dim, self.output_dim, bias=True)
            agg_head.weight.data = agg_head_weight
            agg_head.bias.data = agg_head_bias
            output = agg_head(x)
            return output

    def train_weights(self, train_loader, val_loader, epochs=10, lr=1e-3):
        """
        使用 train_loader 和 val_loader 自适应优化权重 W
        :param train_loader: 用于优化 W 的训练数据加载器
        :param val_loader: 用于验证性能的验证数据加载器
        :param epochs: 优化的迭代次数
        :param lr: 学习率
        :return: 最优权重 W 和最终组合分类头
        """
        if self.mode == 'layer':
            optimizer = optim.Adam([self.weights], lr=lr)  # 优化权重 W
        elif 'parameter' in self.mode:
            optimizer = optim.Adam(list(self.weights)+list(self.weights_bias), lr=lr)  # 优化权重 W
            
        loss_fn = nn.CrossEntropyLoss()               # 分类损失函数
        
        best_weights = None
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # ===== 训练阶段 =====
            self.train()
            train_loss = 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()

                # 组合分类头的输出
                outputs = self(inputs)
                
                # 计算损失并反向传播
                loss = loss_fn(outputs, labels)
                loss.backward()
                optimizer.step()

                # 累加训练损失
                train_loss += loss.item()

            if epoch % 10 == 0:
                # ===== 验证阶段 =====
                self.eval()
                val_loss = 0
                with torch.no_grad():
                    for inputs, labels in val_loader:
                        inputs, labels = inputs.to(self.device), labels.to(self.device)
                        outputs = self(inputs)
                        val_loss += loss_fn(outputs, labels).item()
                
                val_loss /= len(val_loader)
                print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {train_loss / len(train_loader)}, Val Loss: {val_loss}")

                # 保存最优权重
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    if self.mode == 'layer':
                        best_weights = self.weights.clone().detach()
                    elif 'parameter' in self.mode:
                        best_weights = [param.clone().detach() for param in self.weights]
                        best_bias_weights = [param.clone().detach() for param in self.weights_bias]
        
        # 设置最优权重
        if self.mode == 'layer':
            self.weights.data = best_weights
        elif 'parameter' in self.mode:
            for i in range(len(best_weights)):
                self.weights[i].data = best_weights[i]
                self.weights_bias[i].data = best_bias_weights[i]
        
        # # 返回最优权重和组合分类头
        # return self.weights, self
    
    def combine_heads(self):
        """
        组合所有分类头的权重和偏置，生成新的全局头
        :return: 全局分类头 (nn.Module)
        """
        if self.mode == 'layer':
            global_weight = 0
            global_bias = 0
            for i, head in enumerate(self.heads):
                global_weight += self.weights[i] * head.weight  # 权重组合
                global_bias += self.weights[i] * head.bias      # 偏置组合
        if self.mode == 'parameter':
            global_weight = 0
            global_bias = 0
            for i, head in enumerate(self.heads):
                global_weight += self.weights[i] * head.weight  # 权重组合
                global_bias += self.weights_bias[i] * head.bias      # 偏置组合
        # 构造新的分类头
        global_head = nn.Linear(self.heads[0].in_features, self.heads[0].out_features).to(self.device)
        global_head.weight.data = global_weight
        global_head.bias.data = global_bias
        return global_head