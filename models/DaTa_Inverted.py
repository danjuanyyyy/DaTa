__all__ = ['Model']

# V60V7- 修改CI和CD策略 (相互调换)
# CD: 1dpatch - 2d embeding - timemixer - head
# CI:  head

import torch
import math
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np
from layers.RevIN import RevIN
from layers.ema import EMA

class SeriesDecomp(nn.Module):
    """时间序列分解组件：使用EMA提取趋势，剩余部分作为季节性成分"""

    def __init__(self, alpha):
        super(SeriesDecomp, self).__init__()
        self.ema = EMA(ema_alpha_init=alpha)

    def forward(self, x):
        # x: [Batch, Length, Channel]
        # 提取趋势成分（使用EMA）
        trend = self.ema(x)
        # 季节性成分 = 原始信号 - 趋势成分
        seasonal = x - trend
        return seasonal, trend

class DyT(nn.Module):
    def __init__(self, num_features, alpha_init):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        return x * self.weight + self.bias

class PatchEmbed(nn.Module):
    """
    使用2D卷积将时间序列数据嵌入为patch tokens。
    """

    def __init__(self, patch_size, nvals, embedding_dim, step, padding_layer):
        super().__init__()
        self.padding_patch_layer = padding_layer
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=embedding_dim,  # 输出通道即 embedding_dim
            kernel_size=(patch_size, nvals),
            stride=(step, nvals)
        )

    def forward(self, x):
        # x: [batch, seq_len, nvals]
        x = x.permute(0, 2, 1)  # [batch, nvals, seq_len] 为了方便 padding
        x = self.padding_patch_layer(x)
        x = x.permute(0, 2, 1)  # 换回 [batch, seq_len_padded, nvals]
        x = x.unsqueeze(1)  # [batch, 1, seq_len, nvals]
        # 应用2D卷积。
        x = self.conv(x)  # 输出形状: [batch, embedding_dim, num_patches, 1]
        x = x.squeeze(-1)
        # 调整为 [batch, num_patches, embedding_dim]
        x = x.permute(0, 2, 1)
        return x


class TrendBlock(nn.Module):
    def __init__(self, seq_len, pred_len, alpha_init, dropout=0.1):
        super().__init__()
        self.enhanced = nn.Sequential(
            nn.Linear(seq_len, pred_len * 2),
            nn.GELU(),
            nn.Linear(pred_len * 2, pred_len),
            DyT(pred_len, alpha_init),
        )

        self.baseline = nn.Sequential(
            nn.Linear(seq_len, pred_len),
            DyT(pred_len, alpha_init))
        # 添加门控机制
        # 修改：基于输入特征计算gate
        self.gate = nn.Sequential(
            nn.Linear(seq_len, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [batch, nvals, seq_len]
        base = self.baseline(x) 
        enhanced = self.enhanced(x)
        
        # 修改：基于原始输入计算gate
        gate = self.gate(x)  # [batch, nvals, pred_len]
        x = gate * enhanced + (1 - gate) * base
        return x

# 新增 TrendAccumulator 类，实现趋势累积逻辑

class TrendAccumulator(nn.Module):

    def __init__(self, configs, num_layers):

        super().__init__()

        self.layers = nn.ModuleList([
            TrendBlock(
                seq_len=configs.seq_len, 
                pred_len=configs.pred_len, 
                alpha_init=configs.alpha_init, 
                dropout=configs.dropout
            ) for _ in range(num_layers)
        ])
        self.pred_len = configs.pred_len
        self.nvals = configs.enc_in

    def forward(self, trend_x):
        # trend_x: [batch, nvals, seq_len]
        # 初始化累积张量，其形状为 [batch, nvals, pred_len]
        # 并确保其位于与输入张量相同的设备上
        accumulated_trend = torch.zeros(
            trend_x.shape[0], 
            self.nvals, 
            self.pred_len, 
            device=trend_x.device
        )

        for layer in self.layers:
            residual_pred = layer(trend_x)  # 每层都基于原始输入预测残差
            accumulated_trend = accumulated_trend + residual_pred
            
        return accumulated_trend


class MixBlock(nn.Module):
    def __init__(self, configs, patch_num, alpha_init, d_model):
        super().__init__()

        self.cross_time = nn.Sequential(
            DyT(patch_num, alpha_init),
            nn.Linear(patch_num, 2*patch_num),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(2*patch_num, patch_num)
        )


    def forward(self, x):
        # x 形状: [B, C, patch_num, d_model]
        # 需要先交换维度: [B, C, D, P]
        out = x.transpose(-1, -2) 
        out = self.cross_time(out)
        out = out.transpose(-1, -2) # 换回 [B, C, P, D]
        x = x + out
        return x


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.model = Backbone(configs)

    def forward(self, x, *args, **kwargs):
        x = self.model(x)
        return x


class Backbone(nn.Module):
    def __init__(self, configs, revin=True, affine=True, subtract_last=False):
        super().__init__()

        self.nvals = configs.enc_in
        self.lookback = configs.seq_len
        self.forecasting = configs.pred_len
        self.patch_size = configs.patch_len
        self.step = configs.stride
        self.kernel_size = configs.mixer_kernel_size
        self.alpha_init = configs.alpha_init
        self.d_model = configs.d_model
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.step)) 
        self.patch_num = int((self.lookback - self.patch_size) / self.step + 1) + 1
        # 添加EMA分解配置参数
        self.use_decomp = configs.use_decomp
        self.alpha = configs.alpha

        # 初始化EMA分解组件
        if self.use_decomp:
            self.decomposition = SeriesDecomp(alpha=self.alpha)
            self.trend_accumulator = TrendAccumulator(configs, configs.d_layers)
        self.patch_embed = PatchEmbed(
            patch_size=configs.patch_len,
            nvals=self.nvals,
            embedding_dim=configs.d_model,
            step=self.step,
            padding_layer=self.padding_patch_layer
        )
        # if configs.a < 1 or configs.a > self.patch_num:
        #     configs.a = self.patch_num
        self.dropout_p = configs.dropout
        self.dropout = nn.Dropout(self.dropout_p)
        self.head_dropout = configs.head_dropout
        self.depth = configs.e_layers
        self.W_P = nn.Linear(self.patch_size, self.d_model)

        self.Mixer_Block=MixBlock(configs, self.patch_num, configs.alpha_init, self.d_model)
        
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(self.patch_num * self.d_model, int(self.forecasting * 2)),
            nn.GELU(),
            nn.Dropout(self.head_dropout),
            nn.Linear(int(self.forecasting * 2), self.forecasting * self.nvals),
            nn.Dropout(self.head_dropout)
        ) #CD_head

        # RevIn
        self.revin = revin
        if self.revin: self.revin_layer = RevIN(self.nvals, affine=affine, subtract_last=subtract_last)

    def forward(self, x):
        bs = x.shape[0]
        nvars = x.shape[-1]
        if self.revin:
            x = self.revin_layer(x, 'norm')

        if self.use_decomp:
            # Decompose into seasonal and trend components
            seasonal_x, trend_x = self.decomposition(x)

            #  使用 PatchEmbed 隐式创建 Patch
            # PatchEmbed -> PatchMixer -> CD Head
            trend_x = self.patch_embed(trend_x)  #  Patch Embedding 输出形状: [batch, num_patches, d_model]
            trend_x = self.dropout(trend_x)
            trend_x = self.Mixer_Block(trend_x) 
            
            # x: [batch, patch_num, d_model]
            trend_forecast = self.head(trend_x)
            trend_forecast = trend_forecast.reshape(bs, self.forecasting, nvars)
            #=============================================================
            #
            seasonal_x = seasonal_x.permute(0, 2, 1) # x: [batch, n_val, seq_len]
            
            seasonal_forecast_T = self.trend_accumulator(seasonal_x) # [batch, nvals, forecasting]
            # 转置回来以匹配输出格式
            seasonal_forecast = seasonal_forecast_T.permute(0, 2, 1) # [batch, forecasting, nvals]

            # 最终预测结果 = 季节性预测 + 趋势预测
            x = seasonal_forecast + trend_forecast
        else:
            # 未使用分解时，走原始逻辑
            x = self.patch_embed(x)
            x = self.dropout(x)
            x = self.Mixer_Block(x) 
            x = self.head(x)
            x = x.reshape(bs, self.forecasting, self.nvals)
        if self.revin:
            x = self.revin_layer(x, 'denorm')
        return x