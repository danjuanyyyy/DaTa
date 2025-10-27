__all__ = ['DaTa']
import torch
import math
from torch import nn
from torch import Tensor
import torch.nn.functional as F
import numpy as np
from layers.PatchTST_layers import *
from layers.RevIN import RevIN
from layers.ema import EMA

class SeriesDecomp(nn.Module):

    def __init__(self, alpha):
        super(SeriesDecomp, self).__init__()
        self.ema = EMA(alpha=alpha)

    def forward(self, x):
        # x: [Batch, Length, Channel]
        # extract T
        trend = self.ema(x)
        # S = x - t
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

    def __init__(self, patch_size, nvals, embedding_dim, step):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=embedding_dim,
            kernel_size=(patch_size, nvals),
            stride=(step, nvals)
        )

    def forward(self, x):
        # x: [batch, seq_len, nvals]
        x = x.unsqueeze(1)  # [batch, 1, seq_len, nvals]
        x = self.conv(x)  # output: [batch, embedding_dim, num_patches, 1]
        x = x.squeeze(-1)
        #  [batch, num_patches, embedding_dim]
        x = x.permute(0, 2, 1)
        return x


class PatchMixerLayer(nn.Module):
    def __init__(self, configs, patch_num, alpha_init, d_model):
        super().__init__()
        self.DyT = DyT(num_features=d_model, alpha_init=alpha_init)
        self.cross_patch = nn.Sequential(
            DyT(d_model, alpha_init),
            nn.Linear(d_model, 4*d_model),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(4*d_model, d_model)
        )

    def forward(self, x):
        # x: [batch, patch_num, d_model]
        mlp_out = self.cross_patch(x)
        x = x + mlp_out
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
        self.gate = nn.Sequential(
            nn.Linear(pred_len, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [batch, nvals, seq_len]
        base = self.baseline(x) 
        enhanced = self.enhanced(x)
        gate = self.gate(enhanced)  # [batch, nvals, pred_len]
        x = gate * enhanced + (1 - gate) * base
        return x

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
        accumulated_trend = torch.zeros(
            trend_x.shape[0], 
            self.nvals, 
            self.pred_len, 
            device=trend_x.device
        )

        for layer in self.layers:
            residual_pred = layer(trend_x)
            accumulated_trend = accumulated_trend + residual_pred
            
        return accumulated_trend

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.model = Backbone(configs)

    def forward(self, x):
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
        self.patch_num = int((self.lookback - self.patch_size) / self.step + 1)
        self.use_decomp = configs.use_decomp
        self.alpha = configs.alpha

        if self.use_decomp:
            self.decomposition = SeriesDecomp(alpha=self.alpha)
            self.trend_accumulator = TrendAccumulator(configs, configs.d_layers)
        self.patch_embed = PatchEmbed(
            patch_size=configs.patch_len,
            nvals=self.nvals,
            embedding_dim=configs.d_model,
            step=self.step
        )

        self.dropout_p = configs.dropout
        self.dropout = nn.Dropout(self.dropout_p)
        self.head_dropout = configs.head_dropout
        self.depth = configs.e_layers
        
        self.PatchMixer_blocks = nn.ModuleList([
            PatchMixerLayer(configs, patch_num=self.patch_num, alpha_init=self.alpha_init, d_model=self.d_model)
            for _ in range(configs.e_layers)
        ])
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(self.patch_num * self.d_model, int(self.forecasting * 2)),
            nn.GELU(),
            nn.Dropout(self.head_dropout),
            nn.Linear(int(self.forecasting * 2), self.forecasting * self.nvals),
            nn.Dropout(self.head_dropout)
        )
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
            # PatchEmbed -> PatchMixer -> Seasonal Head
            seasonal_x = self.patch_embed(seasonal_x)  #output: [batch, num_patches, d_model]
            seasonal_x = self.dropout(seasonal_x)
            for PatchMixer_block in self.PatchMixer_blocks:
                seasonal_x = PatchMixer_block(seasonal_x)
            # x: [batch, patch_num, d_model]
            seasonal_forecast = self.head(seasonal_x)
            seasonal_forecast = seasonal_forecast.reshape(bs, self.forecasting, nvars)
            
            trend_x_T = trend_x.permute(0, 2, 1)
            trend_forecast_T = self.trend_accumulator(trend_x_T) # [batch, nvals, forecasting]
            trend_forecast = trend_forecast_T.permute(0, 2, 1) # [batch, forecasting, nvals]
            
            # final
            x = seasonal_forecast + trend_forecast
        else:
            x = self.patch_embed(x)
            x = self.dropout(x)
            for PatchMixer_block in self.PatchMixer_blocks:
                x = PatchMixer_block(x)
            x = self.head(x)
            x = x.reshape(bs, self.forecasting, self.nvals)
        if self.revin:
            x = self.revin_layer(x, 'denorm')
        return x