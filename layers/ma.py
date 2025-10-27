import torch
from torch import nn

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, ma_kernel_size, stride):
        super(moving_avg, self).__init__()
        self.ma_kernel_size = ma_kernel_size
        self.avg = nn.AvgPool1d(kernel_size=ma_kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.ma_kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.ma_kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x