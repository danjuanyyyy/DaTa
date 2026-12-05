import torch
from torch import nn


class EMA(nn.Module):
    """Exponential moving average initialized with the first observation."""

    def __init__(self, ema_alpha_init, learnable=False):
        super().__init__()
        if not 0 <= ema_alpha_init <= 1:
            raise ValueError("EMA alpha must be between zero and one")
        if learnable:
            self.alpha = nn.Parameter(torch.tensor(float(ema_alpha_init)))
        else:
            self.alpha = float(ema_alpha_init)

    def forward(self, x):
        alpha = self.alpha
        if isinstance(alpha, torch.Tensor):
            alpha = alpha.clamp(0, 1)
        elif alpha == 1:
            return x
        elif alpha == 0:
            return x[:, :1].expand_as(x)
        # Chunk the original weighted cumulative sum to avoid underflow.
        if isinstance(alpha, float) and alpha <= 0.99:
            parts = []
            previous = x[:, :1].double()
            for block in x.double().split(128, dim=1):
                powers = torch.arange(block.size(1), device=x.device, dtype=torch.float64)
                decay = (1 - alpha) ** powers
                trend = (previous * (1 - alpha) + (block * alpha / decay[:, None]).cumsum(1)) * decay[:, None]
                parts.append(trend)
                previous = trend[:, -1:]
            return torch.cat(parts, dim=1).to(x.dtype)
        state = x[:, 0]
        states = [state]
        for observation in x[:, 1:].unbind(1):
            state = state + alpha * (observation - state)
            states.append(state)
        return torch.stack(states, dim=1)