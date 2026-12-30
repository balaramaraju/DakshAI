from torch import nn
from torch.nn import functional as F


class SwiGLU(nn.Module):
    """Llama-style bias-free gated feed-forward network."""

    def __init__(self, width, hidden_dim):
        super().__init__()
        if width <= 0 or hidden_dim <= 0:
            raise ValueError("Feed-forward dimensions must be positive")
        self.gate_proj = nn.Linear(width, hidden_dim, bias=False)
        self.up_proj = nn.Linear(width, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
