from torch import nn

from .attention import Attention
from .moe import MoE


class TransformerBlock(nn.Module):
    """One pre-norm transformer block operating on hidden states."""

    def __init__(self, width=2048, heads=32, kv_heads=8, max_seq_len=4096,
                 num_experts=16, top_k=2, expert_dim=None, shared_dim=None):
        super().__init__()
        self.attention_norm = nn.RMSNorm(width, eps=1e-5)
        self.attention = Attention(width, heads, kv_heads, max_seq_len)
        self.moe_norm = nn.RMSNorm(width, eps=1e-5)
        self.moe = MoE(width, num_experts, top_k,
                       width if expert_dim is None else expert_dim,
                       2 * width if shared_dim is None else shared_dim)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.moe(self.moe_norm(x))


class DakshAI(nn.Module):
    """Stack of independent blocks mapping [batch, sequence, width] to hidden states."""

    def __init__(self, width=2048, heads=32, kv_heads=8, max_seq_len=4096,
                 num_experts=16, top_k=2, expert_dim=None, shared_dim=None,
                 num_layers=28):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be positive")
        self.layers = nn.ModuleList(
            TransformerBlock(width, heads, kv_heads, max_seq_len,
                             num_experts, top_k, expert_dim, shared_dim)
            for _ in range(num_layers)
        )
        self.norm = nn.RMSNorm(width, eps=1e-5)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)

    def update_bias(self, rate=1e-3):
        """Update each router once after the optimizer step."""
        for layer in self.layers:
            layer.moe.update_bias(rate)
