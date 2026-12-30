from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _rotate(x, cos, sin):
    """Rotate adjacent feature pairs using Llama-style rotary embeddings."""
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    pairs = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return pairs.flatten(-2).to(x.dtype)


class Attention(nn.Module):
    """Causal grouped-query self-attention over [batch, sequence, width]."""

    def __init__(self, width=2048, heads=32, kv_heads=8, max_seq_len=4096, theta=500_000):
        super().__init__()
        if min(width, heads, kv_heads, max_seq_len, theta) <= 0:
            raise ValueError("Dimensions and RoPE base must be positive")
        if width % heads or heads % kv_heads or (width // heads) % 2:
            raise ValueError("Require even head size and equal-sized query groups")
        self.head_dim = width // heads
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        batch, length, width = x.shape
        if not 1 <= length <= self.max_seq_len:
            raise ValueError(f"Sequence length must be in [1, {self.max_seq_len}]")

        def split_heads(proj):
            return proj(x).view(batch, length, -1, self.head_dim).transpose(1, 2)

        q, k, v = map(split_heads, (self.q_proj, self.k_proj, self.v_proj))
        # Keep phases in float32 even when the projections use bfloat16.
        dims = torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
        positions = torch.arange(length, device=x.device, dtype=torch.float32)
        phases = torch.outer(positions, self.theta ** (-dims / self.head_dim))
        cos, sin = phases.cos(), phases.sin()
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)

        backend = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if x.is_cuda else nullcontext()
        with backend:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, width))
