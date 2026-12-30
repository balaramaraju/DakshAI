import torch
from torch import nn

from .feedforward import SwiGLU


class MoE(nn.Module):
    """Single-device sparse routing with one always-on shared expert."""

    def __init__(self, width=2048, num_experts=16, top_k=2,
                 expert_dim=2048, shared_dim=4096):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.top_k = top_k
        self.router = nn.Linear(width, num_experts, bias=False)
        self.shared = SwiGLU(width, shared_dim)
        self.experts = nn.ModuleList(
            SwiGLU(width, expert_dim) for _ in range(num_experts)
        )
        self.register_buffer("routing_bias", torch.zeros(num_experts, dtype=torch.float32))
        self.register_buffer("counts", torch.zeros(num_experts, dtype=torch.long),
                             persistent=False)

    @torch.no_grad()
    def update_bias(self, rate=1e-3):
        """Call once after each optimizer step, including all microbatches."""
        if self.training:
            load = self.counts.float()
            self.routing_bias.add_((load.mean() - load).sign(), alpha=rate)
            self.counts.zero_()

    def forward(self, x):
        tokens = x.reshape(-1, x.size(-1))
        logits = self.router(tokens).float()
        # Bias changes selection only. Blend using the original logits.
        indices = (logits + self.routing_bias).topk(self.top_k, dim=-1).indices
        weights = logits.gather(1, indices).softmax(dim=-1)
        if self.training:
            flat = indices.flatten()
            self.counts.scatter_add_(0, flat, torch.ones_like(flat))

        output = self.shared(tokens)
        for i, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == i)
            if rows.numel() == 0:
                continue
            values = expert(tokens.index_select(0, rows))
            weighted = values.float() * weights[rows, slots, None]
            output.index_add_(0, rows, weighted.to(output.dtype))
        return output.reshape_as(x)
