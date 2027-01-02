import torch
from torch import nn

from .transformer import DakshAI


PRESETS = {
    "500m": dict(vocab_size=128256, width=768, heads=12, kv_heads=3,
                 num_layers=9, expert_dim=768, shared_dim=1536),
    "1b": dict(vocab_size=128256, width=1024, heads=16, kv_heads=4,
               num_layers=12, expert_dim=1024, shared_dim=2560),
    "10b": dict(vocab_size=128256, width=2048, heads=32, kv_heads=8,
                num_layers=28, expert_dim=3072, shared_dim=4096),
}


class DakshAIForCausalLM(nn.Module):
    def __init__(self, vocab_size, width, **kwargs):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width)
        self.backbone = DakshAI(width=width, **kwargs)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

    def hidden_states(self, ids):
        return self.backbone(self.embedding(ids))

    def forward(self, ids):
        return self.lm_head(self.hidden_states(ids))


def build_model(config, device, dtype):
    # Allocate directly in the requested precision without an FP32 model copy.
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.device(device):
            return DakshAIForCausalLM(**config)
    finally:
        torch.set_default_dtype(previous)
