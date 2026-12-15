"""Direct Qwen4 index-query prediction from the pre-FFN state three layers earlier."""

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F


class Lookahead(nn.Module):
    def __init__(self, width=512):
        super().__init__()
        self.proj = nn.Linear(2048, 512 + width, bias=False)
        self.up = nn.Linear(width, 512, bias=False)

    def forward(self, h):
        x = F.rms_norm(h, (2048,), eps=1e-6)
        linear, z = self.proj(x).split((512, self.up.in_features), dim=1)
        return torch.addmm(linear, F.silu(z), self.up.weight.T)

    def store(self, h, indexer, qk_buf):
        qk_buf[:, :512].copy_(self(h))


def load_heads(path, layers, device="cuda"):
    weights = load_file(path)
    width = weights[f"{layers[0]}.up.weight"].shape[1]
    heads = nn.ModuleDict({str(i): Lookahead(width) for i in layers})
    heads.load_state_dict(weights)
    heads.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    return {int(i): head for i, head in heads.items()}
