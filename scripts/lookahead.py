"""Direct Qwen4 index-query prediction from the pre-FFN state three layers earlier."""

import torch
from safetensors import safe_open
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


class NativeQuery:
    """Both reads share Qwen4's own query rows. Only the attention pass writes keys."""

    def __init__(self, tap):
        if tap not in ("moe", "residual"):
            raise ValueError("Unknown Qwen4 early input")
        self.tap = tap

    def store(self, h, indexer, qk_buf):
        torch.mm(h, indexer.index_qk_proj.weight[:512].T, out=qk_buf[:, :512])


def joint_weights(file):
    """Validate all changed Qwen4 parameters and any independent heads together."""
    parts = {"hc_norm", "block_inject_weight"}
    if any(".input_mix_weight_" in name for name in file.keys()):
        parts.update(("input_mix_weight_down", "input_mix_weight_up"))
    layers = {
        f"layers.{i}.{block}_hyper_connection.{part}.weight"
        for i in range(40)
        for block in ("attn", "mlp")
        for part in parts
    }
    heads = {
        f"heads.{i}.{part}.weight": shape
        for i in range(3, 40, 4)
        for part, shape in (("proj", (1024, 2048)), ("up", (512, 512)))
    }
    meta = file.metadata() or {}
    if "shared" in meta:
        NativeQuery(meta["shared"])
        heads = {}
        if meta.get("scope") == "qsa":
            layers = {
                f"layers.{i}.attn_hyper_connection.input_mix_weight_up.weight" for i in range(3, 40, 4)
            }
        layers.update(f"layers.{i}.self_attn.indexer.index_qk_proj.weight" for i in range(3, 40, 4))
    if meta.get("lead") != "3" or set(file.keys()) != layers | heads.keys():
        raise ValueError("Expected the complete Qwen4 update for L−3")
    for name in file.keys():
        x = file.get_tensor(name)
        if (
            x.dtype != torch.bfloat16
            or not torch.isfinite(x).all()
            or (name in heads and tuple(x.shape) != heads[name])
        ):
            raise ValueError(f"Invalid joint parameter {name}")
    return {k: file.get_tensor(k) for k in layers}, {k[6:]: file.get_tensor(k) for k in heads}


def load_heads(path, layers, device="cuda"):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if "shared" in meta:
            return {i: NativeQuery(meta["shared"]) for i in layers}
        prefix = "heads." if meta.get("lead") == "3" else ""
        weights = {k.removeprefix(prefix): f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    width = weights[f"{layers[0]}.up.weight"].shape[1]
    heads = nn.ModuleDict({str(i): Lookahead(width) for i in layers})
    heads.load_state_dict(weights)
    heads.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)
    return {int(i): head for i, head in heads.items()}
