"""Differentiable training-only Qwen4 text model on the published NVFP4 weights."""

import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen4_exp import modeling_qwen4_exp as q4

FP8 = torch.float8_e4m3fn
BF = torch.bfloat16
q4.torch_chunk_gated_delta_rule = chunk_gated_delta_rule


def conv(x, weight, bias, activation, **kw):
    if activation not in ("silu", "swish"):
        raise ValueError(activation)
    return F.silu(
        F.conv1d(x, weight[:, None], bias, padding=weight.shape[-1] - 1, groups=x.shape[1])[
            ..., : x.shape[-1]
        ]
    )


q4.causal_conv1d_fn = conv


class Weights:
    def __init__(self, path, stack):
        self.names = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards = {
            sh: stack.enter_context(safe_open(path / sh, framework="pt")) for sh in set(self.names.values())
        }
        self.config = q4.Qwen4ExpTextConfig(**json.loads((path / "config.json").read_text())["text_config"])
        self.config._attn_implementation = "sdpa"

    def __call__(self, name):
        key = name if name == "lm_head.weight" else "model.language_model." + name
        return self.shards[self.names[key]].get_tensor(key)


class Experts(nn.Module):
    """Keep the original quantization error. Use BF16 GEMMs for backward w.r.t. activations."""

    def __init__(self, read, dev):
        super().__init__()
        self.up = torch.empty(256, 1024, 2048, device=dev, dtype=BF)
        self.down = torch.empty(256, 2048, 512, device=dev, dtype=BF)
        lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=dev)
        lut = torch.cat((lut, -lut))

        def tensors(start, kind, suffix):
            return torch.stack(
                [read(f"mlp.experts.{i}.{kind}_proj.{suffix}") for i in range(start, start + 32)]
            ).to(dev)

        for kind, dst in [("gate", self.up[:, :512]), ("up", self.up[:, 512:]), ("down", self.down)]:
            for start in range(0, 256, 32):
                packed = tensors(start, kind, "weight")
                scale = (
                    tensors(start, kind, "weight_scale").float()
                    * tensors(start, kind, "weight_scale_2")[:, None, None]
                )
                values = lut[torch.stack((packed & 15, packed >> 4), -1).long()].view(*scale.shape, 16)
                dst[start : start + 32].copy_((values * scale[..., None]).flatten(-2))

    def forward(self, x, selected, probs):
        ids = selected.flatten()
        order = torch.argsort(ids)
        counts = torch.zeros(len(self.up), device=x.device, dtype=torch.int32)
        ends = counts.index_add_(0, ids, torch.ones_like(ids, dtype=counts.dtype)).cumsum(
            0, dtype=torch.int32
        )
        inputs = x.index_select(0, order // selected.shape[1])
        up = F.grouped_mm(inputs, self.up.transpose(1, 2), offs=ends)
        gate, val = up.chunk(2, dim=-1)
        result = F.grouped_mm(F.silu(gate) * val, self.down.transpose(1, 2), offs=ends)
        ordered = result.index_select(0, order.argsort()).view(*selected.shape, -1)
        return (ordered * probs[..., None]).sum(1)


class Ngrams(nn.Module):
    def __init__(self, read, dev):
        super().__init__()
        key = "ple.ple_embedding.ngram_embedding."
        shard = read(key + "shard_0.weight")
        n = len(shard)
        self.weight = torch.empty(128 * n, 128, device=dev, dtype=torch.uint8)
        for i in range(128):
            self.weight[i * n : i * n + n].copy_(read(key + f"shard_{i}.weight").view(torch.uint8))
        self.scale = read(key + "weight_scale").to(dev)

    def forward(self, ids):
        return (self.weight[ids].view(FP8).float() * self.scale).to(BF)


def load_layer(weights, i, dev, table):
    with torch.device("meta"):
        layer = q4.Qwen4ExpTextDecoderLayer(weights.config, i)

    def read(k):
        return weights(f"layers.{i}.{k}")

    layer.mlp.experts = Experts(read, dev)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = Ngrams(read, table)
    params = {name: read(name).to(dev) for name in layer.state_dict()}
    layer.load_state_dict(params, assign=True)
    if layer.layer_type != "linear_attention":
        # We pass the complete causal sparse mask from the selected index branch.
        layer.self_attn.indexer.forward = lambda h, rope, mask, cache: mask
    return layer.eval().requires_grad_(False)


@torch.no_grad()
def sparse_mask(idx, input, rope):
    """Use a dense mask only in training. A completed page competes with every other page."""
    _, n, _ = input.shape
    if n % 4 or n < 2048:
        raise ValueError("Need whole pages and a complete top-512")
    raw = F.linear(input[0], idx.index_qk_proj.weight)
    q = idx.q_layernorm(raw[:, :512].view(n, 4, 128))
    k = idx.k_layernorm(raw[:, 512:].float().view(-1, 4, 128).mean(1).to(BF))
    cos, sin = rope
    q = q4.apply_rotary_pos_emb(q[None], cos=cos, sin=sin, unsqueeze_dim=2)[0]
    k = q4.apply_rotary_pos_emb(k[None, None], cos=cos[:, ::4], sin=sin[:, ::4])[0, 0]
    q, k = q.to(FP8).to(BF), k.to(FP8).to(BF)
    score = torch.mm(q.flatten(0, 1), k.T, out_dtype=torch.float32).view(n, 4, -1).relu_().sum(1)
    at = torch.arange(n, device=input.device)
    complete = (at[:, None] + 1) // 4
    page = at[None, : n // 4]
    eligible = page < complete
    ids = score.masked_fill_(~eligible, -torch.inf).topk(512, sorted=False).indices
    chosen = torch.zeros_like(eligible).scatter_(1, ids, True) & eligible
    chosen |= page == complete
    return chosen.repeat_interleave(4, 1).tril_()[None, None]


def run_layer(block, h, tap, ids, rope):
    if block.ple is not None:
        h = h + block.ple(h, ids, None)
    mixer = block.attn_hyper_connection
    a, h, g = mixer(h)
    if block.layer_type == "linear_attention":
        y = block.linear_attn(a)
    else:
        idx = block.self_attn.indexer
        # Stop gradients at the hard selection. The student learns through
        # the main attention, recurrent layers and routed experts.
        with torch.no_grad():
            inp = a if tap is None else mixer(tap)[0]
            mask = sparse_mask(idx, inp, rope)
        y, _ = block.self_attn(a, rope, attention_mask=mask)
    h = h + (y.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
    x, h, g = block.mlp_hyper_connection(h)
    out = h + (block.mlp(x).unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
    return out, h.detach()


class TextModel(nn.Module):
    def __init__(self, path, stages):
        super().__init__()
        if stages < 1 or 40 % stages or torch.cuda.device_count() != stages + 1:
            raise ValueError("Use one additional device for the frozen n-gram table")
        self.devs = [torch.device("cuda", i * stages // 40) for i in range(40)]
        self.original = {}
        self.trainable = {}
        self.layers = nn.ModuleList()
        start = time.monotonic()
        with ExitStack() as stack:
            w = Weights(Path(path), stack)
            self.embed = w("embed_tokens.weight").to(self.devs[0])
            self.rope = q4.Qwen4ExpTextRotaryEmbedding(w.config).eval()
            for i, dev in enumerate(self.devs):
                with torch.cuda.device(dev):
                    block = load_layer(w, i, dev, torch.device("cuda", stages))
                    self.layers.append(block)
                    for name, p in block.named_parameters():
                        if name.endswith("hc_norm.weight"):
                            key = f"layers.{i}." + name
                            self.original[key] = p.detach().clone()
                            p.data = p.float()
                            self.trainable[key] = p.requires_grad_()
                    print(
                        "LOAD",
                        i,
                        torch.cuda.memory_allocated(dev) // 2**20,
                        round(time.monotonic() - start, 1),
                    )
            dev = self.devs[-1]
            self.lm = w("lm_head.weight").to(dev)
            self.mixer = q4.Qwen4ExpTextGatedResidual(w.config, use_combine=False)
            self.mixer.load_state_dict(
                {k: w("hyper_connection_mixer." + k).to(dev) for k in self.mixer.state_dict()}, assign=True
            )
            self.mixer.requires_grad_(False)
        assert len(self.trainable) == 80
        self.eval()

    def forward(self, tokens, positions, early=False):
        ids = tokens.to(self.devs[0])
        h = F.embedding(ids, self.embed).repeat(1, 1, 4)
        ro = self.rope(h, torch.arange(len(ids[0]), device=h.device)[None, None])
        tap, rope = None, None
        for i, (block, dev) in enumerate(zip(self.layers, self.devs)):
            with torch.cuda.device(dev):
                if i == 0 or h.device != dev:
                    rope = tuple(t.to(dev) for t in ro)
                h = h.to(dev)
                if i % 4 != 3 or not early:
                    tap = None
                else:
                    tap = tap.to(dev)
                args = block, h, tap, ids, rope
                if torch.is_grad_enabled():
                    h, tap = checkpoint(run_layer, *args, use_reentrant=False, preserve_rng_state=False)
                else:
                    h, tap = run_layer(*args)
        return F.linear(self.mixer(h.index_select(1, positions.to(h.device)))[0], self.lm).float()

    @torch.no_grad()
    def teacher(self, ids, pos):
        """Share frozen weights. Restore all teacher gains for one no-grad pass."""
        saved = {k: p.data for k, p in self.trainable.items()}
        try:
            for k, p in self.trainable.items():
                p.data = self.original[k]
            return self(ids, pos)
        finally:
            for k, p in self.trainable.items():
                p.data = saved[k]

    @torch.no_grad()
    def export(self, output):
        tensors = {k: p.to(BF).cpu() for k, p in self.trainable.items()}
        if output.exists():
            raise FileExistsError(output)
        if not all(torch.isfinite(v).all() for v in tensors.values()):
            raise ValueError("Nonfinite gain")
        save_file(tensors, output, metadata={"lead": "1"})
