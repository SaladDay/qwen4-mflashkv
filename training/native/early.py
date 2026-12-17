"""Capture early index inputs or score a frozen projection on the native Qwen4 trajectory."""

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from calibration import LAYERS, Moments
from capture import Teacher, capture
from evaluate import summarize
from measure import FP8, metrics, query, select
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F


def compressed(idx, raw, offset):
    # Use the same four-token grouping, RMS gain, RoPE axis order and FP8 cast as decoding.
    from sglang.kernels.ops.attention.qsa_indexer import qsa_index_k_compress_store

    n = len(raw)
    points = torch.arange(n, device=raw.device)
    rope = (points + offset)[:, None].expand(-1, 3).contiguous()
    result = torch.empty((n // 4, 128), device=raw.device, dtype=FP8)
    qsa_index_k_compress_store(
        raw,
        points.int().view(-1, 4),
        rope,
        idx.rotary_emb.cos_sin_cache,
        idx._rope_axis_map(raw.device),
        idx.k_layernorm.weight.data,
        torch.arange(n // 4, device=raw.device, dtype=torch.int32),
        result,
        4,
        idx.rotary_emb.rotary_dim,
        idx.k_layernorm.variance_epsilon,
        idx.rotary_emb.is_neox_style,
    )
    return result.view(torch.uint8)


def retention(x, weight, lead, key):
    ids = []
    for h, rope, p in zip(x[f"h{lead}"].split(256), x["rope"].split(256), x["pos"].split(256), strict=True):
        q = query(F.linear(h, weight[:512]), dict(rope=rope, gain=x["gain"]))
        ids.append(select(q, x[key], (p + 1) // 4))
    selected = torch.cat(ids)
    return metrics(x, selected, local_current=False)


class EarlyTeacher(Teacher):
    def __init__(self, runner, limit, chunk, checkpoints):
        self.fit = checkpoints is None
        self.moments = Moments() if self.fit else None
        super().__init__(runner, limit, chunk)
        self.original = {str(i): self.layers[i].indexer.index_qk_proj.weight.detach() for i in LAYERS}
        self.branches = {f"raw{d}": (d, self.original) for d in (1, 2)}
        for path in checkpoints or ():
            with safe_open(path, framework="pt", device=0) as f:
                if set(f.keys()) != set(map(str, LAYERS)):
                    raise ValueError(
                        "Score projection checkpoints on frozen states. Use quality.py for gain updates."
                    )
                lead = int(f.metadata()["lead"])
                if path.stem in self.branches or lead not in (1, 2):
                    raise ValueError(f"Invalid experiment name or lead for {path}")
                self.branches[path.stem] = (lead, {str(i): f.get_tensor(str(i)) for i in LAYERS})
        self.compression = defaultdict(dict)
        self.keys = {}
        for i in LAYERS:
            for name, (lead, weights) in self.branches.items():
                k = weights[str(i)][512:]
                group = self.compression[i, lead]
                field = next((key for key, prev in group.items() if torch.equal(prev, k)), None)
                if field is None:
                    field = f"k{lead}" if not group else f"k_{name}"
                    group[field] = k
                self.keys[i, name] = field

    def attach(self, lid):
        super().attach(lid)
        idx = self.layers[lid].indexer
        mix = self.layers[lid].attn_hyper_connection.mix
        for d in (1, 2):
            source = self.layers[lid - d].mlp_hyper_connection

            def before(residual, *a, _run=source.mix, _lead=d, **kw):
                n = min(self.chunk, self.n - self.offset)
                h, _ = mix(residual[:n])
                if self.pick.numel():
                    self.samples[lid][f"h{_lead}"].append(h.index_select(0, self.pick).cpu())
                for key, w in self.compression[lid, _lead].items():
                    raw = F.linear(h, w)
                    self.samples[lid][key].append(compressed(idx, raw, self.offset).cpu())
                if _lead == 1 and self.fit and self.seq["split"] == "train":
                    self.early = h
                return _run(residual, *a, **kw)

            source.mix = before

        if self.fit:

            def target(_module, _args, output):
                if self.seq["split"] == "train":
                    h, self.early = self.early, None
                    self.moments.add(lid, h, output[0][: len(h)], idx.index_qk_proj.weight)

            idx.index_qk_proj.register_forward_hook(target)

    def save(self, folder):
        if self.fit:
            # Discard features used only by the separate L−3 experiment.
            for samples in self.samples.values():
                for key in ("h", "base", "lag"):
                    samples.pop(key, None)
            return super().save(folder)
        if self.seq["split"] not in ("dev", "test") or self.offset != self.n:
            raise ValueError("Evaluate only complete development or test prefixes")
        for lid, samples in self.samples.items():
            with (folder.parent / f"{lid}.jsonl").open("a") as out:
                src = {k: torch.cat(v) for k, v in samples.items()}
                p, ids = src["pos"], src["pages"]
                if (
                    not np.array_equal(p.numpy(), self.pos)
                    or ids.min() < 0
                    or (ids > (p[:, None] - 3) // 4).any()
                    or not torch.isfinite(src["mass"]).all()
                    or (src["mass"].float().sum(-1) > 1.002).any()
                ):
                    raise ValueError(f"Invalid teacher at layer {lid}")
                x = {k: v.cuda() for k, v in src.items()}
                results = {
                    name: retention(x, w[str(lid)], d, self.keys[lid, name])
                    for name, (d, w) in self.branches.items()
                }
                for row in summarize(self.seq, lid, src, results):
                    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out)


def run(args):
    args.out.mkdir(parents=True, exist_ok=args.checkpoints is None)
    rows = list(map(json.loads, args.manifest.read_text().splitlines()))
    if args.checkpoints is None and any(r["split"] not in ("train", "dev") for r in rows):
        raise ValueError("A training capture must exclude the test split")
    teacher = capture(args, partial(EarlyTeacher, checkpoints=args.checkpoints))
    if teacher.fit:
        base = args.out / (args.manifest.stem + ".safetensors")
        if base.exists():
            raise FileExistsError(base)
        save_file({k: v.cpu().contiguous() for k, v in teacher.original.items()}, base)
        teacher.moments.save(base.with_suffix(".moments"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("manifest", "inputs", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--checkpoints",
        type=Path,
        nargs="*",
        help="Score the original early indexes plus optional projection checkpoints",
    )
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--chunk", type=int, choices=(8192,), default=8192)
    run(p.parse_args())
