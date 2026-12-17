"""Calibrate Qwen4's own index projections before the preceding MoE."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

LAYERS = range(3, 40, 4)


class Moments:
    """Stream the normal equations. No activations need to be kept between chunks."""

    def __init__(self):
        self.terms = {}
        self.count = {i: 0 for i in LAYERS}

    def add(self, layer, hidden, projected, weight):
        # Keys are averaged over four tokens before normalization and RoPE.
        if hidden.shape != (len(projected), 2048) or len(hidden) % 4:
            raise ValueError("Expected whole compressed pages")
        self.count[layer] += len(hidden)
        residual = projected.float() - torch.nn.functional.linear(hidden, weight).float()
        for part, x, y in [
            ("q", hidden, residual[:, :512]),
            ("k", hidden.view(-1, 4, 2048).float().mean(1), residual[:, 512:].view(-1, 4, 128).mean(1)),
        ]:
            x = x.bfloat16().contiguous()
            y = y.bfloat16().contiguous()
            for name, rhs in [("gram", x), ("cross", y)]:
                key = f"{layer}.{part}.{name}"
                term = torch.mm(x.T, rhs, out_dtype=torch.float32)
                if key in self.terms:
                    self.terms[key].add_(term)
                else:
                    self.terms[key] = term

    def save(self, path, rows):
        if path.exists():
            raise FileExistsError(path)
        trained = [r for r in rows if r["split"] == "train"]
        if set(self.count.values()) != {sum(r["length"] for r in trained)}:
            raise ValueError("Incomplete training pass")
        meta = {"training": json.dumps({r["name"]: r["sha256"] for r in trained})}
        save_file({k: v.cpu() for k, v in self.terms.items()}, path, metadata=meta)


def solve(manifest, base, parts, out, ridge):
    if out.exists():
        raise FileExistsError(out)
    expected = {
        r["name"]: r["sha256"]
        for r in map(json.loads, manifest.read_text().splitlines())
        if r["split"] == "train"
    }
    actual = {}
    terms = {}
    for path in parts:
        with safe_open(path, framework="pt") as f:
            shard = json.loads(f.metadata()["training"])
            if actual.keys() & shard.keys():
                raise ValueError(f"Duplicate training packet in {path}")
            actual.update(shard)
            for key in f.keys():
                value = f.get_tensor(key).double()
                if key in terms:
                    terms[key].add_(value)
                else:
                    terms[key] = value
    if actual != expected:
        raise ValueError("Calibration shards do not exactly cover the training split")

    original = load_file(base)
    result = {}
    for layer in LAYERS:
        update = []
        for part in ("q", "k"):
            gram = terms[f"{layer}.{part}.gram"]
            cross = terms[f"{layer}.{part}.cross"]
            gram.diagonal().add_(ridge * gram.diagonal().mean())
            update.append(torch.linalg.solve(gram, cross).T)
        w = original[str(layer)]
        fitted = (w.double() + torch.cat(update)).bfloat16()
        if not torch.isfinite(fitted).all():
            raise ValueError("Nonfinite projection")
        print(layer, float((fitted.float() - w.float()).norm() / w.float().norm()))
        result[str(layer)] = fitted
    meta = dict(manifest=sha256(manifest.read_bytes()).hexdigest(), ridge=str(ridge), lead="1")
    save_file(result, out, metadata=meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("manifest", "base", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--parts", type=Path, nargs="+", required=True)
    p.add_argument("--ridge", type=float, default=0.02)
    torch.set_num_threads(4)
    solve(**vars(p.parse_args()))
