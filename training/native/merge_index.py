"""Package Qwen4 index projections. No new tensor is needed in the model."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def pack(manifest, base, heads, out):
    torch.set_num_threads(2)
    if out.exists():
        raise FileExistsError(out)
    origin = load_file(base)
    digest = sha256(manifest.read_bytes()).hexdigest()
    settings, epochs = set(), {}
    for i in range(3, 40, 4):
        with safe_open(heads / f"{i}.safetensors", framework="pt") as f:
            m = f.metadata()
            if m["layer"] != str(i) or m["manifest"] != digest or m["lead"] not in ("1", "2"):
                raise ValueError(f"Unexpected run for layer {i}")
            settings.add((m["lead"], m["anchor"]))
            epochs[i] = int(m["epoch"])
            q = f.get_tensor("q")
            if q.dtype != torch.bfloat16 or q.shape != (512, 2048) or not torch.isfinite(q).all():
                raise ValueError(f"Invalid weights for layer {i}")
            origin[str(i)][:512].copy_(q)
    ((lead, anchor),) = settings
    meta = dict(manifest=digest, epochs=json.dumps(epochs), lead=lead, anchor=anchor)
    save_file(origin, out, metadata=meta)
    print("PACKED", sha256(out.read_bytes()).hexdigest(), meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("manifest", "base", "heads", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    pack(**vars(p.parse_args()))
