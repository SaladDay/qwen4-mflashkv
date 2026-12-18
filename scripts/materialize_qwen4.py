"""Build a standalone Qwen4 checkpoint with trained mixers and L−3 prefetch."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
from lookahead import joint_weights

INDEX = "model.safetensors.index.json"
MANIFEST = Path(__file__).resolve().parents[1] / "runtime/model.sha256"


def materialize(base, checkpoint, output):
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(base.resolve()):
        raise ValueError("Choose a new directory outside the base model")
    sources = {}
    for row in MANIFEST.read_text().splitlines():
        want, name = row.split()
        with (base / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != want:
                raise ValueError(f"Expected the pinned RadixArk file {name}")
        sources[name] = base / name
    names = json.loads(sources[INDEX].read_bytes())["weight_map"]
    with safe_open(checkpoint, framework="pt") as f:
        layers, heads = joint_weights(f)
        shared = f.metadata().get("shared")
        scope = f.metadata().get("scope")
        body = {"model.language_model." + k: v for k, v in layers.items()}
    modified = {names[k] for k in body}
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        dest = Path(scratch) / "model"
        dest.mkdir()
        for shard in sorted(set(names.values())):
            source = sources.pop(shard)
            if shard not in modified:
                shutil.copyfile(source, dest / shard)
                continue
            with safe_open(source, framework="pt") as f:
                weights = {k: f.get_tensor(k) for k in f.keys()}
                for k in [k for k in body if names[k] == shard]:
                    old, new = weights[k], body[k]
                    if old.shape != new.shape or old.dtype != new.dtype:
                        raise ValueError(f"Wrong shape or dtype for {k}")
                    if k.endswith(".index_qk_proj.weight") and not old[512:].equal(new[512:]):
                        raise ValueError("Changed key rows in shared indexer")
                    weights[k] = new
                save_file(weights, dest / shard, metadata=f.metadata())
                del weights
        for name, src in sources.items():
            shutil.copyfile(src, dest / name)
        shutil.copyfile(base / "LICENSE", dest / "LICENSE")
        side = dest / "mflashkv"
        side.mkdir()
        if heads:
            save_file(heads, side / "heads.safetensors")
        with checkpoint.open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        method = f"Shared native index Q rows. Early input: {shared}." if shared else "Independent L−3 heads."
        change = ("attention mixers and index queries in ten layers" if scope == "qsa"
                  else "attention and MoE residual mixers in all 40 layers")
        (side / "NOTICE").write_text(
            f"Qwen4-MFlashKV. Loaded replacement tensors for {change}.\n"
            f"{method}\n"
            "Base: RadixArk/Qwen4-35B-A3B-NVFP4. See LICENSE in the model directory.\n"
            f"Joint checkpoint SHA256: {digest}\n"
        )
        dest.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    materialize(a.base, a.checkpoint, a.output)
