"""Join ten independently selected validation checkpoints into a deployment file."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from lookahead import Lookahead


def export(folder, manifest, output):
    if output.exists():
        raise FileExistsError(output)
    digest = sha256(manifest.read_bytes()).hexdigest()
    tensors, epochs = {}, {}
    layer = None
    for lid in range(3, 40, 4):
        with safe_open(folder / f"{lid}.safetensors", framework="pt") as f:
            meta = f.metadata()
            if meta["manifest"] != digest or int(meta["layer"]) != lid:
                raise ValueError(f"Unexpected training data or layer at {lid}")
            state = {k: f.get_tensor(k) for k in f.keys()}
            if layer is None:
                layer = Lookahead(state["up.weight"].shape[1])
            layer.load_state_dict(state)
            for key, value in state.items():
                if value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid weights at {lid}.{key}")
                tensors[f"{lid}.{key}"] = value
            epochs[lid] = int(meta["epoch"])
    save_file(tensors, output, metadata={"manifest": digest, "epochs": json.dumps(epochs)})
    print(json.dumps(dict(sha256=sha256(output.read_bytes()).hexdigest(), epochs=epochs)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    export(args.folder, args.manifest, args.out)
