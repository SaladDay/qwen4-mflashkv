"""Paired comparison on identical frozen states. Save summaries, never prompt text."""

import argparse
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

from lookahead import Lookahead
from measure import FP8, metrics, previous_head, query, select


def score(head, old, d):
    ref = d["q"].view(FP8)
    keys, pos = d["keys"], d["pos"]
    length = pos // 4
    result = {"native_replay": select(ref, keys, (pos+1) // 4), "previous": d["lag"]}
    if old is not None:
        raw = previous_head(d["h"], d["base"], old)
        result["original"] = select(query(raw, d), keys, length)
    result["trained"] = select(query(head(d["h"]), d), keys, length)
    return {name: metrics(d, ids) for name, ids in result.items()}


def summarize(r, layer, d, records):
    name = r["name"]
    limits = torch.tensor([4096, 16384, 65536, 131072, 262144, 524288, 900000])
    groups = torch.bucketize(d["pos"], limits, right=True)
    values = torch.stack([torch.stack(list(result.values())) for result in records.values()]).cpu()
    if not torch.isfinite(values).all():
        raise ValueError(name)
    for idx in groups.unique().tolist():
        take = groups == idx
        rec = dict(name=name, layer=layer, task=r["task"], n=int(take.sum()),
                   position_floor=0 if not idx else int(limits[idx-1]))
        for i, (key, result) in enumerate(records.items()):
            rec[key] = dict(zip(result, values[i, :, take].mean(1).tolist(), strict=True))
        yield rec


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(2)
    layer = args.layer
    old = None
    if args.original:
        ckpt = torch.load(args.original, weights_only=True, map_location="cpu")
        state = next(v for k, v in ckpt.items() if int(k) == layer)
        old = {key: x.bfloat16().cuda() for key, x in state.items()}
    weights = load_file(args.head)
    if "proj.weight" not in weights:
        weights = {k.split(".", 1)[1]: v for k, v in weights.items() if k.startswith(f"{layer}.")}
    head = Lookahead(weights["up.weight"].shape[1])
    head.load_state_dict(weights)
    head.eval().bfloat16().cuda()
    rows = [json.loads(s) for s in args.manifest.read_text().splitlines()]
    with args.out.open("x") as out:
        for r in rows:
            if r["split"] != args.split:
                continue
            name = r["name"]
            folder = args.capture / name
            stored = json.loads((folder / "record.json").read_text())
            if stored != r:
                raise ValueError(f"Stale data for {name}")
            d = load_file(folder / f"{layer}.safetensors")
            records = score(head, old, {k: x.cuda() for k, x in d.items()})
            for rec in summarize(r, layer, d, records):
                print(json.dumps(rec, separators=(",", ":")), file=out)
    print("Evaluated", layer, args.split, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, choices=range(3, 40, 4), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--head", type=Path, required=True)
    p.add_argument("--original", type=Path)
    p.add_argument("--out", type=Path, required=True)
    evaluate(p.parse_args())
