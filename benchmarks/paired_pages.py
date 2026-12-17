"""Score the actual pages of a different model against a forced native QSA replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from measure import metrics

STEPS = range(17, 256, 15)


def load(path, teacher):
    data = json.loads(path.read_text())
    modes = ("offload_m0_v2",) if teacher else ("offload_native", "offload_m3_v2")
    rows = data["rows"]
    bs = data["batch"]
    if (
        data["mode"] not in modes
        or len(rows) != bs
        or data["wave"] != bs
        or (teacher and (data["early_index"] or data["adaptation_sha256"] or data["bonus"]))
    ):
        raise ValueError(f"Unexpected run in {path}")
    ids = tuple((r["sha256"], r["target_sha256"]) for r in rows)
    with np.load(path.with_suffix(".pages.npz"), allow_pickle=False) as z:
        pages = torch.from_numpy(z["pages"])
        mass = torch.from_numpy(z["mass"]).float() if teacher else None
    pos = torch.tensor(STEPS) + data["context"] - 1
    if (
        pages.shape != (len(STEPS), 10, bs, 512)
        or pages.dtype != torch.int32
        or (pages < 0).any()
        or (pages >= ((pos + 1) // 4)[:, None, None, None]).any()
        or (pages.sort(dim=-1).values.diff(dim=-1) == 0).any()
    ):
        raise ValueError(f"Invalid page IDs in {path}")
    if teacher and (
        mass.shape != pages.shape
        or not torch.isfinite(mass).all()
        or (mass < 0).any()
        or (mass.sum(-1) > 1.002).any()
    ):
        raise ValueError(f"Invalid sparse attention in {path}")
    return (ids, data["context"], data["chunk"], data["fp8_linear"], data["slots"]), pages, mass, pos


def compare(reference, candidate, out):
    torch.set_num_threads(2)
    spec, native, mass, pos = load(reference, True)
    actual, selected, _, _ = load(candidate, False)
    if spec != actual:
        raise ValueError("Expected identical inputs, forced continuations, precision, chunk and KV pool")
    steps, layers, batch, pages = native.shape
    a, b, w = (x.reshape(-1, pages) for x in (native, selected, mass))
    stats = metrics(dict(pos=pos.repeat_interleave(layers * batch), pages=a, mass=w), b, local_current=False)
    table = torch.stack(list(stats.values()), 1).view(steps, layers, batch, -1)
    if not torch.isfinite(table).all() or (table < -0.002).any() or (table > 1.002).any():
        raise ValueError("Invalid retention")
    with out.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["layer", "row", "step", *stats])
        for i in range(layers):
            for row in range(batch):
                for step, vals in zip(STEPS, table[:, i, row].tolist(), strict=True):
                    writer.writerow([4 * i + 3, row, step, *vals])
    print({name: float(v.mean()) for name, v in stats.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("out", type=Path)
    compare(**vars(p.parse_args()))
