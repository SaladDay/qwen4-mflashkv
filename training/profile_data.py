"""Count actual query positions, distinct packets."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def profile(folder, manifest, out):
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    counts = Counter()
    limits = np.asarray([4096, 16384, 65536, 131072, 262144, 524288, 900000])
    labels = ["<4K", "4–16K", "16–64K", "64–128K", "128–256K", "256–512K",
              "512K–900000", ">=900000"]
    for r in rows:
        with np.load(folder / (r["name"]+".npz"), allow_pickle=False) as f:
            pos = f["pos"]
        if len(pos) != r["sampled"]:
            raise ValueError(r["name"])
        bins = np.bincount(np.searchsorted(limits, pos, side="right"), minlength=len(labels))
        for group, n in zip(labels, bins, strict=True):
            if n:
                key = (r["split"], r["task"], group)
                counts[key, "packets"] += 1
                counts[key, "queries"] += int(n)
    with out.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "task", "position", "packets", "queries"])
        for key in sorted({key for key, field in counts}):
            writer.writerow([*key, counts[key, "packets"], counts[key, "queries"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    profile(args.inputs, args.manifest, args.out)
