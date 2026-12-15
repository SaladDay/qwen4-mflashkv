"""Aggregate matched per-layer query statistics. No GPU dependencies."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path


def aggregate(manifest, folder, split, output):
    rows = {r["name"]: r for r in map(json.loads, manifest.read_text().splitlines()) if r["split"] == split}
    expected = Counter({n: r["sampled"] for n, r in rows.items()})
    metrics = ("recall", "core32", "history_mass", "total_mass")
    sums = {}
    controls = None
    for lid in range(3, 40, 4):
        counts = Counter()
        with (folder / f"{lid}.jsonl").open() as f:
            for rec in map(json.loads, f):
                name, task, n = rec["name"], rec["task"], rec["n"]
                if lid != rec["layer"] or task != rows[name]["task"] or n < 1:
                    raise ValueError(name)
                counts[name] += n
                methods = {k for k, v in rec.items() if isinstance(v, dict)}
                if controls is None:
                    controls = methods
                if methods != controls:
                    raise ValueError("Missing control")
                pos = rec["position_floor"]
                groups = ["all", f"task/{task}", f"layer/{lid:02}", f"bin/{pos:06}"]
                if pos >= 262144:
                    groups += ["256Ki+", f"256Ki+/layer/{lid:02}"]
                for key in groups:
                    for model in methods:
                        values = rec[model]
                        acc = sums.setdefault((key, model), Counter())
                        acc["count"] += n
                        for metric in metrics:
                            v = values[metric]
                            if not math.isfinite(v) or not -.002 <= v <= 1.002:
                                raise ValueError(f"Invalid {metric} in {name}")
                            acc[metric] += n * v
        if not expected or counts != expected:
            raise ValueError(f"Incomplete evaluation of layer {lid}")
    with output.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["group", "model", "layer_queries", *metrics])
        for (group, model), acc in sorted(sums.items()):
            n = acc["count"]
            values = [acc[k]/n for k in metrics]
            w.writerow([group, model, n, *values])
            if group in ("all", "256Ki+", "bin/900000"):
                print(group, model, n, *(f"{x:.2%}" for x in values))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--split", required=True, choices=("dev", "test"))
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    aggregate(args.manifest, args.folder, args.split, args.out)
