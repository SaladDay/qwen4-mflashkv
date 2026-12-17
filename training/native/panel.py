"""Choose a source- and length-stratified training panel. Keep every validation packet."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path


def panel(manifest):
    groups = defaultdict(list)
    data = [json.loads(t) for t in manifest.read_text().splitlines()]
    for r in data:
        if r["split"] == "train":
            groups[r["task"], r["length"].bit_length()].append(r)
    keep = set()
    for group in groups.values():
        ranked = sorted(group, key=lambda r: sha256(("early:" + r["name"]).encode()).digest())
        keep.update(r["name"] for r in ranked[::4])
    return [r for r in data if r["split"] == "dev" or r["name"] in keep]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    entries = panel(a.manifest)
    with a.out.open("x") as f:
        for entry in entries:
            print(json.dumps(entry, separators=(",", ":")), file=f)
    print(sha256(a.out.read_bytes()).hexdigest(), len(entries), sum(r["sampled"] for r in entries))
