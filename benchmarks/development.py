"""Build paired continuation probes without touching the held-out benchmark."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def build(inputs, manifest, out):
    out.mkdir()
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    for length in (32768, 131072, 262144):
        cases, records = [], []
        for row in rows:
            start, end, _ = row["spans"][-1]
            pivot = max(start, end-512)
            if pivot < length:
                continue
            assert row["split"] == "dev" and pivot + 256 <= end
            with np.load(inputs / (row["name"]+".npz")) as f:
                tokens = f["tokens"]
            assert sha256(tokens.tobytes()).hexdigest() == row["sha256"]
            prefix = tokens[pivot-length:pivot].astype("<i4")
            cases.append(prefix)
            records.append(dict(doc_id=row["name"], sha256=sha256(prefix.tobytes()).hexdigest(),
                                target_ids=tokens[pivot:pivot+256].tolist()))
        np.save(out / f"{length}.npy", np.stack(cases))
        (out / f"{length}.json").write_text(json.dumps(records))
        print(length, len(records), sha256(np.stack(cases).tobytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("manifest","inputs","out"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    build(args.inputs, args.manifest, args.out)
