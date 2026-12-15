"""Hold out the same 256 consecutive, unmodified tokens per request."""

import json
import argparse
from pathlib import Path

import numpy as np
from prompt_batch import load_batch, sha
from packets import groups


def prepare(root, batch, lengths):
    _, docs, parts, _ = groups(root, batch)
    out = root / f"holdout-{batch}"
    out.mkdir()
    for n in lengths:
        rows, meta = [], []
        for ids, files in zip(docs, parts, strict=True):
            ends = np.cumsum([len(f) for f in files])
            starts = np.r_[0, ends[:-1]]
            # Require 1,024 preceding tokens in the same source and avoid trailing separators.
            possible = np.maximum(starts + 1024, max(lengths))
            j = int(np.flatnonzero(possible + 258 <= ends)[0])
            cut = int(possible[j])
            tokens = np.concatenate(files)
            prompt = tokens[cut - n : cut]
            target = tokens[cut : cut + 256]
            first = int(np.searchsorted(ends, cut - n, side="right"))
            rows.append(prompt)
            meta.append(
                {
                    "doc_id": ids[j],
                    "report_ids": ids[first : j + 1],
                    "sha256": sha(prompt.tobytes()),
                    "target_offset": int(cut - starts[j]),
                    "target_ids": target.tolist(),
                }
            )
        np.save(out / f"{n}.npy", np.stack(rows))
        (out / f"{n}.json").write_text(json.dumps(meta))
        load_batch(out, batch, n)
        print(n, "prepared", len(rows), "reports", sha(np.stack(rows).tobytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", required=True)
    args = parser.parse_args()
    prepare(args.root, args.batch, args.lengths)
