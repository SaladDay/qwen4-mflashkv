"""Build a user turn and verify fixed, distinct prompts for performance tests."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def chat_frame(tok, before, after=""):
    mark = "___BODY___"
    chat = tok.apply_chat_template(
        [{"role": "user", "content": before + mark + after}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        return_dict=False,
    )
    ids = tok.encode(mark, add_special_tokens=False, allow_special_tokens=False)
    pos = next(i for i in range(len(chat)) if chat[i : i + len(ids)] == ids)
    return chat[:pos], chat[pos + len(ids) :]


def load_batch(root, count, ctx):
    root = Path(root)
    rows = np.load(root / f"{ctx}.npy", mmap_mode="r")[:count]
    records = json.loads((root / f"{ctx}.json").read_text())[:count]
    if (
        len(records) != count
        or len({r["doc_id"] for r in records}) != count
        or len({r["sha256"] for r in records}) != count
        or rows.shape != (count, ctx)
        or rows.dtype != np.dtype("<i4")
    ):
        raise ValueError("Expected distinct prompts")
    for meta, row in zip(records, rows, strict=True):
        if sha(row.tobytes()) != meta["sha256"]:
            raise ValueError(f"Input checksum mismatch for row {meta['doc_id']}")
    if rows.min() < 0 or rows.max() >= 248320:
        raise ValueError("Invalid Qwen4 token IDs")
    return rows.tolist(), records


def check_output(cell, records):
    n, ctx = cell["bs"], cell["seq_len"]
    output = np.asarray(cell.pop("output_ids"), dtype="<i4")
    if output.shape != (n, 256) or output.min() < 0 or output.max() >= 248320:
        raise ValueError("Invalid output token IDs")
    start = output.shape[1] - len(cell["times_ms"])
    for row, seq in zip(records, output, strict=True):
        stop = next(
            (i for i, tok in enumerate(seq) if tok in (248044, 248046)), len(seq)
        )
        row.update(
            output_ids=seq.tolist(),
            stop=stop,
            output_sha256=sha(seq.tobytes()),
        )
    delivered = sum(max(0, row["stop"] - start) for row in records)
    rate = delivered * 1000 / sum(cell["times_ms"])
    cell.update(rows=records, delivered=delivered, useful_tps=rate, workload="prepared")
    print(
        "SUMMARY",
        ctx,
        n,
        delivered,
        rate,
        "early",
        sum(r["stop"] < 256 for r in records),
        flush=True,
    )
