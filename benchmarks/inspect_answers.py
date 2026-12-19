"""Audit complete.py --save-ids offline. Run with PYTHONPATH=benchmarks/agents."""

import argparse
import hashlib
import json
import re
import struct
from base64 import b64decode
from collections import Counter
from itertools import groupby
from pathlib import Path

from scores import text_period
from summarize import write


def vocabulary(model):
    entries = (model / "tiktoken.model").read_bytes().splitlines()
    vocab = {int(i): b64decode(s) for s, i in (line.split() for line in entries if line.strip())}
    added = json.loads((model / "tokenizer_config.json").read_text())["added_tokens_decoder"]
    vocab.update({int(i): token["content"].encode() for i, token in added.items()})
    return vocab


def ngrams(items, n):
    return Counter(tuple(items[i:i + n]) for i in range(len(items) - n + 1))


def inspect(row, vocab):
    ids = row.get("output_ids")
    if ids is None:
        raise ValueError("Use the private result recorded with --save-ids")
    digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
    if len(ids) != row["tokens"] or digest != row["output_sha256"]:
        raise ValueError("Answer checksum or length mismatch")
    text = b"".join(vocab[i] for i in ids).decode(errors="replace")
    lines = [re.findall("[a-z0-9]+", line.casefold()) for line in text.splitlines() if line.strip()]
    starts = Counter(tuple(line[:3]) for line in lines if len(line) >= 5)
    runs = groupby(line[:1] for line in lines)
    phrases = ngrams([word for line in lines for word in line], 6)
    spans = ngrams(ids, 8)
    count = sum(spans.values())
    return {
        "request": row["sha256"], "response": digest, "eos": int(row["stopped"]),
        "tokens": len(ids), "words": len(text.split()), "period": row["period"],
        "char_period": text_period(text), "duplicate_8": (count - len(spans)) / max(1, count),
        "max_8": max(spans.values(), default=0), "max_24": max(ngrams(ids, 24).values(), default=0),
        "common_start": max(starts.values(), default=0), "max_six_words": max(phrases.values(), default=0),
        "line_run": max((sum(1 for _ in group) for word, group in runs if word), default=0),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    vocab = vocabulary(args.model)
    rows = json.loads(args.result.read_bytes())["rows"]
    write(args.csv, (dict(row=i, **inspect(r, vocab)) for i, r in enumerate(rows)))
