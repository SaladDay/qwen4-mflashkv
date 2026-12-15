"""Build nested, non-overlapping report packets for an exact-length decode test."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from prompt_batch import load_batch, sha
from transformers import AutoTokenizer

TASK = (
    "Write a 500-word briefing for a congressional staffer reviewing the attached "
    "government report excerpts. Summarize the main findings and evidence, distinguish "
    "the issues covered by different reports, and flag any recommendations. "
    "Use only the supplied material.\n\n"
)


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


def tokenize(model, data, out, validation=None):
    checks = json.loads((Path(__file__).resolve().parents[1] / "training/datasets.json").read_text())
    test_sha = checks["gov-test"]["sha256"]
    if sha(data.read_bytes()) != test_sha:
        raise ValueError("Expected the GovReport test split")
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    def plain(s):
        return tok.encode(s, add_special_tokens=False, allow_special_tokens=False)

    head, tail = chat_frame(tok, TASK)
    reports = pq.read_table(data, columns=["report"])["report"].to_pylist()
    if validation:
        val_sha = checks["gov-val"]["sha256"]
        if sha(validation.read_bytes()) != val_sha:
            raise ValueError("Expected the GovReport validation split")
        reports += pq.read_table(validation, columns=["report"])["report"].to_pylist()
    out.mkdir()
    seen = set()
    lengths = {}
    with (out / "reports.i4").open("xb") as f:
        for i, report in enumerate(reports):
            if report[:1500] in seen or not report.strip():
                continue
            seen.add(report[:1500])
            row = np.array(plain(report + "\n\n"), dtype="<i4")
            lengths[i] = len(row)
            row.tofile(f)
    (out / "corpus.json").write_text(
        json.dumps(
            {
                "head": head,
                "tail": tail,
                "lengths": lengths,
                "source_sha256": test_sha,
                "validation_sha256": val_sha if validation else None,
                "tokens_sha256": sha((out / "reports.i4").read_bytes()),
            }
        )
    )
    print(len(lengths), "reports", sum(lengths.values()), "tokens")


def groups(root, batch):
    data = json.loads((root / "corpus.json").read_text())
    full = np.memmap(root / "reports.i4", mode="r", dtype="<i4")
    if sha(full.tobytes()) != data["tokens_sha256"]:
        raise ValueError("Corrupt token stream")
    docs = [[] for _ in range(batch)]
    tokens = [[] for _ in range(batch)]
    totals = [0] * batch
    pos = 0
    for name, length in data["lengths"].items():
        j = int(np.argmin(totals))
        docs[j].append(int(name))
        tokens[j].append(full[pos : pos + length])
        totals[j] += length
        pos += length
    print("batch", batch, "shortest packet", min(totals))
    return data, docs, tokens, min(totals)


def prepare(root, batch, sizes):
    data, docs, tokens, shortest = groups(root, batch)
    head, tail = data["head"], data["tail"]
    out = root / str(batch)
    out.mkdir(exist_ok=True)
    streams = [np.concatenate(t) for t in tokens]
    for k in sizes:
        n = min(k * 1024, 1048064)
        body = n - len(head) - len(tail)
        if body <= 0 or body > shortest:
            raise ValueError(f"Not enough unique text for {k}K x {batch}")
        rows, meta = [], []
        for ids, stream, parts in zip(docs, streams, tokens, strict=True):
            row = np.concatenate([head, stream[:body], tail]).astype("<i4")
            rows.append(row)
            count = int(np.searchsorted(np.cumsum([len(t) for t in parts]), body)) + 1
            meta.append({"doc_id": ids[0], "report_ids": ids[:count], "sha256": sha(row.tobytes())})
        with (out / f"{n}.npy").open("xb") as f:
            np.save(f, np.stack(rows))
        with (out / f"{n}.json").open("x") as f:
            json.dump(meta, f)
        load_batch(out, batch, n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--validation", type=Path, help="Append disjoint validation documents for larger batches")
    p.add_argument("--model", default="/model")
    p.add_argument("--sizes", nargs="+", type=int)
    p.add_argument("--batch", type=int)
    a = p.parse_args()
    if a.data:
        tokenize(a.model, a.data, a.root, a.validation)
    if a.sizes:
        prepare(a.root, a.batch, a.sizes)
