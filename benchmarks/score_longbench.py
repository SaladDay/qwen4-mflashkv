"""Score paired LongBench v2 generations, including invalid and truncated answers."""

import argparse
import json
from pathlib import Path

from summarize import paired, write


def collect(files, mode, rows):
    records = [json.loads(s) for path in files for s in path.read_text().splitlines()]
    records.sort(key=lambda x: x["index"])
    if len(records) != 503 or len({(r["adaptation_sha256"], r.get("native"), r.get("selector")) for r in records}) != 1:
        raise ValueError("Expected all 503 items with one checkpoint and selector per arm")
    for record, row in zip(records, rows, strict=True):
        if not (
            all(record[k] == v for k, v in row.items())
            and record["mode"] == mode
            and record["prediction"] in (None, "A", "B", "C", "D")
            and 0 <= record["tokens"] <= 128
            and record["stopped"] == (record["tokens"] < 128)
            and record["reads"] >= 0
        ):
            raise ValueError(f"Invalid answer record for {row['example']}")
    return records


def score(folder, base, candidate):
    targets = json.loads((folder / "label.json").read_text())
    rows = json.loads((folder / "inputs/rows.json").read_text())
    if (
        len(targets) != 503
        or set(targets) != {r["example"] for r in rows}
        or set(targets.values()) != set("ABCD")
    ):
        raise ValueError("Expected the complete official label set")
    ref = collect(base, "offload_m0_v2", rows)
    new = collect(candidate, "offload_m3_v2", rows)
    if ref[0]["adaptation_sha256"] is not None or ref[0].get("native") is not None:
        raise ValueError("Expected original Qwen4 on demand")
    checkpoint, native = new[0]["adaptation_sha256"], new[0].get("native")
    if native == "native:residual" and checkpoint is None:
        checkpoint = native
    elif native is not None or not checkpoint:
        raise ValueError("Expected one checkpoint or the unmodified residual indexer")
    if len({r["bonus"] for r in new}) != 1 or new[0]["bonus"] not in (0, 0.075, 0.15):
        raise ValueError("Use one residency bonus per candidate")
    for row, x, y in zip(rows, ref, new, strict=True):
        if x["hbm_slots"] != y["hbm_slots"]:
            raise ValueError("Different GPU KV budgets")
        r = dict(row, slots=x["hbm_slots"], checkpoint=checkpoint, bonus=y["bonus"])
        for prefix, data in [("original", x), ("joint", y)]:
            r[prefix + "_correct"] = int(data["prediction"] == targets[row["example"]])
            for k in ["prediction", "tokens", "stopped", "output_sha256", "reads"]:
                r[prefix + "_" + k] = data[k]
        yield r


def accuracy(rows):
    groups = {"All": rows}
    for field in ["domain", "subset"]:
        for label in sorted({r[field] for r in rows}):
            groups[label] = [r for r in rows if r[field] == label]
    groups["Trimmed"] = [r for r in rows if r["trim"]]
    groups["Untrimmed"] = [r for r in rows if not r["trim"]]
    for label, items in groups.items():
        deltas = [r["joint_correct"] - r["original_correct"] for r in items]
        change, low, high = paired(deltas, lambda x: x * 100)
        yield dict(
            group=label,
            count=len(items),
            original=sum(r["original_correct"] for r in items),
            joint=sum(r["joint_correct"] for r in items),
            wins=deltas.count(1),
            losses=deltas.count(-1),
            delta_pp=change,
            low95=low,
            high95=high,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--original", nargs="+", type=Path, required=True)
    p.add_argument("--joint", nargs="+", type=Path, required=True)
    a = p.parse_args()
    items = list(score(a.folder, a.original, a.joint))
    a.out.mkdir()
    write(a.out / "paired.csv", items)
    write(a.out / "accuracy.csv", accuracy(items))
