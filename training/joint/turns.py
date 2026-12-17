"""Build one assistant turn or continuation per training group for early-selection distillation."""

import argparse
import json
import random
import shutil
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples import SEED, checked_rollouts, plan, rollout_prompts, save, tool_prompts

# Two generic LongBench question strings also occur in this math problem.
EXCLUDE = {"reason-00035"}


def training_plan(manifest, inputs):
    packets = {r["name"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    rows = list(map(json.loads, (inputs / "train.jsonl").read_text().splitlines()))
    seen = set()
    for row in rows:
        item = packets[row["name"]]
        group = item["group"] or item["name"]
        if row.get("origin") not in ("source", "native") or "snapshot" in row or not {"slots", "until"} <= row.keys():
            raise ValueError("Expected the plan from turns.py with frozen base prefixes")
        if (item["split"] != "train" or row["split"] != "train" or item["name"] in EXCLUDE
                or group in seen or row["task"] != item["task"]):
            raise ValueError("Expected one training window per group")
        seen.add(group)
    return rows


def window(rng, item, tokens, first, last, origin):
    """first and last are inclusive label positions. Keep EOS even off page boundaries."""
    size = 1024 if last < 131072 and last - max(first, 2561) >= 768 else 512
    book = item["task"] == "book"
    edge = "continuation" if book else "end"
    p = (last + 3) // 4 * 4 - size
    if first > 2560 and last - first >= size and rng.randrange(2) and not book:
        edge, p = "start", (first - 1) // 4 * 4
    skip, until = max(0, first - p - 1), min(size, last - p)
    if p < 2560 or 0 < p % 8192 < 9 or until - skip < 128:
        return None
    if not book and tokens[last] != 248046:
        raise ValueError("Incomplete assistant turn")
    # Never use the next tool observation as a label or as padding.
    t = tokens[:p + until + 1]
    t = np.pad(t, (0, size - until), constant_values=248044)
    if item["task"] in ("search", "swe") and p <= 131072:
        slots = (716, 2621)
    elif p <= 65536:
        slots = (585, 716)
    elif p <= 262144:
        slots = (585, 956, 2867)
    else:
        slots = (2730, 7782)
    row = dict(name=item["name"], split="train", task=item["task"], source_hash=sha256(t.tobytes()).hexdigest(),
               origin=origin, prefix=p, edge=edge, window=size, skip=skip, until=until, slots=rng.choice(slots))
    return row, t


def annotated(rng, item, tokens):
    if item["task"] == "book":
        a, b, _ = item["spans"][-1]
        return window(rng, item, tokens, a, min(b, item["unpadded"]) - 1, "source")
    # Include protocol tokens inside an assistant message. Exclude user and tool messages.
    tag = "asst/think" if item["task"] in ("swe", "reason", "search") else "asst/content"
    stops = np.flatnonzero(tokens[:item["unpadded"]] == 248046)
    starts = [a for a, _, role in item["spans"] if role == tag]
    rng.shuffle(starts)
    for a in starts:
        j = np.searchsorted(stops, a)
        if j < len(stops):
            last = int(stops[j])
            if item["task"] in ("search", "swe", "reason") and last - max(2561, a) < 512:
                continue
            result = window(rng, item, tokens, a, last, "source")
            if result:
                return result


def build(args):
    from fluency import repetition

    rng = random.Random(SEED + 3)
    rows, used = [], set()
    args.out.mkdir()

    def keep(result):
        row, tokens = result
        np.savez(args.out / (row["name"] + ".npz"), tokens=tokens)
        rows.append(row)

    for prompts, files in ((rollout_prompts(args.manifest), args.rollouts),
                           (tool_prompts(args.manifest), args.tools)):
        for item, source, n, ids, stop in checked_rollouts(prompts, args.inputs, files):
            used.add(item["group"] or item["name"])
            if stop != 248046 or len(ids) < 127:
                continue
            stats = repetition(ids)
            tool = "prompt" in item
            if stats["period"] or stats["duplicate"] > (0.20 if tool else 0.05) * stats["spans"]:
                continue
            if tool:
                tags = [i for i in ids if i >= 248044]
                if tags != [248069] + [248058, 248059] * (len(tags) // 2):
                    continue
            tokens = np.concatenate((source[:n], np.asarray([*ids, stop], dtype=source.dtype)))
            result = window(rng, item, tokens, n, n + len(ids), "native")
            if result:
                keep(result)

    data = [r for r in map(json.loads, args.manifest.read_text().splitlines())
            if r["split"] == "train" and r["name"] not in EXCLUDE]
    rng.shuffle(data)
    data.sort(key=lambda r: r["unpadded"] < 245760)
    remaining = dict(swe=152, search=128, reason=96, chat=32, book=80, gov=72, qa=12, zh=32)
    for item in data:
        group = item["group"] or item["name"]
        task = item["task"]
        if group in used or not remaining[task]:
            continue
        with np.load(args.inputs / (item["name"] + ".npz"), allow_pickle=False) as src:
            tokens = src["tokens"]
        if sha256(tokens.tobytes()).hexdigest() != item["sha256"]:
            raise ValueError("Unexpected input")
        result = annotated(rng, item, tokens)
        if result:
            keep(result)
            used.add(group)
            remaining[task] -= 1
    if any(remaining.values()):
        raise ValueError(f"Missing audited turns: {remaining}")
    rng.shuffle(rows)
    dev = plan(args.manifest, "dev")
    for row in dev:
        filename = row["name"] + ".npz"
        shutil.copyfile(args.inputs / filename, args.out / filename)
    save(args.out / "train.jsonl", rows)
    save(args.out / "dev.jsonl", dev)
    training_plan(args.manifest, args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("manifest", "inputs", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("rollouts", "tools"):
        parser.add_argument("--" + key, type=Path, nargs="+", required=True)
    build(parser.parse_args())
