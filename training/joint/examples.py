"""Deterministic supervised continuations from the audited split."""

import json
import random
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

WINDOW = 256
SEED = 16327


def examples(path, split):
    if split not in ("train", "dev"):
        raise ValueError("Only audited training and development packets are allowed")
    for r in map(json.loads, Path(path).read_text().splitlines()):
        if r["split"] != split:
            continue
        # Last eligible response. All next-token targets belong to the annotated span.
        spans = []
        for a, b, kind in r["spans"]:
            lo = max(2560, (a + 2) // 4 * 4)
            hi = (min(r["unpadded"], b) - 1 - WINDOW) // 4 * 4
            if hi >= lo:
                spans.append((lo, hi, kind))
        if not spans:
            continue
        lo, hi, kind = spans[-1]
        # Keep the beginning of a very long continuation in range of its prompt.
        rng = random.Random(SEED + int(r["sha256"][:12], 16))
        pos = lo + 4 * rng.randint(0, (hi - lo) // 4)
        if r["task"] == "book":
            pos = max(pos, hi - 2048)
        yield dict(
            name=r["name"], split=split, task=r["task"], source_hash=r["sha256"], prefix=pos, span=kind
        )


def save(path, rows):
    with Path(path).open("x") as file:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=file)
    print(path, len(rows), sum(r["prefix"] for r in rows), sha256(Path(path).read_bytes()).hexdigest())


def plan(path, split):
    # Fill the length buckets round-robin within each data source.
    tasks = defaultdict(lambda: defaultdict(list))
    for row in examples(path, split):
        tasks[row["task"]][(row["prefix"] - 1).bit_length()].append(row)
    rng = random.Random(SEED)
    selected = []
    for name in sorted(tasks):
        groups = tasks[name]
        for b in groups.values():
            rng.shuffle(b)
        if split == "dev":
            keys = sorted(groups)
            for k in [keys[0], keys[-1], keys[len(keys) // 2]]:
                selected.append(groups[k].pop())
        else:
            order = sorted(groups, reverse=True)
            for _ in range(112):
                k = order.pop(0)
                selected.append(groups[k].pop())
                if groups[k]:
                    order.append(k)
    rng.shuffle(selected)
    return selected


def continuations(path, snapshot):
    """Widen the supervised suffix on packets unused by the first joint phase."""
    # Preserve short chat and QA examples. One response per source group.
    limits = dict(book=115, chat=150, gov=448, qa=25, reason=418, search=208, swe=418, zh=10)
    rows = [r for r in map(json.loads, Path(path).read_text().splitlines()) if r["split"] == "train"]
    used = {r["name"] for r in plan(path, "train")}
    groups = {r["group"] for r in rows if r["name"] in used and r["group"]}
    rng = random.Random(SEED + 1)
    selected = defaultdict(list)
    rng.shuffle(rows)
    for r in rows:
        if r["name"] in used or r["group"] in groups:
            continue
        for a, b, kind in reversed(r["spans"]):
            # Annotated responses only, omitting tool input and reasoning traces.
            if kind not in ("asst/content", "continuation"):
                continue
            end = (min(b, r["unpadded"]) - 1) // 4 * 4
            # Leave enough tokens for the PLE convolution in the final prefill chunk.
            if end < 2816 or end < a + 255:
                continue
            window = max(
                n for n in (256, 512, 768, 1024) if end - n >= 2560 and end - a + 1 >= max(256, n - 128)
            )
            p = end - window
            if 0 < p % 8192 < 9:
                p -= p % 8192
            skip = max(a - 1 - p, 0)
            if window - skip < 256:
                continue
            if r["group"]:
                groups.add(r["group"])
            selected[r["task"]].append(
                dict(
                    name=r["name"],
                    split="train",
                    task=r["task"],
                    source_hash=r["sha256"],
                    prefix=p,
                    span=kind,
                    window=window,
                    skip=skip,
                    snapshot=snapshot,
                )
            )
            break
    answer = []
    for name, target in limits.items():
        # Retain all eligible very long examples.
        group = sorted(selected[name], key=lambda r: r["prefix"] < 245760)
        if len(group) < target:
            raise ValueError(f"Not enough independent {name} responses")
        answer.extend(group[:target])
    rng.shuffle(answer)
    return answer


def responses(path):
    """Train answer starts and natural endings, with one window per source group."""
    by_task = defaultdict(list)
    for row in map(json.loads, Path(path).read_text().splitlines()):
        if row["split"] != "train":
            continue
        start, end, role = row["spans"][-1]
        if role == "asst/content" and end - start >= WINDOW and end < row["unpadded"]:
            by_task[row["task"]].append(row)

    rng = random.Random(SEED)
    used, selected = set(), []
    for task, count in dict(gov=64, zh=28, qa=28, chat=16, reason=24, swe=40, search=24).items():
        group = by_task[task]
        rng.shuffle(group)
        # Keep long contexts represented without making every update a 1M prefill.
        group.sort(key=lambda row: row["spans"][-1][0] < 245760)
        for edge in ("end", "start"):
            remaining = count
            for row in group:
                uid = row["group"] or row["name"]
                start, end, role = row["spans"][-1]
                # End windows predict the actual end-of-turn marker as the final label.
                p = end - WINDOW if edge == "end" else (start - 1) // 4 * 4
                if uid in used or p < 2560 or p % 4 or 0 < p % 8192 < 9:
                    continue
                selected.append(dict(
                    name=row["name"], split="train", task=task, source_hash=row["sha256"],
                    prefix=p, span=role, skip=max(0, start - p - 1), edge=edge,
                ))
                used.add(uid)
                remaining -= 1
                if not remaining:
                    break
            if remaining:
                raise ValueError(f"Insufficient {task} response {edge} windows")
    rng.shuffle(selected)
    return selected


def rollout_prompts(path):
    """Fixed training-only sample of long requests. The answer text is never read."""
    groups = defaultdict(list)
    for row in map(json.loads, Path(path).read_text().splitlines()):
        if row["split"] != "train" or row["task"] not in ("gov", "qa", "zh"):
            continue
        (n, _, role), = row["spans"]
        if role == "asst/content" and 60000 <= n <= 1048576 - 8192:
            tier = 0 if n >= 900000 else 1 if n >= 245760 else 2
            groups[tier, row["task"]].append(row)

    rng = random.Random(SEED)
    result = []
    for tier, counts in enumerate(((18, 6, 10), (24, 12, 18), (32, 20, 20))):
        for task, count in zip(("gov", "qa", "zh"), counts, strict=True):
            result.extend(rng.sample(groups[tier, task], count))
    return sorted(result, key=lambda r: -r["spans"][0][0])


def tool_prompts(manifest):
    """Start a fresh assistant turn inside a solved training trace, before its reasoning."""
    rng = random.Random(SEED + 2)
    rows = [r for r in map(json.loads, Path(manifest).read_text().splitlines()) if r["split"] == "train"]
    rng.shuffle(rows)
    result = []
    for task, count in (("swe", 224), ("search", 128)):
        groups = set()
        for r in rows:
            if r["task"] != task or r["group"] in groups:
                continue
            starts = [a for a, _, role in r["spans"] if role == "asst/think" and 4096 <= a <= 131072 - 6144]
            if not starts:
                continue
            result.append(dict(r, prompt=rng.choice(starts)))
            groups.add(r["group"])
            if len(groups) == count:
                break
        if len(groups) != count:
            raise ValueError(f"Missing training groups for {task}")
    return sorted(result, key=lambda r: -r["prompt"])


def checked_rollouts(prompts, inputs, outputs):
    import numpy as np

    records = [json.loads(line) for p in outputs for line in p.read_text().splitlines()]
    results = {r["name"]: r for r in records}
    if len(records) != len(prompts) or set(results) != {r["name"] for r in prompts}:
        raise ValueError("Expected one rollout per training prompt")
    for item in prompts:
        name = item["name"]
        r = results[name]
        with np.load(inputs / (name + ".npz"), allow_pickle=False) as f:
            source = f["tokens"]
        n = item.get("prompt", item["spans"][0][0])
        ids = r["output_ids"]
        content = np.asarray(ids, dtype="<i4")
        if (sha256(source.tobytes()).hexdigest() != item["sha256"]
                or sha256(source[:n].tobytes()).hexdigest() != r["sha256"]
                or sha256(content.tobytes()).hexdigest() != r["output_sha256"]
                or n != r["length"] or len(ids) + int(r["stop"] is not None) > (6144 if "prompt" in item else 8192)
                or any(t in (248044, 248046) or not 0 <= t < 248320 for t in ids)):
            raise ValueError(f"Invalid rollout for {name}")
        yield item, source, n, ids, r["stop"]


def curate_rollouts(manifest, inputs, outputs, dest):
    """Rebuild the training inputs with actual greedy completions. No evaluation IDs."""
    import shutil

    import numpy as np
    from fluency import repetition

    rows = []
    window = 512
    interior = False
    for item, source, n, ids, stop in checked_rollouts(rollout_prompts(manifest), inputs, outputs):
        name = item["name"]
        stats = repetition(ids)
        if stop != 248046 or len(ids) < window or stats["period"] or stats["duplicate"] > .05 * stats["spans"]:
            continue
        end = n + len(ids)
        if end % 4 == 0:
            p, edge = end - window, "end"
        else:
            p, edge = ((n + end - window) // 8 * 4, "middle") if interior else ((n - 1) // 4 * 4, "start")
            interior = not interior
        if 0 < p % 8192 < 9:
            continue
        tokens = np.concatenate((source[:n], np.asarray([*ids, stop], dtype=source.dtype)))
        np.savez(dest / (name + ".npz"), tokens=tokens)
        rows.append(dict(name=name, split="train", task=item["task"], span="asst/content", prefix=p,
                         edge=edge, window=window, skip=max(0, n - p - 1), source_hash=sha256(tokens.tobytes()).hexdigest()))
    for r in plan(manifest, "dev"):
        filename = r["name"] + ".npz"
        shutil.copyfile(inputs / filename, dest / filename)
    random.Random(SEED).shuffle(rows)
    if not rows:
        raise ValueError("No eligible trajectories")
    return rows


def fingerprint(path):
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--refine", type=Path)
    mode.add_argument("--responses", action="store_true")
    mode.add_argument("--rollouts", type=Path, nargs="+", help="JSONL from rollout.py")
    parser.add_argument("--inputs", type=Path, help="Audited inputs for rollout preparation")
    args = parser.parse_args()
    if bool(args.rollouts) != bool(args.inputs):
        parser.error("Supply --inputs together with --rollouts")
    args.out.mkdir()
    for split in ("train", "dev"):
        if split == "train" and args.rollouts:
            rows = curate_rollouts(args.manifest, args.inputs, args.rollouts, args.out)
        elif split == "train" and args.responses:
            rows = responses(args.manifest)
        elif split == "train" and args.refine:
            rows = continuations(args.manifest, fingerprint(args.refine))
        else:
            rows = plan(args.manifest, split)
        save(args.out / (split + ".jsonl"), rows)
