"""Freeze an auditable manifest before running the teacher or fitting a predictor."""

import argparse
from bisect import bisect_left
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from fingerprints import grams, sketch
from prepare import REJECTED, SPLITS, TASKS, records, sample
from search_trace import normalize


def check_questions(row, ids, tok, refs):
    start, end, _ = row["spans"][-1]
    prefix, offsets = tok.model.decode_with_offsets(ids[:start].tolist())
    reply = tok.decode(ids[start:end])
    gaps = []
    answers = []
    citations = 0
    for k, i in enumerate(row["targets"], 1):
        source = refs[row["sources"][i]]
        context, labels = source["context"], source["supporting_facts"]
        docs = dict(zip(context["title"], context["sentences"], strict=True))
        if f"{k}. {source['question']}" not in prefix:
            raise ValueError(f"Missing question in {row['name']}")
        locations, evidence = {}, []
        for title, index in zip(labels["title"], labels["sent_id"], strict=True):
            lines = [s.strip() for s in docs[title]]
            article = f"[{title}]\n" + " ".join(lines)
            at = prefix.find(article)
            if at < 0 or not lines[index]:
                raise ValueError(f"Missing evidence in {row['name']}")
            locations.setdefault(title, bisect_left(offsets, at))
            evidence.append(f"[{title}] {lines[index]}")
        citations += len(evidence)
        gaps.append(max(locations.values()) - min(locations.values()))
        answers.append(f"{k}. " + "\n".join(evidence + ["Answer: " + source["answer"]]))
    if len(row["answer_positions"]) != len(answers):
        raise ValueError("Missing QA anchor")
    if "\n\n".join(answers).strip() != reply:
        raise ValueError(f"Reference mismatch in {row['name']}")
    return {"evidence": citations, "article_gaps": gaps}


def reserved(data, tok):
    keep = set()
    for name, col in (("gov-test", "report"), ("gov-val", "report"), ("pg-test", "text")):
        for _, r in records(data, name, [col]):
            keep.update(sketch(grams(tok.tokenize_segment(r[col]))))
    return keep


def check(row, folder):
    name = row["name"]
    with np.load(folder / (name + ".npz"), allow_pickle=False) as f:
        ids, pos = f["tokens"], f["pos"]
    n = row["unpadded"]
    if (len(ids) != row["length"] or len(ids) % 4 or not 0 <= len(ids) - n < 4
            or ids.min() < 0 or ids.max() >= 248320 or len(pos) != row["sampled"]
            or sha256(ids.tobytes()).hexdigest() != row["sha256"]
            or sha256(pos.tobytes()).hexdigest() != row["positions_sha256"]
            or not np.array_equal(sample(ids, row["spans"], row["sha256"], row["split"],
                                         row.get("answer_positions", ())), pos)):
        raise ValueError(name)
    role = np.zeros(n, dtype=bool)
    for b, e, kind in row["spans"]:
        if not 0 <= b < e <= n or kind not in ("asst/think", "asst/content", "tc/body", "continuation"):
            raise ValueError(name)
        role[b:e] = True
    if not role[pos].all() or np.any(ids[pos] >= 248044):
        raise ValueError(f"Non-generation position in {name}")
    if row["task"] != "book":
        # Independently parse the serialized role boundaries.
        start = np.flatnonzero(ids == 248045)
        end = np.flatnonzero(ids == 248046)
        idx = np.searchsorted(start, pos) - 1
        if (len(start) != len(end) or start[0] != 0 or end[-1] != n - 2
                or (idx < 0).any() or (ids[start[idx] + 1] != 74455).any() or (pos >= end[idx]).any()):
            raise ValueError(f"Invalid chat template in {name}")
    return ids[:n], pos


def local_overlap(h, reserved_hashes):
    # A duplicated passage can disappear in the average of a million-token packet.
    peak = 0.
    for offset in range(0, len(h) - 2048, 2048):
        section = sketch(h[offset:offset+4096])
        if len(section) >= 32:
            peak = max(peak, len(reserved_hashes & section) / len(section))
    return peak


def copied_fraction(h, spans):
    # Locate the earliest occurrence once. Test each reply against everything
    # already visible at that turn, including intervening tool outputs.
    _, first, index = np.unique(h, return_index=True, return_inverse=True)
    peaks = []
    for b, e, _ in spans:
        if e - b >= 256:
            peaks.append(float(np.mean(first[index[b:e-31]] + 32 <= b)))
    return max(peaks, default=0.)


def audit(args):
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    official = reserved(args.data, tok)
    rows = [json.loads(x) for task in TASKS
            for x in (args.folder / f"{task}.jsonl").read_text().splitlines()]
    wanted = {r["sources"][i] for r in rows if r["task"] == "qa" for i in r["targets"]}
    refs = {key: r for part in ("qa", "qa2") for key, r in records(args.data, part) if key in wanted}
    traces = {r["sources"][0] for r in rows if r["task"] == "search"}
    grounded = set()
    for ref, trace in records(args.data, "search"):
        if ref in traces:
            gold = normalize(trace["answer"])
            if any(gold in normalize(m["content"]) for m in trace["trajectory"][3:-1:2]):
                grounded.add(ref)
            traces.remove(ref)
            if not traces:
                break
    seen, groups, sources, accepted, stats = set(), {}, set(), [], []
    earlier, replies = set(), set()
    for split in SPLITS:
        current = set()
        held_out = official | earlier
        for r in rows:
            if r["split"] != split:
                continue
            a, pos = check(r, args.folder)
            evidence = check_questions(r, a, tok, refs) if r["task"] == "qa" else {}
            if (r["sha256"] in seen or sources.intersection(r["sources"])
                    or (r["group"] and groups.setdefault(r["group"], split) != split)):
                raise ValueError(f"Duplicate source or split violation: {r['name']}")
            seen.add(r["sha256"])
            sources.update(r["sources"])
            h = grams(a)
            total = sketch(h)
            # Measure repeated passages inside actual responses. Evidence quotes in
            # QA are requested explicitly and must be found in the source articles.
            reply = np.concatenate([h[b:max(b, e-31)] for b, e, _ in r["spans"]])
            unique = np.unique(reply)
            reply_keys = set(unique[(unique >> 61) == 0].tolist())
            first = r["spans"][0][0]
            copy = np.isin(unique, h[:max(0, first-31)]).mean() if len(unique) else 0.
            repeat = 1 - len(unique) / max(1, len(reply))
            external = len(official & total) / max(1, len(total))
            cross = len(earlier & total) / max(1, len(total))
            duplicate = len(replies & reply_keys) / max(1, len(reply_keys))
            peak = local_overlap(h, held_out)
            copied_turn = copied_fraction(h, r["spans"]) if len(r["spans"]) > 1 else 0.
            flags = []
            if any(r["sources"][i] in REJECTED for i in r.get("targets", ())):
                flags.append("reviewed_reference")
            if r["task"] == "search" and r["sources"][0] not in grounded:
                flags.append("answer_absent_from_results")
            if peak > .40:
                flags.append("local_overlap")
            if copied_turn > .85:
                flags.append("copied_turn")
            if external > .05:
                flags.append("external_overlap")
            if cross > .15:
                flags.append("cross_split_overlap")
            if duplicate > .12 and len(reply_keys) >= 8:
                flags.append("repeated_answer")
            if repeat > .25:
                flags.append("loop")
            if r["task"] != "qa" and copy > .45:
                flags.append("answer_in_prompt")
            stats.append(dict(name=r["name"], split=split, task=r["task"], tokens=len(a),
                              sampled=len(pos), late=int((pos >= len(a)*.875).sum()),
                              external=external, cross=cross, duplicate=duplicate,
                              local_overlap=peak, copied_turn=copied_turn, repeated=repeat, copied=float(copy), exclude=flags, **evidence))
            if not flags:
                accepted.append(r)
                if split != "train":
                    current.update(total)
                replies.update(reply_keys)
        earlier.update(current)
        print(split, len(current), "reserved fingerprints", flush=True)

    for path, out in (("manifest", accepted), ("screening", stats)):
        with (args.out / f"{path}.jsonl").open("x") as f:
            for row in out:
                print(json.dumps(row, separators=(",", ":")), file=f)
    print("excluded", Counter(x for s in stats for x in s["exclude"]))
    for split in SPLITS:
        keep = [r for r in accepted if r["split"] == split]
        print(split, len(keep), sum(r["length"] for r in keep),
              sum(r["sampled"] for r in keep), Counter(r["task"] for r in keep))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    audit(args)
