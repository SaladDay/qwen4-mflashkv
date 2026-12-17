"""Rebuild paired comparisons for Shared and Aligned from the published per-example scores."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean

from summarize import check, paired, write


ARMS = {"full": "q", "rel": "r", "widen": "z", "alignzero": "azero"}


def contrast(metric, scores, references, *, ppl=False):
    """Map each sampling unit to an answer score or its mean negative log likelihood."""
    scale = (lambda x: 100 * math.expm1(x)) if ppl else (lambda x: 100 * x)
    score = math.exp if ppl else scale
    for model in ("widen", "alignzero"):
        candidate = scores[model]
        for name in references:
            # Only Shared has a same-weight on-demand QA control.
            if name == "unrestricted" and model != "widen":
                continue
            control = scores[name]
            check(candidate.keys() == control.keys(), (metric, model, name))
            change, low, high = paired([x - control[k] for k, x in candidate.items()], scale)
            yield dict(
                metric=metric, estimate="relative_pct" if ppl else "pp", n=len(candidate),
                candidate=model, reference=name, candidate_score=score(fmean(candidate.values())),
                reference_score=score(fmean(control.values())), delta=change, low95=low, high95=high,
            )


def instructions(joint):
    scores = {}
    for name in ("original", "linear", *ARMS):
        # GPU-only instruction following has no page placement policy.
        weights = "align" if name == "alignzero" else name
        records = (joint / "instructions" / f"{weights}.jsonl").read_text().splitlines()
        scores[name] = {r["key"]: int(all(r["strict"])) for r in map(json.loads, records)}
        check(len(records) == len(scores[name]) == 541, name)
    yield from contrast("ifeval_strict", scores, ["original", "linear", "full", "rel"])


def longbench(joint):
    scores, examples = {}, {}
    for name in ARMS:
        with (joint / "longbench" / name / "paired.csv").open() as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            i = int(r["index"])
            ref = (r["sha256"], int(r["length"]), r["original_output_sha256"], int(r["original_correct"]))
            check(examples.setdefault(i, ref) == ref, (name, i))
        scores[name] = {int(r["index"]): int(r["joint_correct"]) for r in rows}
        check(len(rows) == len(scores[name]) == 503, name)
    scores["original"] = {k: r[3] for k, r in examples.items()}
    yield from contrast("longbench_v2", scores, ["original", "full", "rel"])
    matches = json.loads((joint / "training/heldout.json").read_text())["longbench_matches"]
    below = {k for k, r in examples.items() if r[1] < 262144}
    for suffix, ids in (
        ("excluding_question_matches", examples.keys() - set(matches)),
        ("below_256K", below),
        ("at_least_256K", examples.keys() - below),
    ):
        subset = {m: {k: x for k, x in row.items() if k in ids} for m, row in scores.items()}
        yield from contrast("longbench_v2_" + suffix, subset, ["original"])


def concurrent(root, size, batch):
    loss, answers = {}, {}
    for name, tag in {**ARMS, "original": "ref"}.items():
        stem = "refnat" if name == "original" else "ppl" + tag
        rows = json.loads((root / "native/quality" / f"{stem}{size}.json").read_text())["rows"]
        loss[name] = {(r["sha256"], r["target_sha256"]): fmean(r["nll"]) for r in rows}
        check(len(rows) == len(loss[name]) == batch and all(len(r["nll"]) == 255 for r in rows), name)
    methods = {**ARMS, "original": "ref"}
    if size == "1m":
        methods["unrestricted"] = "free"
    for name, tag in methods.items():
        folder = "lookahead" if name == "original" else "native"
        questions = json.loads((root / folder / "qa" / f"qa{tag}{size}.scores.json").read_text())
        check(len(questions) == 8 * batch and all(q["row"] == i // 8 for i, q in enumerate(questions)), name)
        answers[name] = {}
        for i in range(0, len(questions), 8):
            group = questions[i:i + 8]
            answers[name][tuple(q["id"] for q in group)] = fmean(q["f1"] for q in group)
        check(len(answers[name]) == batch, name)
    controls = ["original", "full", "rel"]
    yield from contrast("ppl_" + size, loss, controls, ppl=True)
    yield from contrast("packed_f1_" + size, answers, [k for k in controls + ["unrestricted"] if k in answers])


def compare(root):
    yield from instructions(root / "joint")
    yield from longbench(root / "joint")
    yield from concurrent(root, "256", 32)
    yield from concurrent(root, "1m", 8)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    write(args.output, compare(args.results))
