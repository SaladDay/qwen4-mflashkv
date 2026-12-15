"""Recompute the release tables from per-step and per-request measurements (Python 3.11+)."""

import argparse
import csv
import json
import math
from pathlib import Path
from random import Random
from statistics import fmean

from overlap import summarize


def check(ok, where):
    if not ok:
        raise ValueError(f"Inconsistent records in {where}")


def runs(folder):
    return {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))
            if not f.name.endswith(".scores.json")}


def write(path, records):
    rows = list(records)
    if rows:
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def reads(stats, n):
    if not stats:
        return None
    for s in stats:
        check(not s["timeout_flag"] and s["lookups"] == s["hits"] + s["misses"], "I/O counters")
    return sum(s["misses"] for s in stats) / (256 * n)


def decode(folder):
    prompts = {}
    for name, data in runs(folder).items():
        info, cells = data["info"], data["cells"]
        check(data["complete"] and cells, name)
        batches = [cells] if "wave" in info else [[c] for c in cells]
        for batch in batches:
            n = batch[0]["seq_len"]
            bs = sum(c["bs"] for c in batch)
            if batch[0]["status"] == "CAPACITY_CUTOFF":
                check(len(batch) == 1 and bs * (n + info["allocator_reserve"]) > info["max_total_num_tokens"], name)
                continue
            ids, times, delivered, stats = [], [], 0, []
            for c in batch:
                check(c["status"] == "OK" and c["seq_len"] == n and len(c["rows"]) == c["bs"], name)
                check(len(c["times_ms"]) == c["timed_steps"] == 245 and min(c["times_ms"]) > 0, name)
                check(sum(max(0, r["stop"] - 11) for r in c["rows"]) == c["delivered"], name)
                ids.extend(r["sha256"] for r in c["rows"])
                times.extend(c["times_ms"])
                delivered += c["delivered"]
                if c["stats"]:
                    stats.append(c["stats"])
            check(len(set(ids)) == bs and prompts.setdefault((bs, n), ids) == ids, name)
            pages = None
            if stats:
                c, = batch
                seed = c["warm_seed_pages"]
                if seed is None:
                    check(c["stats"]["mode"] == 3, name)
                    seed = bs * (n // 4) * 10
                pages = (c["prefill_reads"] + seed) / 262144
            yield dict(run=name, requests=bs, context=n, batches=len(batch),
                       kv_gib=bs*n*10240/2**30, pool_gib=info.get("hbm_slots", 0)/262144,
                       decode_tps=bs*245000/sum(times), useful_tps=delivered*1000/sum(times),
                       delivered=delivered, timed_seconds=sum(times)/1000,
                       read_mib_step=reads(stats, len(times)), prefill_read_gib=pages,
                       prefill_prepare_s=sum(c["prefill_s"] + c["prepare_s"] for c in batch),
                       wall_s=sum(c["batch_wall_s"] for c in batch))


def paired(deltas, transform):
    rng = Random(20261214)
    boot = sorted(transform(fmean(rng.choices(deltas, k=len(deltas)))) for _ in range(10000))
    return transform(fmean(deltas)), boot[249], boot[9749]


def quality(folder):
    data = runs(folder)
    references = {}
    for name, run in data.items():
        if run["mode"] in ("hbm", "offload_m0_v2"):
            references.setdefault((run["context"], run["batch"]), []).append(name)
    for name, run in data.items():
        rows = run["rows"]
        n, bs = run["context"], run["batch"]
        check(len(rows) == bs and len({r["sha256"] for r in rows}) == bs, name)
        check(all(len(r["nll"]) == 255 for r in rows), name)
        nll = [fmean(r["nll"]) for r in rows]
        ppl = math.exp(fmean(nll))
        check(math.isclose(run["ppl"], ppl), name)
        metrics = dict.fromkeys(("recall", "core32", "history_mass", "total_mass"))
        if run["mode"] in ("offload_m3_v2", "offload_prev"):
            with (folder / f"{name}.csv").open() as f:
                values = list(csv.DictReader(f))
            expect = {(l, b, s) for l in range(3, 40, 4) for b in range(bs) for s in range(17, 256, 15)}
            check(len(values) == len(expect) and
                  {(int(r["layer"]), int(r["row"]), int(r["step"])) for r in values} == expect, name)
            for key in metrics:
                metrics[key] = fmean(float(r[key]) for r in values)
        for ref in references[n, bs]:
            targets = data[ref]["rows"]
            for a, b in zip(rows, targets, strict=True):
                check(all(a[k] == b[k] for k in ("sha256", "target_sha256")), (name, ref))
            delta = [a - fmean(b["nll"]) for a, b in zip(nll, targets, strict=True)]
            change, lo, hi = paired(delta, lambda x: 100 * math.expm1(x))
            yield dict(run=name, reference=ref, positions=255*bs, ppl=ppl,
                       delta_pct=change, low95=lo, high95=hi, **metrics,
                       read_mib_step=reads(run["stats"], 255))


def qa(folder):
    controls = {}
    by_run = {}
    for name, run in runs(folder).items():
        rows = [x for c in run["cells"] for x in c["rows"]]
        prompts = [(r["sha256"], r["questions"]) for r in rows]
        scores = json.loads((folder / f"{name}.scores.json").read_text())
        check(run["complete"] and controls.setdefault(len(rows), prompts) == prompts, name)
        check([s["id"] for s in scores] == [q for r in rows for q in r["questions"]], name)
        check(len(scores) == 8 * len(rows) == len(set(s["id"] for s in scores)), name)
        by_run[name] = scores
    for name, scores in by_run.items():
        ref = "qaref1m" if len(scores) == 64 else "qaref256"
        # Eight questions share one prompt. Resample complete prompts.
        diff = [a["f1"] - b["f1"] for a, b in zip(scores, by_run[ref], strict=True)]
        change, lo, hi = paired([fmean(diff[i:i+8]) for i in range(0, len(diff), 8)], lambda x: 100*x)
        yield dict(run=name, reference=ref, requests=len(scores)//8, questions=len(scores),
                   **{key: fmean(r[key] for r in scores) for key in ("parsed", "em", "f1")},
                   f1_delta_pp=change, low95=lo, high95=hi)


def overlap(folder):
    prompts = {}
    for name, data in runs(folder).items():
        a, b = data["profiled"], data["timed"]
        ids = data["prompts"], data["target_sha256"]
        check(prompts.setdefault(data["context"], ids) == ids, name)
        check(len(a["times_ms"]) == 40 and len(b["times_ms"]) == 155, name)
        yield dict(run=name, **summarize(folder / f"{name}.csv.gz"),
                   profiled_mib=reads([a["stats"]], 40), timed_mib=reads([b["stats"]], 155),
                   mean_ms=fmean(b["times_ms"]), timed_tps=data["batch"] * 1000 / fmean(b["times_ms"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    check((args.results / "quality").is_dir(), args.results)
    args.out.mkdir()
    for table in (decode, quality, qa, overlap):
        write(args.out / f"{table.__name__}.csv", table(args.results / table.__name__))
