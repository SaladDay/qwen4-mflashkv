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


def runs(folders, *, allow_mapped=False):
    data = {}
    for folder in folders:
        for f in sorted(folder.glob("*.json")):
            if not f.name.endswith(".scores.json"):
                check(f.stem not in data, f)
                data[f.stem] = (folder, json.loads(f.read_text()))
    stores = {r.get("transport") for _, r in data.values()}
    check(stores <= {None} or (allow_mapped and stores == {"mapped_host"}),
          "Mapped pages require a separate quality or QA table")
    return data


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


def decode(folders):
    prompts = {}
    for name, (folder, data) in runs(folders).items():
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


def quality(folders, controls=None):
    data = runs(folders, allow_mapped=True)
    references = {}
    for name, (folder, run) in data.items():
        original = run["mode"] in ("hbm", "offload_m0_v2") and not (run.get("early_index") or run.get("adaptation_sha256"))
        if (name in controls if controls else original):
            references.setdefault((run["context"], run["batch"]), []).append(name)
    for name, (folder, run) in data.items():
        rows = run["rows"]
        n, bs = run["context"], run["batch"]
        check(len(rows) == bs and len({r["sha256"] for r in rows}) == bs, name)
        check(all(len(r["nll"]) == 255 for r in rows), name)
        nll = [fmean(r["nll"]) for r in rows]
        ppl = math.exp(fmean(nll))
        check(math.isclose(run["ppl"], ppl), name)
        metrics = dict.fromkeys(("recall", "core32", "history_mass", "total_mass"))
        if not controls and run["mode"] in ("offload_m3_v2", "offload_prev", "offload_native"):
            with (folder / f"{name}.csv").open() as f:
                values = list(csv.DictReader(f))
            expect = {(l, b, s) for l in range(3, 40, 4) for b in range(bs) for s in range(17, 256, 15)}
            check(len(values) == len(expect) and
                  {(int(r["layer"]), int(r["row"]), int(r["step"])) for r in values} == expect, name)
            for key in metrics:
                vals = [float(r[key]) for r in values]
                check(all(-.002 <= v <= 1.002 for v in vals), name)
                metrics[key] = fmean(vals)
        for ref in references[n, bs]:
            targets = data[ref][1]["rows"]
            for a, b in zip(rows, targets, strict=True):
                check(all(a[k] == b[k] for k in ("sha256", "target_sha256")), (name, ref))
            delta = [a - fmean(b["nll"]) for a, b in zip(nll, targets, strict=True)]
            change, lo, hi = paired(delta, lambda x: 100 * math.expm1(x))
            # A cross-model attention replay is tied to a single teacher run.
            observed = metrics
            if (folder / f"{name}.pages.npz").exists() and not (data[ref][0] / f"{ref}.pages.npz").exists():
                observed = dict.fromkeys(metrics)
            volume = reads(run["stats"], 255 * len(run["stats"]))
            # Mapped reads exercise page selection without a storage device.
            traffic = (dict(mapped_pages_per_step=volume * 256) if run.get("transport") == "mapped_host"
                       else dict(read_mib_step=volume))
            yield dict(run=name, reference=ref, positions=255*bs, ppl=ppl,
                       delta_pct=change, low95=lo, high95=hi, **observed, **traffic)


def development(folders):
    return quality(folders, {"switchorig", "natdevgain", "natdevpure"})


def qa(folders):
    controls = {}
    by_run = {}
    for name, (folder, run) in runs(folders, allow_mapped=True).items():
        rows = [x for c in run["cells"] for x in c["rows"]]
        prompts = [(r["sha256"], r["questions"]) for r in rows]
        scores = json.loads((folder / f"{name}.scores.json").read_text())
        check(run["complete"] and controls.setdefault(len(rows), prompts) == prompts, name)
        check([s["id"] for s in scores] == [q for r in rows for q in r["questions"]], name)
        check(len(scores) == 8 * len(rows) == len(set(s["id"] for s in scores)), name)
        by_run[name] = scores
    for name, scores in by_run.items():
        ref = {64: "qaref1m", 256: "qaref256", 1024: "qaorig32"}[len(scores)]
        # Eight questions share one prompt. Resample complete prompts.
        diff = [a["f1"] - b["f1"] for a, b in zip(scores, by_run[ref], strict=True)]
        change, lo, hi = paired([fmean(diff[i:i+8]) for i in range(0, len(diff), 8)], lambda x: 100*x)
        yield dict(run=name, reference=ref, requests=len(scores)//8, questions=len(scores),
                   **{key: fmean(r[key] for r in scores) for key in ("parsed", "em", "f1")},
                   f1_delta_pp=change, low95=lo, high95=hi)


def overlap(folders):
    prompts = {}
    for name, (folder, data) in runs(folders).items():
        a, b = data["profiled"], data["timed"]
        ids = data["prompts"], data["target_sha256"]
        check(prompts.setdefault(data["context"], ids) == ids, name)
        check(len(a["times_ms"]) == 40 and len(b["times_ms"]) == 155, name)
        yield dict(run=name, **summarize(folder / f"{name}.csv.gz"),
                   profiled_mib=reads([a["stats"]], 40), timed_mib=reads([b["stats"]], 155),
                   mean_ms=fmean(b["times_ms"]), timed_tps=data["batch"] * 1000 / fmean(b["times_ms"]))


def completion(folders):
    inputs = None
    for name, (_, run) in runs(folders).items():
        rows, waves = run["rows"], run["waves"]
        bs, cap = run["batch"], run["cap"]
        ids = [r["sha256"] for r in rows]
        spec = (ids, cap, run["context"], run["chunk"], run["fp8_linear"])
        if inputs is None:
            inputs = spec
        check(inputs == spec and len(rows) == len(set(ids)) == bs, name)
        cursor = 0
        for w in waves:
            n = min(run["wave"], bs-cursor)
            check(w["start"] == cursor and n == w["batch"] > 0, name)
            part = rows[cursor:cursor+n]
            check(all(0 <= x["tokens"] <= cap and x["stopped"] == (x["tokens"] < cap)
                      for x in part), name)
            check(max(r["tokens"]+int(r["stopped"]) for r in part) == w["steps"], name)
            check(0 < w["prefill_s"] + w["setup_s"] <= w["wall_s"], name)
            cursor += n
        check(cursor == bs and 0 < sum(w["wall_s"] for w in waves) <= run["wall_s"], name)
        useful = sum(r["tokens"] for r in rows)
        yield dict(run=name, requests=bs, context=run["context"], batches=len(waves),
                   stopped=sum(r["stopped"] for r in rows), generated=useful,
                   prefill_prepare_s=sum(w["prefill_s"]+w["setup_s"] for w in waves),
                   wall_s=run["wall_s"], tokens_per_wall_second=useful/run["wall_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--baseline", type=Path, help="Include measurements from an earlier release")
    args = p.parse_args()
    check((args.results / "quality").is_dir(), args.results)
    args.out.mkdir()
    roots = [args.results]
    if args.baseline:
        check((args.baseline / "quality").is_dir(), args.baseline)
        roots.insert(0, args.baseline)
    for table in (decode, quality, qa, overlap, completion, development):
        write(args.out / f"{table.__name__}.csv", table([root / table.__name__ for root in roots]))
