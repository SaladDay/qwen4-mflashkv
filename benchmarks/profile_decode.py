"""Measure CUDA Graph occupancy and counter activity for Qwen4 decode on SM120."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sqlite3
from statistics import fmean

from overlap import OPS, require, summarize


COUNTERS = ("SMs Active", "SM Issue", "Tensor Active", "DRAM Read Bandwidth", "DRAM Write Bandwidth")


def extract(path, out):
    """Retain only relative times, kernel names and counters from a profiler export."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        kernels = db.execute("""
            SELECT k.start,k.end,k.correlationId,s.value
              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
             WHERE k.graphNodeId IS NOT NULL ORDER BY k.start,k.end""").fetchall()
        origin = kernels[0][0]
        graphs = {}
        with gzip.open(out / "kernels.csv.gz", "xt") as f:
            writer = csv.writer(f, lineterminator="\n")
            for a, b, launch, name in kernels:
                a, b = a - origin, b - origin
                bounds = graphs.setdefault(launch, [a, b])
                bounds[1] = max(bounds[1], b)
                writer.writerow((a, b, name))
        with (out / "graphs.csv").open("x", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(graphs.values())

        ids = {name.split(" [")[0]: i for i, name in db.execute(
            "SELECT metricId,metricName FROM TARGET_INFO_GPU_METRICS")}
        chosen = [ids[k] for k in COUNTERS]
        types = db.execute("SELECT DISTINCT typeId FROM GPU_METRICS").fetchall()
        require(len(types) == 1, "Profile a single GPU")
        query = "SELECT timestamp,metricId,value FROM GPU_METRICS WHERE metricId IN (?,?,?,?,?) ORDER BY timestamp"
        samples = defaultdict(dict)
        for t, key, value in db.execute(query, chosen):
            samples[t - origin][key] = value
        with gzip.open(out / "counters.csv.gz", "xt") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("ns", *COUNTERS))
            for t, values in samples.items():
                writer.writerow((t, *(values[k] for k in chosen)))


def family(name):
    # This mapping is specific to the pinned SGLang build and RTX 5090 decode graphs.
    if name in OPS:
        return None
    if name in ("Marlin", "route_warp_kernel", "moe_sum_reduce_kernel", "moe_align_block_size_kernel",
                "count_and_sort_expert_tokens_kernel", "_moe_align_small_numel_kernel"):
        return "MoE"
    if name in ("device_kernel", "scaled_mm_kernel", "per_token_quant_fp8_cta_kernel"):
        return "FP8 linear"
    if name in ("Kernel2", "splitKreduce_kernel"):
        return "Other GEMM"
    if name.startswith("qsa_index_") or name in ("kernel_kernel", "fast_topk_kernel", "score_resident",
                                                "mask_cold", "add_residency", "residency_delta"):
        return "Indexer"
    if name in ("SparsePagedAttentionKernel", "MergeKernel") or name.startswith("_fused_qk_rmsnorm_rope"):
        return "Sparse attention"
    if name.startswith(("kernel_cutlass_gdn", "_fused_qkvzba_causal_conv1d", "_layer_norm_fwd_1pass")):
        return "GDN"
    if name in ("qsa_tail_and_pages", "counted_access_kernel", "resolve", "emit", "update_price"):
        return "KV management"
    return "Other"


def summarize_graphs(folder):
    with (folder / "graphs.csv").open() as f:
        bounds = [(int(a), int(b)) for a, b in csv.reader(f)]
    require(len(bounds) == 40 and bounds[0][0] == 0, "Expected 40 graph launches")
    require(all(a < b < c for (a, b), (c, _) in zip(bounds, bounds[1:])), "Overlapping graphs")
    events = defaultdict(Counter)
    kernels = folder / "kernels.csv.gz"
    counts = Counter()
    for a, b in bounds:
        events[a]["graph"] += 1
        events[b]["graph"] -= 1
    with gzip.open(kernels, "rt") as f:
        for a, b, name in csv.reader(f):
            counts[name] += 1
            category = family(name)
            if category:
                events[int(a)][category] += 1
                events[int(b)][category] -= 1
    linear = counts["device_kernel"] + counts["scaled_mm_kernel"]
    require(linear == 71 * len(bounds), ("FP8 projections", linear))
    for name, per_step in (("Marlin", 80), ("kernel_kernel", 10),
                           ("SparsePagedAttentionKernel", 10), ("qsa_tail_and_pages", 10)):
        require(counts[name] == per_step * len(bounds), (name, counts[name]))

    # A kernel may run concurrently with other families. Count those spans just once.
    active, alone, busy = Counter(), Counter(), Counter()
    last, spans, labels = 0, [], []
    for t, changes in sorted(events.items()):
        if active["graph"]:
            groups = [g for g, n in active.items() if n and g != "graph"]
            label = groups[0] if len(groups) == 1 else "Concurrent" if groups else "Gap"
            for g in groups:
                busy[g] += t - last
            alone[label] += t - last
        else:
            label = None
        if t > last and (not labels or label != labels[-1]):
            spans.append(last)
            labels.append(label)
        active.update(changes)
        last = t
    spans.append(last)
    require(not any(active.values()) and sum(alone.values()) == sum(b - a for a, b in bounds), "Graph time")
    io = summarize(kernels)
    scale = len(bounds) * 1e6
    remainder = alone["Gap"] / scale - io["uncovered_ms"]
    require(remainder >= -1e-8, "Read time exceeds graph gaps")

    # Device-wide metrics. Retain interior samples only for single-family estimates.
    with gzip.open(folder / "counters.csv.gz", "rt") as f:
        reader = csv.reader(f)
        require(next(reader) == ["ns", *COUNTERS], "Counter schema")
        points = [(int(t), list(map(float, values))) for t, *values in reader]
    require(points[0][0] < 0 and points[-1][0] > last, "Incomplete counter coverage")
    readings = defaultdict(list)
    for (before, _), (t, values), (after, _) in zip(points, points[1:], points[2:]):
        i = bisect_right(spans, t) - 1
        if 0 <= i < len(labels) and labels[i]:
            readings["Graph"].append(values)
            if spans[i] <= before and after <= spans[i + 1]:
                readings[labels[i]].append(values)
    counters = {k: dict(samples=len(rows), **dict(zip(COUNTERS, map(fmean, zip(*rows)), strict=True)))
                for k, rows in readings.items()}
    return dict(graph_ms=sum(alone.values()) / scale,
                active_ms={k: n / scale for k, n in busy.items()},
                exclusive_ms={k: n / scale for k, n in alone.items() if k != "Gap"},
                remaining_ms=remainder, counters=counters, **io)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory for the compact graph records")
    parser.add_argument("--sqlite", type=Path, help="Extract records from a new Nsight Systems export")
    args = parser.parse_args()
    if args.sqlite:
        args.folder.mkdir()
        extract(args.sqlite, args.folder)
    print(json.dumps(summarize_graphs(args.folder), indent=2, sort_keys=True, allow_nan=False))
