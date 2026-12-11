#!/usr/bin/env python3
"""Render v1->v10 ablation & official MiniMax MFlashKV cuda-local microbenchmark comparison."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXACT_JSON = os.path.join(REPO_ROOT, "results", "exact_lossless_results.json")
FULLCARD_JSON = os.path.join(REPO_ROOT, "results", "fullcard_1m_sglang.json")
TP2_JSON = os.path.join(REPO_ROOT, "results", "tp2_5090_pure_hbm.json")
OFFICIAL_JSON = os.path.join(REPO_ROOT, "results", "official_local_cmp.json")

OUT_FIG_REPO = os.path.join(REPO_ROOT, "figures", "fig_exact_io_official_cmp.png")
os.makedirs(os.path.dirname(OUT_FIG_REPO), exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#1F2937",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#111827",
    "xtick.color": "#374151",
    "ytick.color": "#374151",
    "text.color": "#111827",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "savefig.dpi": 300,
})

C_TP2 = "#92400E"
C_OURS = "#1D4ED8"
C_T3 = "#0284C7"
C_NVME = "#0F766E"
C_EXACT = "#64748B"
C_AMBER = "#D97706"
C_GRID = "#E5E7EB"


def find_row(rows, bs):
    for r in rows:
        if r.get("bs") == bs and r.get("status", "OK") == "OK":
            return r
    raise KeyError(f"Missing bs={bs}")


def find_scatter(rows, n, numa, variant):
    for r in rows:
        if r["n"] == n and r["numa"] == numa and r["variant"] == variant:
            return r
    raise KeyError((n, numa, variant))


def find_nvme(rows, name):
    for r in rows:
        if r["name"] == name:
            return r
    raise KeyError(name)


def despine(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)


def main():
    with open(EXACT_JSON) as f:
        exact = json.load(f)
    with open(FULLCARD_JSON) as f:
        fullcard = json.load(f)
    with open(TP2_JSON) as f:
        tp2 = json.load(f)
    with open(OFFICIAL_JSON) as f:
        official = json.load(f)

    # --- Panel (a): 32K x 32 progression ---
    v1_32 = find_row(fullcard["offload_m3_v2_exact"]["w2_32k_concurrency"], 32)["total_tps"]
    v9_v0_32 = exact["ab_io_v9_v0"][0]["total_tps"]  # max_gap=0 (first row)
    v8_v0_32 = find_row(exact["suite3_32k_exact_v0"], 32)["total_tps"]
    v10_v0_32 = exact["suite3_32k_exact_v0_bs32"]["total_tps"]

    v9_v4_32 = exact["ab_io_v9_v4"][0]["total_tps"]  # max_gap=0 (first row)
    v8_v4_32 = find_row(exact["suite3_32k_exact_v4"], 32)["total_tps"]
    v10_v4_32 = exact["suite3_32k_exact_v4_bs32"]["total_tps"]

    v8_16g_32 = find_row(exact["suite3_32k_exact_v16"], 32)["total_tps"]
    v8_8g_32 = find_row(exact["suite3_32k_exact_v8"], 32)["total_tps"]
    tp2_32 = find_row(tp2["w2_32k_concurrency"], 32)["tps_per_gpu"]

    a_items = [
        ("v1 Unbiased (m=3, δ=0)", v1_32, C_EXACT),
        ("v9 Pure-NVMe (0 GiB, gap=0)", v9_v0_32, "#2DD4BF"),
        ("v8 Pure-NVMe (0 GiB)", v8_v0_32, "#0D9488"),
        ("v10 Pure-NVMe (0 GiB, Contig LBA)", v10_v0_32, C_NVME),
        ("v9 3-Tier (4 GiB, 4-bit CLOCK)", v9_v4_32, "#7DD3FC"),
        ("v8 3-Tier (4 GiB, 2-bit CLOCK)", v8_v4_32, "#38BDF8"),
        ("v10 3-Tier (4 GiB, Unified)", v10_v4_32, C_T3),
        ("Direct-UVA Mode 5 (16 GiB DRAM)", v8_16g_32, "#2563EB"),
        ("Direct-UVA Mode 5 (8 GiB DRAM)", v8_8g_32, C_OURS),
    ]

    # --- Panel (b): Official vs Direct-UVA Scatter (N=4096, NUMA=0) ---
    sc = official["scatter_host_to_hbm"]
    b_items = [
        ("Official 1-CTA TMA (5× Fused)", find_scatter(sc, 4096, 0, "minimax_tma_1cta_5x")["bw_gbs"], C_EXACT),
        ("Official 1-CTA TMA (3× Fused)", find_scatter(sc, 4096, 0, "minimax_tma_1cta_3x")["bw_gbs"], "#94A3B8"),
        ("Official 1-CTA TMA (1×)", find_scatter(sc, 4096, 0, "minimax_tma_1cta_1x")["bw_gbs"], "#475569"),
        ("Multi-CTA TMA (256T)", find_scatter(sc, 4096, 0, "multi_cta_tma_256")["bw_gbs"], C_T3),
        ("Ours Direct-UVA (uint4×4)", find_scatter(sc, 4096, 0, "ours_uint4_direct_256")["bw_gbs"], C_OURS),
    ]

    # --- Panel (c): Intel D5-P5530 NVMe Coalescing & Deferred Flush ---
    nv = official["nvme_io"]
    c_items = [
        ("Write: 1-Thread 4K FUA", find_nvme(nv, "write_1thr_4K_fua")["bw_MBs"], "#EA580C"),
        ("Write: 8-Ring 4K FUA", find_nvme(nv, "write_8ring_4K_fua")["bw_MBs"], "#F59E0B"),
        ("Write: Deferred 512K Batch", find_nvme(nv, "write_1thr_512K_nofua")["bw_MBs"], C_AMBER),
        ("Read: 1-Ring 4K", find_nvme(nv, "read_1ring_4K")["bw_MBs"], "#94A3B8"),
        ("Read: 8-Ring 16K (Coalesced)", find_nvme(nv, "read_8ring_16K")["bw_MBs"], C_T3),
        ("Read: 8-Ring 64K (Coalesced)", find_nvme(nv, "read_8ring_64K")["bw_MBs"], C_NVME),
    ]

    fig = plt.figure(figsize=(13.6, 6.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.12, 1.0], height_ratios=[0.95, 1.05],
                  left=0.20, right=0.97, top=0.86, bottom=0.10, wspace=0.56, hspace=0.46)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # Plot (a)
    ax_a.set_facecolor("#F9FAFB")
    y_a = list(range(len(a_items)))
    vals_a = [x[1] for x in a_items]
    cols_a = [x[2] for x in a_items]
    labs_a = [x[0] for x in a_items]
    bars_a = ax_a.barh(y_a, vals_a, height=0.62, color=cols_a, edgecolor="#1F2937", linewidth=0.6, zorder=3)
    ax_a.axvline(tp2_32, color=C_TP2, linestyle="--", linewidth=1.8, zorder=4)
    ax_a.text(tp2_32 - 35, 2.2, f"2× 5090 TP=2\n({tp2_32:,.1f} tok/s/GPU)",
              color=C_TP2, fontsize=8.2, fontweight="bold", ha="right", va="center", zorder=5,
              bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor=C_TP2, alpha=0.95, lw=0.8))
    for rect, v in zip(bars_a, vals_a):
        ax_a.text(v + 28, rect.get_y() + rect.get_height() / 2, f"{v:,.1f}",
                  va="center", ha="left", fontsize=8.3, fontweight="bold", color="#111827")
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(labs_a)
    ax_a.set_xlim(0, 2240)
    ax_a.set_xlabel("32K×32 Decode Throughput (tok/s, Bit-Exact --exact FP8)")
    ax_a.set_title("(a) Engine Co-Design Ablation (v1 → v10 & Direct-UVA)", pad=10)
    ax_a.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    despine(ax_a)

    # Plot (b)
    ax_b.set_facecolor("#F4F8FF")
    y_b = list(range(len(b_items)))
    vals_b = [x[1] for x in b_items]
    cols_b = [x[2] for x in b_items]
    labs_b = [x[0] for x in b_items]
    bars_b = ax_b.barh(y_b, vals_b, height=0.58, color=cols_b, edgecolor="#1F2937", linewidth=0.6, zorder=3)
    for rect, v in zip(bars_b, vals_b):
        extra = " (7.2× vs 5×)" if v > 50.52 else ""
        ax_b.text(v + 1.1, rect.get_y() + rect.get_height() / 2, f"{v:.1f} GB/s{extra}",
                  va="center", ha="left", fontsize=8.1, fontweight="bold", color="#111827")
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labs_b)
    ax_b.set_xlim(0, 74)
    ax_b.set_xlabel("Host → HBM 4 KiB Scatter Bandwidth (GB/s)")
    ax_b.set_title("(b) Official MiniMax 1-CTA TMA vs Multi-CTA / Direct-UVA (N=4096)", pad=8)
    ax_b.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    despine(ax_b)

    # Plot (c)
    ax_c.set_facecolor("#FFFDF7")
    y_c = list(range(len(c_items)))
    vals_c = [x[1] for x in c_items]
    cols_c = [x[2] for x in c_items]
    labs_c = [x[0] for x in c_items]
    bars_c = ax_c.barh(y_c, vals_c, height=0.58, color=cols_c, edgecolor="#1F2937", linewidth=0.6, zorder=3)
    ax_c.axhline(2.5, color="#9CA3AF", linestyle=":", linewidth=1.1, zorder=2)
    for rect, v in zip(bars_c, vals_c):
        extra = ""
        if abs(v - vals_c[2]) < 1.0:
            extra = " (7.02× FUA)"
        elif abs(v - vals_c[5]) < 1.0:
            extra = " (2.13× 4K)"
        ax_c.text(v + 70, rect.get_y() + rect.get_height() / 2, f"{v:,.0f} MB/s{extra}",
                  va="center", ha="left", fontsize=8.1, fontweight="bold", color="#111827")
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels(labs_c)
    ax_c.set_xlim(0, 5350)
    ax_c.set_xlabel("Intel D5-P5530 NVMe Throughput (MB/s, io_uring SQPOLL)")
    ax_c.set_title("(c) NVMe Read Span Coalescing & Deferred Flush Microbenchmark", pad=8)
    ax_c.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.7, zorder=0)
    despine(ax_c)

    fig.suptitle(
        "Empirical Root-Cause Analysis (1× RTX 5090 + Intel D5-P5530): Co-Design Ablation & Official MFlashKV Microbenchmarks",
        fontsize=12.0, fontweight="bold", x=0.52, y=0.955, color="#111827",
    )

    fig.savefig(OUT_FIG_REPO, dpi=300)
    print(f"Saved: {OUT_FIG_REPO}")


if __name__ == "__main__":
    main()
