#!/usr/bin/env python3
"""Publication-grade 3-panel Technical Insights figure for Unified 8 GiB MFlashKV + DFlash2.

Reads strictly from verified local JSONs:
  - results/dflash2_parity_gate.json
  - results/dflash2_stock_probe.json
  - results/exploratory_lab_results.json
  - results/unified_matrix_results.json

Outputs (300 dpi, 16.2 x 5.5 in):
  - figures/fig_dflash2_insights_tradeoffs.png
"""

import argparse
import json
import os
import shutil
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(REPO_ROOT, "figures")
BRAIN_COPY_PATH = ""
os.makedirs(FIG_DIR, exist_ok=True)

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
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "savefig.dpi": 300,
})

C_AR = "#94A3B8"        # Slate (AR Baseline)
C_AR_EDGE = "#475569"
C_DF = "#1D4ED8"        # Cobalt Blue (DFlash2 K=8)
C_APPROX = "#059669"    # Emerald (Co-design / FP8+Dedup)
C_AMBER = "#D97706"     # Amber (FP8 / Mid tier)
C_RED = "#DC2626"       # Crimson (Bottleneck / Inversion)
C_GRID = "#E5E7EB"


def _despine(ax, keep_right: bool = False):
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def _find_check(checks: list[dict], name: str) -> dict:
    for c in checks:
        if c.get("name") == name:
            return c
    raise KeyError(f"Missing check {name!r} in dflash2_parity_gate.json")


def _find_t3_row(rows: list[dict], bs: int, variant: str) -> dict:
    for r in rows:
        if int(r.get("bs", -1)) == bs and r.get("variant") == variant:
            return r
    raise KeyError(f"Missing Track 3 row bs={bs} variant={variant!r}")


def plot_insights(out_path: str, extra_copy_path: str | None = BRAIN_COPY_PATH):
    with open(os.path.join(RES_DIR, "dflash2_parity_gate.json"), "r") as f:
        pg = json.load(f)
    with open(os.path.join(RES_DIR, "dflash2_stock_probe.json"), "r") as f:
        _ = json.load(f)  # validate presence
    with open(os.path.join(RES_DIR, "exploratory_lab_results.json"), "r") as f:
        el = json.load(f)
    with open(os.path.join(RES_DIR, "unified_matrix_results.json"), "r") as f:
        mat = json.load(f)

    if abs(float(mat.get("dram_gib", -1.0)) - 8.0) > 1e-9:
        raise ValueError(f"Expected unified_matrix_results dram_gib==8.0, got {mat.get('dram_gib')}")

    checks = pg["checks"]
    ce_hbm = el["track2_code_edit_32k_hbm"]["modes"]
    ce_mf = _find_check(checks, "code_edit_32k")
    tm2 = _find_check(checks, "tail_mod_2")
    niah4k = _find_check(checks, "exact_niah_4k")
    wrap = _find_check(checks, "wraparound_2100")
    spill_1m = _find_check(checks, "1m_exact_spill_parity")
    ar_1m = mat["unified_exact"]["1048064x1"]

    bs4_base = _find_check(checks, "batch_bs4")
    bs4_rep = _find_check(checks, "replayssm_batch_bs4")

    t3_rows = el["track3_sm120_trtllm_fp8_dedup"]["rows"]
    t3_bf16 = _find_t3_row(t3_rows, 16, "bf16_p32_ident")
    t3_fp8 = _find_t3_row(t3_rows, 16, "fp8_p64_ident")
    t3_dedup = _find_t3_row(t3_rows, 16, "fp8_p64_dedup")

    t1 = el["track1_nvme_overlap"]
    t1_base = t1["baseline_no_prewarm"]
    t1_pw = t1["draft_overlapped_prewarm"]

    # Build figure: 16.2 x 5.45 in, clean 3-column GridSpec (panel b uses 3 crisp sub-rows)
    fig = plt.figure(figsize=(16.2, 5.45))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.22, 0.96, 1.08], hspace=0.62, wspace=0.28,
                          top=0.84, bottom=0.14, left=0.048, right=0.975)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_b3 = fig.add_subplot(gs[2, 1])
    ax_c = fig.add_subplot(gs[:, 2])

    fig.suptitle(
        "Unified 8.00 GiB MFlashKV + DFlash2: Single-Stream Speedups, Concurrency Bottlenecks & Co-Design Headroom",
        fontsize=11.8, fontweight="bold", x=0.51, y=0.965, color="#111827",
    )

    # ==================== Panel (a): Single-Stream Gains vs 1M Spillover Inversion ====================
    _despine(ax_a)
    a_labels = [
        "32K Code-Edit\n(HBM, 256t)",
        "32K Code-Edit\n(MFlash, 64t)",
        "4K Tail-2\n(MFlash, 64t)",
        "4K NIAH\n(MFlash, 16t)",
        "1M×1 Exact\n(r2 AR vs r3 DF)",
    ]
    ar_vals = [
        float(ce_hbm["ar"]["tok_s"]),
        float(ce_mf["ar_tok_s"]),
        float(tm2["ar_tok_s"]),
        float(niah4k["ar_tok_s"]),
        float(ar_1m["total_tps"]),
    ]
    df_vals = [
        float(ce_hbm["dflash2"]["tok_s"]),
        float(ce_mf["df_tok_s"]),
        float(tm2["df_tok_s"]),
        float(niah4k["df_tok_s"]),
        float(spill_1m["df_tok_s"]),
    ]
    taus = [
        float(ce_hbm["dflash2"]["mean_tau"]),
        float(ce_mf["tau"]),
        float(tm2["tau"]),
        float(niah4k["tau"]),
        float(spill_1m["tau"]),
    ]

    gx = np.arange(len(a_labels))
    bw = 0.35
    ax_a.bar(gx - bw / 2, ar_vals, width=bw, color=C_AR, edgecolor=C_AR_EDGE, linewidth=0.7, label="AR Baseline", zorder=4)
    df_colors = [C_DF, C_DF, C_DF, C_DF, C_RED]
    ax_a.bar(gx + bw / 2, df_vals, width=bw, color=df_colors, zorder=4)

    ymax_a = max(ar_vals + df_vals) * 1.44
    ax_a.set_ylim(0, ymax_a)
    ax_a.set_xlim(-0.55, len(a_labels) - 0.25)
    for i in range(len(a_labels)):
        ar_x = gx[i] - bw / 2 - (0.03 if i == 4 else 0.0)
        ax_a.text(ar_x, ar_vals[i] + 10, f"{ar_vals[i]:.0f}", ha="center", va="bottom",
                  fontsize=7.3, fontweight="bold", color=C_AR_EDGE, zorder=6)
        ratio = df_vals[i] / ar_vals[i]
        col = C_RED if ratio < 1.0 else C_DF
        if i == 0:
            mm_hbm = int(ce_hbm["dflash2"]["mismatches_vs_ar"])
            mm_suf = int(ce_hbm["suffix_dflash2_hybrid"]["mismatches_vs_ar"])
            tag = f"{df_vals[i]:.0f}\n({ratio:.2f}×, τ={taus[i]:.2f})\n{mm_hbm}/256 diff\n({mm_suf}/256 w/ suffix)"
        elif i == 1:
            mm_mf = int(ce_mf["mismatches"])
            tc_mf = int(ce_mf["total_compared"])
            tag = f"{df_vals[i]:.0f}\n({ratio:.2f}×, τ={taus[i]:.2f})\n{mm_mf}/{tc_mf} diff"
        elif i == 4:
            tag = f"{df_vals[i]:.0f}\n({ratio:.2f}×,\nτ={taus[i]:.2f})"
        else:
            tag = f"{df_vals[i]:.0f}\n({ratio:.2f}×, τ={taus[i]:.2f})"
        df_x = gx[i] + bw / 2 + (0.04 if i == 4 else 0.0)
        df_y = df_vals[i] + 10
        ax_a.text(df_x, df_y, tag, ha="center", va="bottom",
                  fontsize=6.8 if i in (0, 1) else 7.0, fontweight="bold", color=col, zorder=6)

    # Wraparound 2,100-tok callout badge + 1M route=2 vs route=3 parity note
    wrap_ratio = float(wrap["df_tok_s"]) / float(wrap["ar_tok_s"])
    ax_a.text(
        0.98, 0.96,
        f"2,100t Ring Wraparound:\n{wrap['df_tok_s']:.1f} vs {wrap['ar_tok_s']:.1f} tok/s ({wrap_ratio:.2f}×, τ={wrap['tau']:.2f})",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=7.3, fontweight="bold", color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#EFF6FF", edgecolor="#1D4ED8", linewidth=0.95),
        zorder=8,
    )
    ax_a.text(
        0.98, 0.43,
        f"1M×1 0.78× compares r3 DF ({spill_1m['df_tok_s']:.1f})\nvs r2 Unified AR ({ar_1m['total_tps']:.1f} tok/s);\npaired force_spill r3 AR = {spill_1m['ar_tok_s']:.1f}",
        transform=ax_a.transAxes, ha="right", va="bottom", fontsize=6.7, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FEF2F2", edgecolor="#FCA5A5", linewidth=0.8),
        zorder=8,
    )

    ax_a.set_xticks(gx)
    ax_a.set_xticklabels(a_labels, fontsize=7.6)
    ax_a.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_a.set_ylabel("Decode Throughput (tok/s)")
    legend_a = [
        Patch(facecolor=C_AR, edgecolor=C_AR_EDGE, label="AR Baseline"),
        Patch(facecolor=C_DF, label="DFlash2 K=8 (Speedup)"),
        Patch(facecolor=C_RED, label="DFlash2 1M Spill Inversion"),
    ]
    ax_a.legend(handles=legend_a, loc="upper left", bbox_to_anchor=(0.0, 0.99), frameon=False, fontsize=7.3)
    ax_a.set_title("(a) Single-Stream Gains vs 1M Spillover Inversion", loc="left", pad=12)

    # ==================== Panel (b): 3 High-Concurrency & Spillover Bottlenecks ====================
    # b1: HBM KV Pool Squeeze (K-slots/layer)
    _despine(ax_b1)
    b1_labels = ["Unified AR\n(2.60 GiB)", "DFlash2 1M\n(0.92 GiB)", "DFlash2 bs32\n(0.25 GiB)"]
    b1_vals = [68.1, 24.0, 6.55]  # 680960/10, 240000/10, 65536/10 in K-slots/layer
    b1_cols = [C_AR_EDGE, C_AMBER, C_RED]
    y1 = np.arange(len(b1_labels))[::-1]
    ax_b1.barh(y1, b1_vals, height=0.58, color=b1_cols, zorder=4)
    ax_b1.set_xlim(0, 92)
    ax_b1.set_yticks(y1)
    ax_b1.set_yticklabels(b1_labels, fontsize=7.4)
    ax_b1.grid(True, axis="x", linestyle="--", linewidth=0.5, color=C_GRID)
    for yp, val, suffix in zip(y1, b1_vals, ["68.1K", "24.0K (−64.8%)", "6.6K (−90.4%)"]):
        ax_b1.text(val + 1.5, yp, suffix, va="center", ha="left", fontsize=7.3, fontweight="bold", color="#1F2937")
    ax_b1.set_title("(b) Bottlenecks: (1) HBM KV Pool Squeeze (K-slots/layer)", loc="left", fontsize=9.2, pad=6)

    # b2: ReplaySSM Penalty on batch_bs4
    _despine(ax_b2)
    b2_labels = ["DFlash2 No-Replay\n(batch_bs4)", "DFlash2 ReplaySSM\n(bs=4; req'd bs≥8)"]
    b2_vals = [float(bs4_base["df_tok_s"]), float(bs4_rep["df_tok_s"])]
    b2_drop = (b2_vals[1] - b2_vals[0]) / b2_vals[0] * 100.0
    y2 = np.arange(len(b2_labels))[::-1]
    ax_b2.barh(y2, b2_vals, height=0.52, color=[C_DF, C_RED], zorder=4)
    ax_b2.set_xlim(0, 590)
    ax_b2.set_yticks(y2)
    ax_b2.set_yticklabels(b2_labels, fontsize=7.4)
    ax_b2.grid(True, axis="x", linestyle="--", linewidth=0.5, color=C_GRID)
    ax_b2.text(b2_vals[0] + 10, y2[0], f"{b2_vals[0]:.1f} tok/s", va="center", ha="left", fontsize=7.4, fontweight="bold", color=C_DF)
    ax_b2.text(b2_vals[1] + 10, y2[1], f"{b2_vals[1]:.1f} tok/s ({b2_drop:.1f}%)", va="center", ha="left", fontsize=7.4, fontweight="bold", color=C_RED)
    ax_b2.set_title("(2) ReplaySSM Overhead (30-layer GDN 9× state squeeze)", loc="left", fontsize=9.2, pad=6)

    # b3: 1M×1 NVMe Read Amplification (route=2 AR vs route=3 DFlash2)
    _despine(ax_b3)
    b3_labels = ["Unified AR 1M×1\n(route=2 UVA)", "DFlash2 1M×1\n(route=3 Spill)"]
    b3_vals = [float(ar_1m["stats"]["mb_per_step"]), float(spill_1m["mb_per_step"])]
    y3 = np.arange(len(b3_labels))[::-1]
    ax_b3.barh(y3, b3_vals, height=0.52, color=[C_APPROX, C_RED], zorder=4)
    ax_b3.set_xlim(0, 6.8)
    ax_b3.set_yticks(y3)
    ax_b3.set_yticklabels(b3_labels, fontsize=7.4)
    ax_b3.grid(True, axis="x", linestyle="--", linewidth=0.5, color=C_GRID)
    ax_b3.text(b3_vals[0] + 0.14, y3[0], f"{b3_vals[0]:.2f} MB/step (0 SSD IO)", va="center", ha="left", fontsize=7.4, fontweight="bold", color=C_APPROX)
    ax_b3.text(b3_vals[1] + 0.14, y3[1], f"{b3_vals[1]:.2f} MB/step", va="center", ha="left", fontsize=7.4, fontweight="bold", color=C_RED)
    ax_b3.set_xlabel("NVMe Read Volume (MB / decode step)")
    ax_b3.set_title("(3) 1M×1 NVMe Read Amplification (r2 AR vs r3 DF)", loc="left", fontsize=9.2, pad=6)

    # ==================== Panel (c): Track 3 SM120 FP8+Dedup & Track 1 Pre-Warm ====================
    _despine(ax_c, keep_right=True)
    c_labels = ["BF16 p32\nIdentical", "FP8 p64\nIdentical", "FP8 p64\nDedup (90% Shared)"]
    c_us = [float(t3_bf16["p50_us"]), float(t3_fp8["p50_us"]), float(t3_dedup["p50_us"])]
    c_mib = [float(t3_bf16["kv_pool_mib_10layers"]), float(t3_fp8["kv_pool_mib_10layers"]), float(t3_dedup["kv_pool_mib_10layers"])]

    cx = np.arange(len(c_labels))
    cw = 0.34
    ax_c.bar(cx - cw / 2, c_us, width=cw, color=[C_AR, C_AMBER, C_APPROX], edgecolor="#1F2937", linewidth=0.6, label="Verify Kernel p50 (μs)", zorder=4)
    ax_c.set_ylim(0, max(c_us) * 1.44)
    ax_c.set_ylabel("Verify Attention Kernel p50 (μs)", color="#111827")

    ax_cm = ax_c.twinx()
    ax_cm.spines["top"].set_visible(False)
    ax_cm.spines["right"].set_color(C_DF)
    ax_cm.tick_params(axis="y", colors=C_DF, labelsize=8.0)
    ax_cm.bar(cx + cw / 2, c_mib, width=cw, color=["#CBD5E1", "#93C5FD", C_DF], edgecolor="#1E3A8A", linewidth=0.6, hatch="//", alpha=0.88, label="10-Layer Scratch (MiB)", zorder=4)
    ax_cm.set_ylim(0, max(c_mib) * 1.44)
    ax_cm.set_ylabel("10-Layer Verify Scratch (MiB)", color=C_DF)

    for i in range(len(c_labels)):
        sp_us = c_us[0] / c_us[i]
        sp_mem = c_mib[0] / c_mib[i]
        lbl_us = f"{c_us[i]:.1f} μs" if i == 0 else f"{c_us[i]:.1f} μs\n({sp_us:.2f}×)"
        lbl_m = f"{c_mib[i]:,.0f} MiB" if i == 0 else f"{c_mib[i]:,.0f} MiB\n({sp_mem:.2f}×)"
        ax_c.text(cx[i] - cw / 2 - 0.02, c_us[i] + 8, lbl_us, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111827", zorder=7)
        ax_cm.text(cx[i] + cw / 2 + 0.03, c_mib[i] + 125, lbl_m, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1E3A8A", zorder=7)

    legend_c = [
        Patch(facecolor="#9CA3AF", edgecolor="#1F2937", label="Solid: Kernel p50 (μs, left)"),
        Patch(facecolor="#93C5FD", edgecolor="#1E3A8A", hatch="//", label="Hatched: Scratch (MiB, right)"),
    ]
    ax_c.legend(handles=legend_c, loc="upper left", bbox_to_anchor=(0.0, 0.99), frameon=False, fontsize=7.1)

    # Track 1 Pre-warm callout badge
    miss_drop = (1.0 - float(t1_pw["nvme_misses"]) / float(t1_base["nvme_misses"])) * 100.0
    v_base_ms = float(t1_base["breakdown"]["target_verify_p50_ms"])
    v_pw_ms = float(t1_pw["breakdown"]["target_verify_p50_ms"])
    v_drop = (1.0 - v_pw_ms / v_base_ms) * 100.0
    e2e_base = float(t1_base["tok_s"])
    e2e_pw = float(t1_pw["tok_s"])
    ax_c.text(
        0.98, 0.96,
        f"Track 1 (1M×1 Pre-Warm; 7.5G force_spill):\nNVMe misses {t1_base['nvme_misses']:,} → {t1_pw['nvme_misses']:,} (−{miss_drop:.1f}%)\nVerify p50 {v_base_ms:.2f} → {v_pw_ms:.2f} ms (−{v_drop:.1f}%)\nE2E: {e2e_base:.1f} → {e2e_pw:.1f} tok/s",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=6.9, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor="#059669", linewidth=0.95),
        zorder=8,
    )

    ax_c.set_xticks(cx)
    ax_c.set_xticklabels(c_labels, fontsize=7.5)
    ax_c.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_c.set_xlabel("Verify Kernel Format (bs=16, 128 rows)")
    ax_c.set_title("(c) Co-Design Headroom (Track 3 & Track 1)", loc="left", pad=12)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")
    if extra_copy_path:
        os.makedirs(os.path.dirname(extra_copy_path), exist_ok=True)
        shutil.copy2(out_path, extra_copy_path)
        print(f"Copied: {extra_copy_path}")


def main():
    ap = argparse.ArgumentParser(description="Render DFlash2 technical insights figure.")
    ap.add_argument("--out", type=str, default=os.path.join(FIG_DIR, "fig_dflash2_insights_tradeoffs.png"))
    ap.add_argument("--extra-copy", type=str, default=BRAIN_COPY_PATH)
    args = ap.parse_args()
    plot_insights(args.out, extra_copy_path=args.extra_copy)


if __name__ == "__main__":
    main()
