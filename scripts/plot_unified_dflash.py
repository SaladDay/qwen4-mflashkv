#!/usr/bin/env python3
"""Publication-grade 3-panel figure for Unified 8.00 GiB MFlashKV + DFlash2.

Consumes:
  - results/dflash2_frontier_results.json (Exp A, Exp B, Exp C)
  - results/unified_efficiency_results.json (8 GiB AR baselines)
  - results/unified_matrix_results.json (8 GiB AR spillover baselines)
  - results/tp2_5090_pure_hbm.json (2x 5090 TP=2 Pure HBM per-GPU baseline)

Outputs (300 dpi):
  - figures/fig_unified_dflash2_speedup.png
  - (optional copy via --artifact-dir)
"""

import argparse
import json
import os
import shutil
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(REPO_ROOT, "figures")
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
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "savefig.dpi": 300,
})

C_EXACT = "#1D4ED8"       # Cobalt Blue (--exact)
C_EXACT_AR = "#93C5FD"    # Light Cobalt (--exact AR bar)
C_APPROX = "#059669"      # Emerald Green (--approx)
C_APPROX_AR = "#6EE7B7"   # Light Emerald (--approx AR bar)
C_TP2 = "#475569"         # Slate Gray (2x 5090 TP=2 Pure HBM per-GPU)
C_TAU = "#D97706"         # Amber (mean tau secondary axis)
C_OOM = "#DC2626"
C_GRID = "#E5E7EB"
C_LEFT_BG = "#FFFDF7"
C_RIGHT_BG = "#F4F8FF"


def _despine(ax, keep_right: bool = False):
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def _validate_frontier(frontier: dict):
    if abs(float(frontier.get("dram_gib", -1.0)) - 8.0) > 1e-9:
        raise ValueError(f"Expected dram_gib == 8.0, got {frontier.get('dram_gib')}")
    if abs(float(frontier.get("dram_kv_gib", -1.0)) - 7.5) > 1e-9:
        raise ValueError(f"Expected dram_kv_gib == 7.5, got {frontier.get('dram_kv_gib')}")
    if int(frontier.get("ngram_cache_mib", -1)) != 512:
        raise ValueError(f"Expected ngram_cache_mib == 512, got {frontier.get('ngram_cache_mib')}")

    for sec_name in ("exp_a_single_stream", "exp_b_32k_concurrency", "exp_c_42g_spillover"):
        sec = frontier.get(sec_name)
        if not isinstance(sec, dict) or not sec:
            raise ValueError(f"Missing or empty section {sec_name!r} in frontier JSON")
        for prof, cells in sec.items():
            if not isinstance(cells, dict) or not cells:
                raise ValueError(f"Empty profile {prof!r} in {sec_name!r}")
            for ck, rec in cells.items():
                if int(rec.get("timeout_flag", -1)) != 0:
                    raise ValueError(f"{sec_name}/{prof}/{ck}: timeout_flag={rec.get('timeout_flag')}")
                if int(rec.get("ngram_timeout_flag", -1)) != 0:
                    raise ValueError(f"{sec_name}/{prof}/{ck}: ngram_timeout_flag={rec.get('ngram_timeout_flag')}")
                if float(rec.get("tok_s", 0.0)) <= 0.0:
                    raise ValueError(f"{sec_name}/{prof}/{ck}: non-positive tok_s={rec.get('tok_s')}")
                if float(rec.get("mean_tau", 0.0)) < 1.0:
                    raise ValueError(f"{sec_name}/{prof}/{ck}: invalid mean_tau={rec.get('mean_tau')}")


def _ctx_label(seq_len: int) -> str:
    if seq_len >= 1000000:
        return "1M"
    return f"{seq_len // 1024}K"


def _sorted_cells_by_key(cell_dict: dict, sort_field: str) -> list[dict]:
    rows = list(cell_dict.values())
    rows.sort(key=lambda r: int(r[sort_field]))
    return rows


def plot_dflash_frontier(
    frontier_path: str,
    eff_path: str,
    mat_path: str,
    tp2_path: str,
    out_path: str,
    artifact_dir: str | None = None,
):
    with open(frontier_path, "r") as f:
        frontier = json.load(f)
    _validate_frontier(frontier)

    with open(eff_path, "r") as f:
        eff = json.load(f)
    if abs(float(eff.get("dram_gib", -1.0)) - 8.0) > 1e-9:
        raise ValueError(f"eff JSON dram_gib={eff.get('dram_gib')} != 8.0")

    with open(mat_path, "r") as f:
        mat = json.load(f)
    if abs(float(mat.get("dram_gib", -1.0)) - 8.0) > 1e-9:
        raise ValueError(f"mat JSON dram_gib={mat.get('dram_gib')} != 8.0")

    with open(tp2_path, "r") as f:
        tp2 = json.load(f)

    # ---- Extract AR baselines ----
    ar_a_ex = {int(r["seq_len"]): float(r["single_user_tps"]) for r in eff["unified_exact_8g"]["w3_bs1_ctx"] if r.get("status") == "OK"}
    ar_a_ap = {int(r["seq_len"]): float(r["single_user_tps"]) for r in eff["unified_approx_8g"]["w3_bs1_ctx"] if r.get("status") == "OK"}
    ar_b_ex = {int(r["bs"]): float(r["total_tps"]) for r in eff["unified_exact_8g"]["w2_32k_concurrency"] if r.get("status") == "OK"}
    ar_b_ap = {int(r["bs"]): float(r["total_tps"]) for r in eff["unified_approx_8g"]["w2_32k_concurrency"] if r.get("status") == "OK"}

    tp2_a = [(int(r["seq_len"]), float(r["tps_per_gpu"])) for r in tp2["w3_bs1_ctx"] if r.get("status") == "OK"]
    tp2_b = {int(r["bs"]): float(r["tps_per_gpu"]) for r in tp2["w2_32k_concurrency"] if r.get("status") == "OK"}

    mat_ex = {(int(r["seq_len"]), int(r["bs"])): float(r["total_tps"]) for r in mat["unified_exact"].values() if r.get("status") == "OK"}
    mat_ap = {(int(r["seq_len"]), int(r["bs"])): float(r["total_tps"]) for r in mat["unified_approx"].values() if r.get("status") == "OK"}

    # ---- Extract Frontier DFlash2 runs ----
    df_a_ex = _sorted_cells_by_key(frontier["exp_a_single_stream"]["exact"], "seq_len")
    df_a_ap = _sorted_cells_by_key(frontier["exp_a_single_stream"]["approx-fp8"], "seq_len")
    df_b_ex = _sorted_cells_by_key(frontier["exp_b_32k_concurrency"]["exact"], "bs")
    df_b_ap = _sorted_cells_by_key(frontier["exp_b_32k_concurrency"]["approx-fp8"], "bs")
    df_c_ex = frontier["exp_c_42g_spillover"]["exact"]
    df_c_ap = frontier["exp_c_42g_spillover"]["approx-fp8"]

    # ---- Figure Layout (1x3 panels) ----
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(16.2, 5.45))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.048, right=0.980, wspace=0.28)

    handles = [
        Line2D([0], [0], color=C_EXACT, marker="D", markersize=4.8, linewidth=2.4, label="1× 5090 8 GiB --exact + DFlash2 (K=8)"),
        Line2D([0], [0], color=C_APPROX, marker="^", markersize=5.2, linewidth=2.4, label="1× 5090 8 GiB --approx + DFlash2 (K=8)"),
        Line2D([0], [0], color=C_EXACT, linestyle="--", marker="o", markersize=3.8, linewidth=1.6, alpha=0.85, label="1× 5090 8 GiB --exact AR"),
        Line2D([0], [0], color=C_APPROX, linestyle="--", marker="o", markersize=3.8, linewidth=1.6, alpha=0.85, label="1× 5090 8 GiB --approx AR"),
        Line2D([0], [0], color=C_TP2, linestyle=":", marker="s", markersize=4.0, linewidth=1.8, label="2× 5090 TP=2 Pure HBM AR (Per-GPU)"),
        Line2D([0], [0], color=C_TAU, linestyle="-.", marker="*", markersize=6.2, linewidth=1.5, label="Mean Accepted Tokens τ (Panel a right axis)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.985),
        ncol=3, frameon=False, fontsize=8.4, handlelength=2.2, columnspacing=1.4,
    )

    # ==================== Panel (a): bs=1 16K..1M + tau ====================
    _despine(ax_a, keep_right=True)
    cutoff_k = 248320.0 / 1024.0
    xa_ex = [r["seq_len"] / 1024.0 for r in df_a_ex]
    ya_ex = [float(r["tok_s"]) for r in df_a_ex]
    tau_ex = [float(r["mean_tau"]) for r in df_a_ex]

    xa_ap = [r["seq_len"] / 1024.0 for r in df_a_ap]
    ya_ap = [float(r["tok_s"]) for r in df_a_ap]
    tau_ap = [float(r["mean_tau"]) for r in df_a_ap]

    xa_ar = sorted(ar_a_ex.keys())
    ya_ar_ex = [ar_a_ex[s] for s in xa_ar]
    ya_ar_ap = [ar_a_ap[s] for s in xa_ar]
    xa_ar_k = [s / 1024.0 for s in xa_ar]

    all_ya = ya_ex + ya_ap + ya_ar_ex + ya_ar_ap + [y for _, y in tp2_a]
    ylim_a = (0, float(np.ceil(max(all_ya) / 50.0) * 50.0) + 60.0)
    ax_a.set_xlim(0, 1100)
    ax_a.set_ylim(*ylim_a)
    ax_a.axvspan(0, cutoff_k, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_a.axvspan(cutoff_k, 1100, color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_a.axvline(cutoff_k, color=C_OOM, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)

    ax_a.plot(xa_ar_k, ya_ar_ex, color=C_EXACT, linestyle="--", marker="o", markersize=3.5, linewidth=1.5, alpha=0.75, zorder=3)
    ax_a.plot(xa_ar_k, ya_ar_ap, color=C_APPROX, linestyle="--", marker="o", markersize=3.5, linewidth=1.5, alpha=0.75, zorder=3)
    ax_a.plot([s / 1024.0 for s, _ in tp2_a], [y for _, y in tp2_a], color=C_TP2, linestyle=":", marker="s", markersize=3.8, linewidth=1.7, zorder=3)
    ax_a.plot(xa_ex, ya_ex, color=C_EXACT, marker="D", markersize=4.6, linewidth=2.4, zorder=6)
    ax_a.plot(xa_ap, ya_ap, color=C_APPROX, marker="^", markersize=5.0, linewidth=2.4, zorder=7)

    # Secondary axis for mean tau
    ax_tau = ax_a.twinx()
    ax_tau.spines["top"].set_visible(False)
    ax_tau.spines["right"].set_color(C_TAU)
    ax_tau.tick_params(axis="y", colors=C_TAU, labelsize=8.0)
    ax_tau.set_ylim(0, max(8.0, float(np.ceil(max(tau_ex + tau_ap) + 2.5))))
    ax_tau.plot(xa_ex, tau_ex, color=C_TAU, linestyle="-.", marker="*", markersize=5.8, linewidth=1.4, alpha=0.9, zorder=4)
    ax_tau.set_ylabel("Mean Accepted Tokens τ", fontsize=8.8, color=C_TAU)

    # Endpoint labels at 1M
    ax_a.text(xa_ap[-1] - 12, ya_ap[-1] + ylim_a[1] * 0.035,
              f"{ya_ap[-1]:.1f} tok/s (τ={tau_ap[-1]:.2f})",
              fontsize=7.5, fontweight="bold", color=C_APPROX, ha="right", va="bottom", zorder=8)
    ax_a.text(xa_ex[-1] - 12, ya_ex[-1] - ylim_a[1] * 0.04,
              f"{ya_ex[-1]:.1f} tok/s (--exact)",
              fontsize=7.5, fontweight="bold", color=C_EXACT, ha="right", va="top", zorder=8)
    ax_a.text(xa_ar_k[-1] - 12, ya_ar_ex[-1] - ylim_a[1] * 0.035,
              f"{ya_ar_ex[-1]:.1f} (AR)",
              fontsize=7.2, color=C_EXACT, ha="right", va="top", zorder=8)

    ax_a.set_xticks([16, 242.5, 512, 768, 1024])
    ax_a.set_xticklabels(["16K", "242.5K", "512K", "768K", "1M"])
    ax_a.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_a.set_xlabel("Context Length (bs = 1)")
    ax_a.set_ylabel("Decode Throughput (tok/s / GPU)")
    ax_a.set_title("(a) Single-Stream 16K → 1M + τ", loc="left", pad=12)

    # ==================== Panel (b): 32K Concurrency Sweep ====================
    _despine(ax_b)
    xb_ex = [int(r["bs"]) for r in df_b_ex]
    yb_ex = [float(r["tok_s"]) for r in df_b_ex]
    xb_ap = [int(r["bs"]) for r in df_b_ap]
    yb_ap = [float(r["tok_s"]) for r in df_b_ap]

    xb_common = sorted(set(xb_ex) | set(xb_ap))
    yb_ar_ex = [ar_b_ex[b] for b in xb_common if b in ar_b_ex]
    xb_ar_ex = [b for b in xb_common if b in ar_b_ex]
    yb_ar_ap = [ar_b_ap[b] for b in xb_common if b in ar_b_ap]
    xb_ar_ap = [b for b in xb_common if b in ar_b_ap]
    xb_tp2 = [b for b in sorted(tp2_b) if b <= max(xb_common)]
    yb_tp2 = [tp2_b[b] for b in xb_tp2]

    all_yb = yb_ex + yb_ap + yb_ar_ex + yb_ar_ap + yb_tp2
    ylim_b = (0, float(np.ceil(max(all_yb) / 400.0) * 400.0) + 350.0)
    ax_b.set_xlim(0, max(xb_common) + 3.0)
    ax_b.set_ylim(*ylim_b)
    ax_b.axvspan(0, 7.57, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_b.axvspan(7.57, max(xb_common) + 3.0, color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_b.axvline(7.57, color=C_OOM, linestyle="--", linewidth=1.2, alpha=0.8, zorder=2)

    ax_b.plot(xb_ar_ex, yb_ar_ex, color=C_EXACT, linestyle="--", marker="o", markersize=3.5, linewidth=1.5, alpha=0.75, zorder=3)
    ax_b.plot(xb_ar_ap, yb_ar_ap, color=C_APPROX, linestyle="--", marker="o", markersize=3.5, linewidth=1.5, alpha=0.75, zorder=3)
    ax_b.plot(xb_tp2, yb_tp2, color=C_TP2, linestyle=":", marker="s", markersize=3.8, linewidth=1.7, zorder=3)
    ax_b.plot(xb_ex, yb_ex, color=C_EXACT, marker="D", markersize=4.6, linewidth=2.4, zorder=6)
    ax_b.plot(xb_ap, yb_ap, color=C_APPROX, marker="^", markersize=5.0, linewidth=2.4, zorder=7)

    peak_b_ap = max(df_b_ap, key=lambda r: float(r["tok_s"]))
    peak_b_ex = max(df_b_ex, key=lambda r: float(r["tok_s"]))
    ax_b.annotate(
        f"--approx {int(round(float(peak_b_ap['tok_s']))):,} (bs={peak_b_ap['bs']})",
        xy=(peak_b_ap["bs"], float(peak_b_ap["tok_s"])),
        xytext=(max(6, peak_b_ap["bs"] - 4), float(peak_b_ap["tok_s"]) + ylim_b[1] * 0.08),
        fontsize=7.5, fontweight="bold", color=C_APPROX, ha="right", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_APPROX, lw=0.9), zorder=8,
    )
    ax_b.annotate(
        f"--exact {int(round(float(peak_b_ex['tok_s']))):,} (bs={peak_b_ex['bs']})",
        xy=(peak_b_ex["bs"], float(peak_b_ex["tok_s"])),
        xytext=(max(6, peak_b_ex["bs"] - 6), float(peak_b_ex["tok_s"]) - ylim_b[1] * 0.10),
        fontsize=7.5, fontweight="bold", color=C_EXACT, ha="right", va="top",
        arrowprops=dict(arrowstyle="->", color=C_EXACT, lw=0.9), zorder=8,
    )

    ax_b.set_xticks(xb_common)
    ax_b.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_b.set_xlabel("Concurrent Requests (32K Context)")
    ax_b.set_ylabel("Total Decode Throughput (tok/s / GPU)")
    ax_b.set_title("(b) 32K Concurrency Scaling (bs = 1..32)", loc="left", pad=12)

    # ==================== Panel (c): 42.9 GB NVMe Spillover ====================
    _despine(ax_c)
    c_keys = ["131072x16", "131072x32", "524288x8", "1048064x4"]
    c_labels = ["128K×16\n(21.5 GB)", "128K×32\n(42.9 GB)", "512K×8\n(42.9 GB)", "1M×4\n(42.9 GB)"]

    v_ar_ex, v_df_ex, v_ar_ap, v_df_ap = [], [], [], []
    for ck in c_keys:
        c_str, b_str = ck.split("x")
        c_i, b_i = int(c_str), int(b_str)
        if (c_i, b_i) not in mat_ex or (c_i, b_i) not in mat_ap:
            raise ValueError(f"Missing AR spillover cell {(c_i, b_i)} in matrix JSON")
        if ck not in df_c_ex or ck not in df_c_ap:
            raise ValueError(f"Missing DFlash2 spillover cell {ck} in frontier JSON")
        v_ar_ex.append(mat_ex[(c_i, b_i)])
        v_df_ex.append(float(df_c_ex[ck]["tok_s"]))
        v_ar_ap.append(mat_ap[(c_i, b_i)])
        v_df_ap.append(float(df_c_ap[ck]["tok_s"]))

    gx = np.arange(len(c_keys))
    bw = 0.19
    ax_c.bar(gx - 1.5 * bw, v_ar_ex, width=bw, color=C_EXACT_AR, edgecolor=C_EXACT, linewidth=0.7, label="--exact AR", zorder=4)
    ax_c.bar(gx - 0.5 * bw, v_df_ex, width=bw, color=C_EXACT, label="--exact + DFlash2", zorder=4)
    ax_c.bar(gx + 0.5 * bw, v_ar_ap, width=bw, color=C_APPROX_AR, edgecolor=C_APPROX, linewidth=0.7, label="--approx AR", zorder=4)
    ax_c.bar(gx + 1.5 * bw, v_df_ap, width=bw, color=C_APPROX, label="--approx + DFlash2", zorder=4)

    ymax_c = max(v_ar_ex + v_df_ex + v_ar_ap + v_df_ap)
    ax_c.set_ylim(0, ymax_c * 1.24)
    for idx_k in range(len(c_keys)):
        vals = [
            (gx[idx_k] - 1.5 * bw, v_ar_ex[idx_k], "#1E40AF"),
            (gx[idx_k] - 0.5 * bw, v_df_ex[idx_k], C_EXACT),
            (gx[idx_k] + 0.5 * bw, v_ar_ap[idx_k], "#047857"),
            (gx[idx_k] + 1.5 * bw, v_df_ap[idx_k], C_APPROX),
        ]
        for bx_pos, bv, bcol in vals:
            ax_c.text(bx_pos, bv + ymax_c * 0.018, f"{int(round(bv))}", ha="center", va="bottom",
                      fontsize=6.8, fontweight="bold", color=bcol, zorder=6)

    ax_c.set_xticks(gx)
    ax_c.set_xticklabels(c_labels, fontsize=8.0)
    ax_c.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_c.set_ylabel("Total Decode Throughput (tok/s)")
    ax_c.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E5E7EB", fontsize=7.4, ncol=2)
    ax_c.set_title("(c) NVMe Spillover: --exact vs --approx", loc="left", pad=12)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.20, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")
    if artifact_dir:
        os.makedirs(artifact_dir, exist_ok=True)
        dst = os.path.join(artifact_dir, os.path.basename(out_path))
        shutil.copy2(out_path, dst)
        print(f"Copied to artifact dir: {dst}")


def main():
    ap = argparse.ArgumentParser(description="Plot Unified 8.00 GiB MFlashKV + DFlash2 frontier results.")
    ap.add_argument("--frontier-json", type=str, default=os.path.join(RES_DIR, "dflash2_frontier_results.json"))
    ap.add_argument("--eff-json", type=str, default=os.path.join(RES_DIR, "unified_efficiency_results.json"))
    ap.add_argument("--mat-json", type=str, default=os.path.join(RES_DIR, "unified_matrix_results.json"))
    ap.add_argument("--tp2-json", type=str, default=os.path.join(RES_DIR, "tp2_5090_pure_hbm.json"))
    ap.add_argument("--out", type=str, default=os.path.join(FIG_DIR, "fig_unified_dflash2_speedup.png"))
    ap.add_argument("--artifact-dir", type=str, default="")
    args = ap.parse_args()

    plot_dflash_frontier(
        args.frontier_json,
        args.eff_json,
        args.mat_json,
        args.tp2_json,
        args.out,
        artifact_dir=args.artifact_dir,
    )


if __name__ == "__main__":
    main()
