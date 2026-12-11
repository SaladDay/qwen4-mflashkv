import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXACT_JSON = os.path.join(REPO_ROOT, "results", "exact_lossless_results.json")
FULLCARD_JSON = os.path.join(REPO_ROOT, "results", "fullcard_1m_sglang.json")
TP2_JSON = os.path.join(REPO_ROOT, "results", "tp2_5090_pure_hbm.json")

OUT_FIG_REPO = os.path.join(REPO_ROOT, "figures", "fig_exact_lossless_engine.png")
os.makedirs(os.path.dirname(OUT_FIG_REPO), exist_ok=True)

with open(EXACT_JSON, "r") as f:
    exact = json.load(f)
with open(FULLCARD_JSON, "r") as f:
    fullcard = json.load(f)
with open(TP2_JSON, "r") as f:
    tp2 = json.load(f)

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
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.7,
    "ytick.labelsize": 8.7,
    "savefig.dpi": 300,
})

C_HBM = "#D97706"       # Amber (1x 5090 Pure HBM)
C_TP2 = "#92400E"       # Deep Amber/Brown dashed (2x 5090 TP=2 Per-GPU)
C_OURS = "#1D4ED8"      # Cobalt Blue (Direct-UVA 8-24 GiB NUMA-0 DRAM)
C_T3 = "#0284C7"        # Sky Blue (Exclusive 3-Tier 4 GiB DRAM + NVMe)
C_NVME = "#0F766E"      # Deep Teal (Pure-NVMe 0 GiB DRAM)
C_EXACT = "#64748B"     # Slate dashed (v1 Exact Baseline)
C_OOM = "#DC2626"       # Crimson (OOM)
C_GRID = "#E5E7EB"
C_LEFT_BG = "#FFFDF7"
C_RIGHT_BG = "#F4F8FF"


def despine(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_color("#4B5563")
    ax.spines["top"].set_linewidth(0.8)


def ok_rows(rows):
    return [r for r in rows if r.get("status", "OK") == "OK"]


def main():
    # --- Data extraction ---
    hbm_32k = ok_rows(fullcard["hbm"]["w2_32k_concurrency"])
    hbm_ctx = ok_rows(fullcard["hbm"]["w3_bs1_ctx"])
    v1_exact_32k = ok_rows(fullcard["offload_m3_v2_exact"]["w2_32k_concurrency"])

    tp2_32k = [r for r in ok_rows(tp2["w2_32k_concurrency"]) if r["bs"] <= 64]
    tp2_ctx = ok_rows(tp2["w3_bs1_ctx"])

    v0_32k = [
        exact["suite3_32k_exact_v0_bs32"] if r["bs"] == 32 else r
        for r in ok_rows(exact["suite3_32k_exact_v0"])
    ]
    v4_32k = [
        exact["suite3_32k_exact_v4_bs32"] if r["bs"] == 32 else r
        for r in ok_rows(exact["suite3_32k_exact_v4"])
    ]
    v16_32k = ok_rows(exact["suite3_32k_exact_v16"]) + [
        exact["suite3_32k_exact_v16_bs40"],
        exact["suite3_32k_exact_v16_bs48"],
        exact["suite3_32k_exact_v20_bs56"],
        exact["suite3_32k_exact_v24_bs64"],
    ]

    v0_ctx = ok_rows(exact["suite2_ctx_exact_v0"])
    v4_ctx = ok_rows(exact["suite2_ctx_exact_v4"])
    v16_ctx = ok_rows(exact["suite2_ctx_exact_v16"])

    # --- Figure setup ---
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.2, 5.45))
    fig.subplots_adjust(top=0.72, bottom=0.13, left=0.065, right=0.972, wspace=0.20)

    handles = [
        Line2D([0], [0], color=C_HBM, marker="o", markersize=5.2, linewidth=2.1, label="1× 5090 Pure HBM"),
        Line2D([0], [0], color=C_TP2, linestyle="--", marker="s", markersize=4.4, linewidth=1.7, label="2× 5090 TP=2 Pure HBM (Per-GPU)"),
        Line2D([0], [0], color=C_OOM, marker="X", markersize=7.2, linestyle="None", label="HBM OOM"),
        Line2D([0], [0], color=C_EXACT, linestyle=":", marker="v", markersize=4.6, linewidth=1.8, label="v1 Unbiased (m=3, δ=0)"),
        Line2D([0], [0], color=C_NVME, marker="^", markersize=5.0, linewidth=2.1, label="Exact Pure-NVMe (0 GiB DRAM)"),
        Line2D([0], [0], color=C_T3, marker="s", markersize=4.6, linewidth=2.2, label="Exact 3-Tier (4 GiB DRAM + NVMe)"),
        Line2D([0], [0], color=C_OURS, marker="D", markersize=5.0, linewidth=2.6, label="Exact Direct-UVA (16–24 GiB DRAM)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center", bbox_to_anchor=(0.515, 0.99),
        ncol=4, frameon=False, fontsize=8.5, handlelength=2.2, columnspacing=1.35,
    )

    # ================= Panel (a): 32K Concurrency Scaling =================
    despine(ax_l)
    cutoff_bs = 248320.0 / 32768.0
    ax_l.set_xlim(0, 67.8)
    ax_l.set_ylim(0, 2380)
    ax_l.axvspan(0, cutoff_bs, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_l.axvspan(cutoff_bs, 67.8, color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_l.axvline(cutoff_bs, color=C_OOM, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
    ax_l.text(cutoff_bs + 1.0, 2190, "32 GB HBM Limit\n(bs = 7)", fontsize=7.6,
              color=C_OOM, fontweight="bold", va="top", ha="left", zorder=6)

    # Curves (a)
    xh = [r["bs"] for r in hbm_32k]
    yh = [r["total_tps"] for r in hbm_32k]
    ax_l.plot(xh, yh, color=C_HBM, marker="o", markersize=4.6, linewidth=2.1, zorder=4)
    ax_l.plot([xh[-1], 8.0], [yh[-1], yh[-1]], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.8, zorder=3)
    ax_l.scatter([8.0], [yh[-1]], marker="X", s=82, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.75, zorder=7)

    ax_l.plot([r["bs"] for r in tp2_32k], [r["tps_per_gpu"] for r in tp2_32k],
              color=C_TP2, linestyle="--", marker="s", markersize=4.0, linewidth=1.7, alpha=0.9, zorder=4)

    ax_l.plot([r["bs"] for r in v1_exact_32k], [r["total_tps"] for r in v1_exact_32k],
              color=C_EXACT, linestyle=":", marker="v", markersize=4.3, linewidth=1.8, zorder=3)

    ax_l.plot([r["bs"] for r in v0_32k], [r["total_tps"] for r in v0_32k],
              color=C_NVME, marker="^", markersize=4.6, linewidth=2.1, zorder=4)

    ax_l.plot([r["bs"] for r in v4_32k], [r["total_tps"] for r in v4_32k],
              color=C_T3, marker="s", markersize=4.4, linewidth=2.2, zorder=5)

    ax_l.plot([r["bs"] for r in v16_32k], [r["total_tps"] for r in v16_32k],
              color=C_OURS, marker="D", markersize=4.7, linewidth=2.6, zorder=6)

    # Annotations (a)
    ax_l.annotate(
        "Peak 1,889 tok/s (bs=32)\n+28% vs TP=2/GPU (1,472)",
        xy=(32, 1888.5), xytext=(22.0, 2110),
        fontsize=8.0, fontweight="bold", color=C_OURS, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0), zorder=8,
    )
    ax_l.text(64.5, 1606.4 - 60, "1,606 tok/s\n(bs=64, 21.5 GB)",
              fontsize=7.9, fontweight="bold", color=C_OURS, ha="right", va="top", zorder=8)
    ax_l.text(64.5, 2167.7 + 42, "2,168/GPU", fontsize=7.8, fontweight="bold",
              color=C_TP2, ha="right", va="bottom", zorder=8)
    ax_l.annotate(
        "1,336 (Mode 5)",
        xy=(16.0, 1335.9), xytext=(18.8, 1415),
        fontsize=7.6, fontweight="bold", color=C_T3, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_T3, lw=0.9), zorder=8,
    )
    ax_l.text(32.5, 864.2 + 38, "864", fontsize=7.8, fontweight="bold",
              color=C_T3, ha="left", va="bottom", zorder=8)
    ax_l.text(32.5, 542.5 + 30, "543 (+51% vs v1)", fontsize=7.6, fontweight="bold",
              color=C_NVME, ha="left", va="bottom", zorder=8)
    ax_l.text(32.5, 359.3 - 35, "359 (v1)", fontsize=7.4, color=C_EXACT,
              ha="left", va="top", zorder=8)

    ax_l.set_xticks([1, 7, 16, 24, 32, 40, 48, 56, 64])
    ax_l.set_xticklabels(["1", "7", "16", "24", "32", "40", "48", "56", "64"])
    ax_l.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_l.set_xlabel("Concurrent Requests (32K Context, Bit-Exact --exact FP8)")
    ax_l.set_ylabel("Decode Throughput (tok/s, Single GPU or Per-GPU)")

    ax_lt = ax_l.twiny()
    ax_lt.spines["right"].set_visible(False)
    ax_lt.spines["top"].set_color("#4B5563")
    ax_lt.spines["top"].set_linewidth(0.8)
    ax_lt.set_xlim(ax_l.get_xlim())
    ax_lt.set_xticks([1, 16, 32, 48, 64])
    ax_lt.set_xticklabels(["0.34", "5.37", "10.74", "16.11", "21.47"], fontsize=8.0, color="#4B5563")
    ax_lt.set_xlabel("Live QSA KV Cache (GB)", fontsize=8.6, color="#4B5563", labelpad=4)
    ax_l.set_title("(a) 32K Concurrency Scaling (1× RTX 5090 up to 9.1× HBM Cap.)", loc="left", pad=26)

    # ================= Panel (b): bs=1 Context Scaling =================
    despine(ax_r)
    cutoff_k = 248320.0 / 1024.0
    ax_r.set_xlim(0, 1110)
    ax_r.set_ylim(0, 185)
    ax_r.axvspan(0, cutoff_k, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_r.axvspan(cutoff_k, 1110, color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_r.axvline(cutoff_k, color=C_OOM, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
    ax_r.text(cutoff_k + 18, 22, "32 GB HBM Limit\n(248K)", fontsize=7.6,
              color=C_OOM, fontweight="bold", va="bottom", ha="left", zorder=6)

    xhc = [r["seq_len"] / 1024.0 for r in hbm_ctx]
    yhc = [r["single_user_tps"] for r in hbm_ctx]
    ax_r.plot(xhc, yhc, color=C_HBM, marker="o", markersize=4.6, linewidth=2.1, zorder=4)
    ax_r.plot([xhc[-1], 256.0], [yhc[-1], yhc[-1]], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.8, zorder=3)
    ax_r.scatter([256.0], [yhc[-1]], marker="X", s=82, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.75, zorder=7)

    ax_r.plot([r["seq_len"] / 1024.0 for r in tp2_ctx], [r["tps_per_gpu"] for r in tp2_ctx],
              color=C_TP2, linestyle="--", marker="s", markersize=4.0, linewidth=1.7, alpha=0.9, zorder=4)

    ax_r.plot([r["seq_len"] / 1024.0 for r in v0_ctx], [r["single_user_tps"] for r in v0_ctx],
              color=C_NVME, marker="^", markersize=4.6, linewidth=2.1, zorder=4)

    ax_r.plot([r["seq_len"] / 1024.0 for r in v4_ctx], [r["single_user_tps"] for r in v4_ctx],
              color=C_T3, marker="s", markersize=4.4, linewidth=2.2, zorder=5)

    ax_r.plot([r["seq_len"] / 1024.0 for r in v16_ctx], [r["single_user_tps"] for r in v16_ctx],
              color=C_OURS, marker="D", markersize=4.7, linewidth=2.6, zorder=6)

    # Annotations at 1M (clean non-overlapping vertical stagger)
    x_1m = 1048064.0 / 1024.0
    ax_r.annotate(
        "138.7 tok/s (1.87× TP=2/GPU)",
        xy=(x_1m, 138.7), xytext=(x_1m - 8, 161.5),
        fontsize=8.0, fontweight="bold", color=C_OURS, ha="right", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_OURS, lw=1.0), zorder=8,
    )
    ax_r.text(x_1m - 8, 124.7 - 5.5, "124.7 (4 GiB DRAM + NVMe)", fontsize=7.7,
              fontweight="bold", color=C_T3, ha="right", va="top", zorder=8)
    ax_r.text(x_1m - 8, 104.0 - 5.5, "104.0 (Pure NVMe, 0 DRAM)", fontsize=7.7,
              fontweight="bold", color=C_NVME, ha="right", va="top", zorder=8)
    ax_r.text(x_1m - 8, 74.27 - 5.0, "74.3 (2× 5090 TP=2/GPU)", fontsize=7.6,
              fontweight="bold", color=C_TP2, ha="right", va="top", zorder=8)

    ax_r.set_xticks([16, 248, 512, 768, 1024])
    ax_r.set_xticklabels(["16K", "248K", "512K", "768K", "1M"])
    ax_r.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_r.set_xlabel("Context Length (Tokens, bs = 1, Bit-Exact --exact FP8)")
    ax_r.set_ylabel("Decode Throughput (tok/s, Single GPU or Per-GPU)")

    ax_rt = ax_r.twiny()
    ax_rt.spines["right"].set_visible(False)
    ax_rt.spines["top"].set_color("#4B5563")
    ax_rt.spines["top"].set_linewidth(0.8)
    ax_rt.set_xlim(ax_r.get_xlim())
    ax_rt.set_xticks([16, 248.32, 512, 768, 1023.5])
    ax_rt.set_xticklabels(["0.17", "2.54", "5.37", "8.05", "10.73"], fontsize=8.0, color="#4B5563")
    ax_rt.set_xlabel("Live QSA KV Cache (GB)", fontsize=8.6, color="#4B5563", labelpad=4)
    ax_r.set_title("(b) Single-Request Long-Context Scaling (16K → 1M)", loc="left", pad=26)

    fig.savefig(OUT_FIG_REPO, bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)
    print("Saved:", OUT_FIG_REPO)


if __name__ == "__main__":
    main()
