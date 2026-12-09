import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.gridspec import GridSpec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "figures")
PDF_DIR = os.path.join(REPO_ROOT, "build", "pdf")
DATA_PATH = os.path.join(REPO_ROOT, "results", "fullcard_1m_sglang.json")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PDF_DIR, exist_ok=True)

with open(DATA_PATH, "r") as f:
    raw = json.load(f)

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
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.6,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "savefig.dpi": 300,
})

C_HBM = "#D97706"       # Amber (Pure HBM)
C_OURS = "#1D4ED8"      # Cobalt Blue (MFlashKV + MSA2 Lookahead)
C_OOM = "#DC2626"       # Crimson (OOM)
C_SYNC = "#94A3B8"      # Slate (Sync m=0)
C_EXACT = "#64748B"     # Dark Slate (Standard Top-K)
C_GRID = "#E5E7EB"
C_LEFT_BG = "#FFFDF7"
C_RIGHT_BG = "#F4F8FF"


def ok_rows(mode, bench):
    return [r for r in raw[mode][bench] if r.get("status") == "OK"]


def despine(ax, keep_top=True):
    ax.spines["right"].set_visible(False)
    if not keep_top:
        ax.spines["top"].set_visible(False)
    else:
        ax.spines["top"].set_color("#4B5563")
        ax.spines["top"].set_linewidth(0.8)


def legend_handles():
    return [
        Line2D([0], [0], color=C_HBM, marker="o", markersize=5.6, linewidth=2.2, label="Pure HBM"),
        Line2D([0], [0], color=C_OURS, marker="D", markersize=5.4, linewidth=2.5, label="MFlashKV + MSA2 Lookahead"),
        Line2D([0], [0], color=C_OOM, marker="X", markersize=7.6, linestyle="None", label="OOM"),
    ]


hbm_16k = ok_rows("hbm", "w1_16k_concurrency")
hbm_32k = ok_rows("hbm", "w2_32k_concurrency")
hbm_64k = ok_rows("hbm", "w4_64k_concurrency")
hbm_ctx = ok_rows("hbm", "w3_bs1_ctx")

m3_16k = ok_rows("offload_m3_v2", "w1_16k_concurrency")
m3_32k = ok_rows("offload_m3_v2", "w2_32k_concurrency")
m3_64k = ok_rows("offload_m3_v2", "w4_64k_concurrency")
m3_128k = ok_rows("offload_m3_v2", "w5_128k_concurrency")
m3_256k = ok_rows("offload_m3_v2", "w6_256k_concurrency")
m3_512k = ok_rows("offload_m3_v2", "w7_512k_concurrency")
m3_ctx = ok_rows("offload_m3_v2", "w3_bs1_ctx")

m3_exact_32k = ok_rows("offload_m3_v2_exact", "w2_32k_concurrency")
m0_32k = ok_rows("offload_m0_v2", "w2_32k_concurrency")
st_m3_16k = ok_rows("stress_m3_v2_98304", "stress_16k")
st_m0_16k = ok_rows("stress_m0_v2_98304", "stress_16k")
st_m3_32k = ok_rows("stress_m3_v2_98304", "stress_32k")
st_m0_32k = ok_rows("stress_m0_v2_98304", "stress_32k")


def save_both(fig, stem, extra_png_stem=None):
    png = os.path.join(OUT_DIR, f"{stem}.png")
    pdf = os.path.join(PDF_DIR, f"{stem}.pdf")
    fig.savefig(png, bbox_inches="tight", pad_inches=0.24, dpi=300)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.24)
    if extra_png_stem is not None:
        extra_png = os.path.join(OUT_DIR, f"{extra_png_stem}.png")
        fig.savefig(extra_png, bbox_inches="tight", pad_inches=0.24, dpi=300)
        print("Saved", extra_png)
    plt.close(fig)
    print("Saved", png)


def plot_pair_panel(
    ax,
    x_hbm, y_hbm,
    x_ours, y_ours,
    cutoff_x, oom_x,
    xlim, ylim,
    xticks, xticklabels,
    top_ticks, top_labels,
    xlabel, ylabel,
    title=None,
    limit_pos=None,
    end_label=None, end_offset=(0, 22), end_ha="right",
):
    despine(ax, keep_top=True)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    ax.axvspan(xlim[0], cutoff_x, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax.axvspan(cutoff_x, xlim[1], color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax.axvline(cutoff_x, color=C_OOM, linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)

    if limit_pos is not None:
        ax.text(limit_pos[0], limit_pos[1], "32 GB HBM Limit",
                fontsize=7.8, color=C_OOM, fontweight="bold", va="center", ha="left", zorder=6)

    ax.plot(x_hbm, y_hbm, color=C_HBM, marker="o", markersize=4.8, linewidth=2.2, zorder=4)
    lx, ly = x_hbm[-1], y_hbm[-1]
    ax.plot([lx, oom_x], [ly, ly], color=C_OOM, linestyle=":", linewidth=1.25, alpha=0.75, zorder=3)
    ax.scatter([oom_x], [ly], marker="X", s=88, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.75, zorder=6)

    ax.plot(x_ours, y_ours, color=C_OURS, marker="D", markersize=4.8, linewidth=2.5, zorder=5)

    if end_label is not None:
        ax.text(x_ours[-1] + end_offset[0], y_ours[-1] + end_offset[1], end_label,
                fontsize=8.6, fontweight="bold", color=C_OURS, ha=end_ha, va="bottom", zorder=7)

    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax_top = ax.twiny()
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["top"].set_color("#4B5563")
    ax_top.spines["top"].set_linewidth(0.8)
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(top_ticks)
    ax_top.set_xticklabels(top_labels, fontsize=8.0, color="#4B5563")
    ax_top.set_xlabel("KV Cache (GB)", fontsize=8.6, color="#4B5563", labelpad=4)

    if title is not None:
        ax.set_title(title, loc="left", pad=26)


# 1) Standalone 32K Concurrency Hero (for 主帖)
def make_post0():
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.115, right=0.965)
    fig.legend(
        handles=legend_handles(),
        loc="upper center", bbox_to_anchor=(0.54, 0.99),
        ncol=3, frameon=False, fontsize=8.8, handlelength=2.1, columnspacing=1.5
    )
    plot_pair_panel(
        ax,
        x_hbm=[r["bs"] for r in hbm_32k],
        y_hbm=[r["total_tps"] for r in hbm_32k],
        x_ours=[r["bs"] for r in m3_32k],
        y_ours=[r["total_tps"] for r in m3_32k],
        cutoff_x=248320.0 / 32768.0,
        oom_x=8.0,
        xlim=(0, 33.8),
        ylim=(0, 1400),
        xticks=[1, 4, 7, 12, 16, 24, 32],
        xticklabels=["1", "4", "7", "12", "16", "24", "32"],
        top_ticks=[1, 8, 16, 24, 32],
        top_labels=["0.34", "2.68", "5.37", "8.05", "10.74"],
        xlabel="Concurrent Requests (32K Context)",
        ylabel="Total Decode Throughput (tok/s)",
        limit_pos=(8.2, 165),
        end_label="1,166 tok/s",
        end_offset=(0.3, 32),
        end_ha="right",
    )
    save_both(fig, "fig_post0_32k_concurrency")


# 2) Standalone bs=1 16K -> 1.05M + Flat VRAM Stacked Figure (for 1/)
def make_post1():
    fig = plt.figure(figsize=(6.8, 5.2))
    gs = GridSpec(2, 1, height_ratios=[2.5, 1.15], hspace=0.14, top=0.81, bottom=0.11, left=0.115, right=0.965)
    ax_top = fig.add_subplot(gs[0])
    ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

    fig.legend(
        handles=legend_handles(),
        loc="upper center", bbox_to_anchor=(0.54, 0.99),
        ncol=3, frameon=False, fontsize=8.8, handlelength=2.1, columnspacing=1.5
    )

    x_h = [r["seq_len"] / 1024.0 for r in hbm_ctx]
    y_h = [r["single_user_tps"] for r in hbm_ctx]
    v_h = [r["vram_used_mib"] / 1024.0 for r in hbm_ctx]

    x_o = [r["seq_len"] / 1024.0 for r in m3_ctx]
    y_o = [r["single_user_tps"] for r in m3_ctx]
    v_o = [r["vram_used_mib"] / 1024.0 for r in m3_ctx]

    cutoff_k = 248320.0 / 1024.0

    # Top subplot: Decode speed
    despine(ax_top, keep_top=True)
    ax_top.set_xlim(0, 1085)
    ax_top.set_ylim(0, 188)
    ax_top.axvspan(0, cutoff_k, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_top.axvspan(cutoff_k, 1085, color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_top.axvline(cutoff_k, color=C_OOM, linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)
    ax_top.text(cutoff_k + 18, 28, "32 GB HBM Limit", fontsize=7.8, color=C_OOM, fontweight="bold", va="center")

    ax_top.plot(x_h, y_h, color=C_HBM, marker="o", markersize=4.8, linewidth=2.2, zorder=4)
    ax_top.plot([x_h[-1], 256.0], [y_h[-1], y_h[-1]], color=C_OOM, linestyle=":", linewidth=1.25, alpha=0.75, zorder=3)
    ax_top.scatter([256.0], [y_h[-1]], marker="X", s=88, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.75, zorder=6)

    ax_top.plot(x_o, y_o, color=C_OURS, marker="D", markersize=4.8, linewidth=2.5, zorder=5)
    ax_top.text(x_o[-1] + 5, y_o[-1] + 8, "108.5 tok/s", fontsize=8.6, fontweight="bold", color=C_OURS, ha="right", va="bottom")

    ax_top.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_top.set_ylabel("Decode Throughput (tok/s)")
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ax_twin = ax_top.twiny()
    ax_twin.spines["right"].set_visible(False)
    ax_twin.spines["top"].set_color("#4B5563")
    ax_twin.spines["top"].set_linewidth(0.8)
    ax_twin.set_xlim(ax_top.get_xlim())
    ax_twin.set_xticks([16, 248.32, 512, 768, 1023.5])
    ax_twin.set_xticklabels(["0.17", "2.54", "5.37", "8.05", "10.73"], fontsize=8.0, color="#4B5563")
    ax_twin.set_xlabel("KV Cache (GB)", fontsize=8.6, color="#4B5563", labelpad=4)

    # Bottom subplot: Allocated VRAM
    despine(ax_bot, keep_top=False)
    ax_bot.set_ylim(24, 34.2)
    ax_bot.set_yticks([26, 29, 32])
    ax_bot.axvspan(0, cutoff_k, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_bot.axvspan(cutoff_k, 1085, color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_bot.axvline(cutoff_k, color=C_OOM, linestyle="--", linewidth=1.35, alpha=0.85, zorder=2)
    ax_bot.axhline(32607.0 / 1024.0, color="#6B7280", linestyle=":", linewidth=1.1, zorder=2)
    ax_bot.text(1065, 32.15, "GPU Capacity (31.8 GiB)", fontsize=7.6, color="#4B5563", ha="right", va="bottom")

    ax_bot.plot(x_h, v_h, color=C_HBM, marker="o", markersize=4.2, linewidth=2.0, zorder=4)
    ax_bot.plot([x_h[-1], 256.0], [v_h[-1], v_h[-1]], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.75, zorder=3)
    ax_bot.scatter([256.0], [v_h[-1]], marker="X", s=72, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.7, zorder=6)

    ax_bot.plot(x_o, v_o, color=C_OURS, marker="D", markersize=4.2, linewidth=2.2, zorder=5)
    ax_bot.text(x_o[-1], v_o[-1] - 0.9, "28.9 GiB", fontsize=8.3, fontweight="bold", color=C_OURS, ha="right", va="top")

    ax_bot.set_xticks([16, 248, 512, 768, 1024])
    ax_bot.set_xticklabels(["16K", "248K", "512K", "768K", "1.05M"])
    ax_bot.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_bot.set_xlabel("Context Length (Tokens, bs = 1)")
    ax_bot.set_ylabel("VRAM (GiB)")

    save_both(fig, "fig_post1_bs1_1m_vram")


# 3) 7x7 Lower-Triangular Context x Batch Throughput Matrix (for 2/)
def make_post2():
    ctx_list = [16384, 32768, 65536, 131072, 262144, 524288, 1048064]
    ctx_labels = ["16K", "32K", "64K", "128K", "256K", "512K", "1.05M"]
    bs_list = [1, 2, 4, 8, 16, 32, 64]

    lookup = {}
    for bench in ["w1_16k_concurrency", "w2_32k_concurrency", "w4_64k_concurrency", "w5_128k_concurrency", "w6_256k_concurrency", "w7_512k_concurrency"]:
        for r in ok_rows("offload_m3_v2", bench):
            lookup[(r["seq_len"], r["bs"])] = r["total_tps"]
    for r in ok_rows("offload_m3_v2", "w3_bs1_ctx"):
        lookup[(r["seq_len"], 1)] = r["total_tps"]

    mat = np.full((7, 7), np.nan)
    for i, b in enumerate(bs_list):
        for j, c in enumerate(ctx_list):
            if i + j <= 6:
                assert (c, b) in lookup, f"Missing cell ({c}, {b})"
                mat[i, j] = lookup[(c, b)]

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    fig.subplots_adjust(top=0.94, bottom=0.12, left=0.11, right=0.86)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#FFFFFF")
    im = ax.imshow(mat, origin="lower", cmap=cmap, vmin=0, vmax=1600, aspect="auto")

    for i in range(7):
        for j in range(7):
            val = mat[i, j]
            if not np.isnan(val):
                txt_col = "#FFFFFF" if val >= 850 else "#0F172A"
                ax.text(j, i, f"{int(round(val)):,}", ha="center", va="center",
                        fontsize=8.8, fontweight="bold", color=txt_col)

    # White cell borders
    ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Stepped crimson Pure HBM feasibility boundary (seq * bs <= 248,320)
    # Valid (j, i) under HBM: j=0: i<=3; j=1: i<=2; j=2: i<=1; j=3: i<=0; j>=4: none
    bx = [-0.5, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5]
    by = [3.5, 3.5, 2.5, 2.5, 1.5, 1.5, 0.5, 0.5, -0.5]
    ax.plot(bx, by, color=C_OOM, linestyle="--", linewidth=2.3, zorder=6)

    # Minimal boundary annotations in open triangle
    ax.annotate("Pure HBM Limit (248K)", xy=(2.5, 1.5), xytext=(3.8, 4.3),
                fontsize=8.6, fontweight="bold", color=C_OOM, ha="center",
                arrowprops=dict(arrowstyle="->", color=C_OOM, lw=1.2), zorder=7)
    ax.text(4.7, 5.2, "Pure HBM OOM\nServed via NVMe", fontsize=8.6, fontweight="bold",
            color="#1E3A8A", ha="center", va="center")

    ax.set_xticks(range(7))
    ax.set_xticklabels(ctx_labels)
    ax.set_yticks(range(7))
    ax.set_yticklabels([str(b) for b in bs_list])
    ax.set_xlabel("Context Length")
    ax.set_ylabel("Concurrent Requests (Batch Size)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Total Decode Throughput (tok/s)", fontsize=9.2)
    cbar.ax.tick_params(labelsize=8.2)

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    save_both(fig, "fig_post2_context_concurrency_matrix")


# 4) 1x2 Mechanism Ablation (for 3/)
def make_post3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.95))
    fig.subplots_adjust(top=0.86, bottom=0.19, left=0.068, right=0.98, wspace=0.23)

    # Panel (a): GPU Wait per Step (m=0 vs m=3)
    despine(ax1, keep_top=False)
    def wait_step(arr, bs):
        r = [x for x in arr if x["bs"] == bs][0]
        return r["stats"]["gpu_wait_ms"] / r["timed_steps"]

    cats = ["16K × 4\n(384 MB)", "32K × 4\n(384 MB)", "32K × 12\n(2.4 GB)", "32K × 16\n(2.4 GB)"]
    w_m0 = [wait_step(st_m0_16k, 4), wait_step(st_m0_32k, 4), wait_step(m0_32k, 12), wait_step(m0_32k, 16)]
    w_m3 = [wait_step(st_m3_16k, 4), wait_step(st_m3_32k, 4), wait_step(m3_32k, 12), wait_step(m3_32k, 16)]

    gx = np.arange(len(cats))
    bw = 0.35
    ax1.bar(gx - bw / 2, w_m0, width=bw, color=C_SYNC, label="Sync NVMe (m=0)", zorder=4)
    ax1.bar(gx + bw / 2, w_m3, width=bw, color=C_OURS, label="MSA2 Lookahead (m=3)", zorder=4)
    for i in range(len(cats)):
        ax1.text(gx[i] - bw / 2, w_m0[i] + 0.14, f"{w_m0[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#475569")
        ax1.text(gx[i] + bw / 2, w_m3[i] + 0.14, f"{w_m3[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_OURS)

    ax1.set_ylim(0, 7.4)
    ax1.set_xticks(gx)
    ax1.set_xticklabels(cats, fontsize=8.4)
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax1.set_ylabel("GPU NVMe Wait (ms / step)")
    ax1.legend(loc="upper left", frameon=False, fontsize=8.3)
    ax1.set_title("(a) Lookahead Prefetch I/O Stall", loc="left", pad=12)

    # Panel (b): Tail Tie-Breaking @ 32K Concurrency
    despine(ax2, keep_top=False)
    ax2.set_xlim(0, 33.8)
    ax2.set_ylim(0, 1680)
    ax2.set_yticks([0, 400, 800, 1200, 1600])
    ax2.plot([r["bs"] for r in m3_exact_32k], [r["total_tps"] for r in m3_exact_32k],
             color=C_EXACT, linestyle="--", marker="v", markersize=4.6, linewidth=2.0,
             label="Standard Top-K (δ=0.0)", zorder=4)
    ax2.plot([r["bs"] for r in m3_32k], [r["total_tps"] for r in m3_32k],
             color=C_OURS, linestyle="-", marker="D", markersize=4.8, linewidth=2.5,
             label="Residency-Aware Top-K (δ*=0.35)", zorder=5)

    y_ex = m3_exact_32k[-1]["total_tps"]
    y_rs = m3_32k[-1]["total_tps"]
    ax2.annotate("", xy=(32, y_rs - 25), xytext=(32, y_ex + 25),
                 arrowprops=dict(arrowstyle="<->", color=C_OURS, lw=1.4), zorder=6)
    ax2.text(31.0, (y_rs + y_ex) / 2, "3.25×", ha="right", va="center", fontsize=9.2, fontweight="bold", color=C_OURS)
    ax2.text(32.2, y_rs + 25, "1,166", ha="right", va="bottom", fontsize=8.3, fontweight="bold", color=C_OURS)
    ax2.text(32.2, y_ex - 40, "359", ha="right", va="top", fontsize=8.3, fontweight="bold", color=C_EXACT)

    ax2.set_xticks([1, 8, 16, 24, 32])
    ax2.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax2.set_xlabel("Concurrent Requests (32K Context)")
    ax2.set_ylabel("Total Decode Throughput (tok/s)")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), frameon=False, fontsize=8.3)
    ax2.set_title("(b) Residency-Aware Tail Tie-Breaking", loc="left", pad=12)

    save_both(fig, "fig_post3_ablation_clean")


# 5) 1x2 Paired Hero Figure (clean minimalist replacement for fig2)
def make_fig2():
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 5.1))
    fig.subplots_adjust(top=0.71, bottom=0.13, left=0.065, right=0.975, wspace=0.20)
    fig.legend(
        handles=legend_handles(),
        loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=3, frameon=False, fontsize=9.0, handlelength=2.2, columnspacing=1.8
    )

    plot_pair_panel(
        ax_l,
        x_hbm=[r["bs"] for r in hbm_32k],
        y_hbm=[r["total_tps"] for r in hbm_32k],
        x_ours=[r["bs"] for r in m3_32k],
        y_ours=[r["total_tps"] for r in m3_32k],
        cutoff_x=248320.0 / 32768.0,
        oom_x=8.0,
        xlim=(0, 33.8),
        ylim=(0, 1400),
        xticks=[1, 4, 7, 12, 16, 24, 32],
        xticklabels=["1", "4", "7", "12", "16", "24", "32"],
        top_ticks=[1, 8, 16, 24, 32],
        top_labels=["0.34", "2.68", "5.37", "8.05", "10.74"],
        xlabel="Concurrent Requests (32K Context)",
        ylabel="Total Decode Throughput (tok/s)",
        title="(a) 32K Concurrency Scaling",
        limit_pos=(8.2, 170),
        end_label="1,166 tok/s",
        end_offset=(0.3, 30),
        end_ha="right",
    )

    plot_pair_panel(
        ax_r,
        x_hbm=[r["seq_len"] / 1024.0 for r in hbm_ctx],
        y_hbm=[r["single_user_tps"] for r in hbm_ctx],
        x_ours=[r["seq_len"] / 1024.0 for r in m3_ctx],
        y_ours=[r["single_user_tps"] for r in m3_ctx],
        cutoff_x=248320.0 / 1024.0,
        oom_x=256.0,
        xlim=(0, 1085),
        ylim=(0, 188),
        xticks=[16, 248, 512, 768, 1024],
        xticklabels=["16K", "248K", "512K", "768K", "1.05M"],
        top_ticks=[16, 248.32, 512, 768, 1023.5],
        top_labels=["0.17", "2.54", "5.37", "8.05", "10.73"],
        xlabel="Context Length (bs = 1)",
        ylabel="Decode Throughput (tok/s)",
        title="(b) Single-Request Context Scaling",
        limit_pos=(268, 30),
        end_label="108.5 tok/s",
        end_offset=(5, 8),
        end_ha="right",
    )

    save_both(fig, "fig2_mflashkv_frontier_hero")


# 6) 2x2 Multi-Scale Workload Grid (clean minimalist replacement for fig1)
def make_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0))
    fig.subplots_adjust(top=0.84, bottom=0.07, left=0.068, right=0.975, hspace=0.58, wspace=0.20)
    fig.legend(
        handles=legend_handles(),
        loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=3, frameon=False, fontsize=9.0, handlelength=2.2, columnspacing=1.8
    )

    plot_pair_panel(
        axes[0, 0],
        x_hbm=[r["bs"] for r in hbm_16k],
        y_hbm=[r["total_tps"] for r in hbm_16k],
        x_ours=[r["bs"] for r in m3_16k],
        y_ours=[r["total_tps"] for r in m3_16k],
        cutoff_x=248320.0 / 16384.0,
        oom_x=16.0,
        xlim=(0, 67.5),
        ylim=(0, 1720),
        xticks=[1, 8, 15, 24, 32, 48, 64],
        xticklabels=["1", "8", "15", "24", "32", "48", "64"],
        top_ticks=[1, 16, 32, 48, 64],
        top_labels=["0.17", "2.68", "5.37", "8.05", "10.74"],
        xlabel="Concurrent Requests (16K Context)",
        ylabel="Total Decode Throughput (tok/s)",
        title="(a) 16K Context Concurrency",
        limit_pos=(16.8, 230),
        end_label="874 tok/s",
        end_offset=(0.5, -155),
        end_ha="right",
    )

    plot_pair_panel(
        axes[0, 1],
        x_hbm=[r["bs"] for r in hbm_32k],
        y_hbm=[r["total_tps"] for r in hbm_32k],
        x_ours=[r["bs"] for r in m3_32k],
        y_ours=[r["total_tps"] for r in m3_32k],
        cutoff_x=248320.0 / 32768.0,
        oom_x=8.0,
        xlim=(0, 33.8),
        ylim=(0, 1400),
        xticks=[1, 4, 7, 12, 16, 24, 32],
        xticklabels=["1", "4", "7", "12", "16", "24", "32"],
        top_ticks=[1, 8, 16, 24, 32],
        top_labels=["0.34", "2.68", "5.37", "8.05", "10.74"],
        xlabel="Concurrent Requests (32K Context)",
        ylabel="Total Decode Throughput (tok/s)",
        title="(b) 32K Context Concurrency",
        limit_pos=(8.2, 175),
        end_label="1,166 tok/s",
        end_offset=(0.3, 30),
        end_ha="right",
    )

    plot_pair_panel(
        axes[1, 0],
        x_hbm=[r["bs"] for r in hbm_64k],
        y_hbm=[r["total_tps"] for r in hbm_64k],
        x_ours=[r["bs"] for r in m3_64k],
        y_ours=[r["total_tps"] for r in m3_64k],
        cutoff_x=248320.0 / 65536.0,
        oom_x=4.0,
        xlim=(0, 17.0),
        ylim=(0, 960),
        xticks=[1, 3, 4, 8, 12, 16],
        xticklabels=["1", "3", "4", "8", "12", "16"],
        top_ticks=[1, 4, 8, 12, 16],
        top_labels=["0.67", "2.68", "5.37", "8.05", "10.74"],
        xlabel="Concurrent Requests (64K Context)",
        ylabel="Total Decode Throughput (tok/s)",
        title="(c) 64K Context Concurrency",
        limit_pos=(4.2, 125),
        end_label="824 tok/s",
        end_offset=(0.2, 24),
        end_ha="right",
    )

    plot_pair_panel(
        axes[1, 1],
        x_hbm=[r["seq_len"] / 1024.0 for r in hbm_ctx],
        y_hbm=[r["single_user_tps"] for r in hbm_ctx],
        x_ours=[r["seq_len"] / 1024.0 for r in m3_ctx],
        y_ours=[r["single_user_tps"] for r in m3_ctx],
        cutoff_x=248320.0 / 1024.0,
        oom_x=256.0,
        xlim=(0, 1085),
        ylim=(0, 188),
        xticks=[16, 248, 512, 768, 1024],
        xticklabels=["16K", "248K", "512K", "768K", "1.05M"],
        top_ticks=[16, 248.32, 512, 768, 1023.5],
        top_labels=["0.17", "2.54", "5.37", "8.05", "10.73"],
        xlabel="Context Length (bs = 1)",
        ylabel="Decode Throughput (tok/s)",
        title="(d) Single-Request Long Context",
        limit_pos=(268, 30),
        end_label="108.5 tok/s",
        end_offset=(5, 8),
        end_ha="right",
    )

    save_both(fig, "fig1_mflashkv_qwen4_4panel")


if __name__ == "__main__":
    make_post0()
    make_post1()
    make_post2()
    make_post3()
    make_fig2()
    make_fig1()
