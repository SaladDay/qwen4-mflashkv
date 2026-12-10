import difflib
import json
import os
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART_DIR = os.environ.get("ART_DIR", "")

with open(os.path.join(REPO_ROOT, "results", "attention_profile_m3.json"), "r") as f:
    attn_prof = json.load(f)
with open(os.path.join(REPO_ROOT, "results", "fullcard_1m_sglang.json"), "r") as f:
    fullcard = json.load(f)
with open(os.path.join(REPO_ROOT, "results", "frontier_swebench_verified_100.json"), "r") as f:
    swe = json.load(f)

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
    "axes.labelsize": 9.4,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "savefig.dpi": 300,
})

C_OURS = "#1D4ED8"   # Cobalt Blue
C_SLATE = "#94A3B8"  # Soft Slate
C_DARK = "#64748B"   # Dark Slate
C_HBM = "#D97706"    # Amber
C_GRID = "#E5E7EB"
C_FAIL = "#DC2626"   # Red OOM marker


def despine(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)


def save_fig(fig, stem):
    os.makedirs(os.path.join(REPO_ROOT, "figures"), exist_ok=True)
    os.makedirs(os.path.join(REPO_ROOT, "build", "pdf"), exist_ok=True)
    out_targets = [
        os.path.join(REPO_ROOT, "figures", f"{stem}.png"),
        os.path.join(REPO_ROOT, "build", "pdf", f"{stem}.pdf"),
    ]
    if ART_DIR:
        os.makedirs(ART_DIR, exist_ok=True)
        out_targets.append(os.path.join(ART_DIR, f"{stem}.png"))
    for out_path in out_targets:
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22)
        print("Saved", out_path)
    plt.close(fig)


# ==============================================================================
# Figure 1 (Point 1): Tiered Attention Weight Share & Real L19 2D QSA Map
# ==============================================================================
def build_fig1_attention():
    rp = attn_prof["rank_profile"]
    summ = attn_prof["summary"]
    w_512 = np.array(rp["mean_w_norm_512"], dtype=np.float64)
    hd_512 = np.array(rp["mean_hit_dist_512"], dtype=np.float64) / 100.0

    tiers = [
        ("Top 1–32", 0, 32),
        ("33–128", 32, 128),
        ("129–256", 128, 256),
        ("257–384", 256, 384),
        ("385–512", 384, 512),
    ]
    tier_labels = [t[0] for t in tiers]
    rec_mass = np.array([float((w_512[s:e] * hd_512[s:e]).sum()) for _, s, e in tiers])
    tot_mass = np.array([float(w_512[s:e].sum()) for _, s, e in tiers])
    miss_mass = np.maximum(0.0, tot_mass - rec_mass)
    blk_hit_pct = np.array([float(hd_512[s:e].mean() * 100.0) for _, s, e in tiers])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.85))
    fig.subplots_adjust(top=0.86, bottom=0.17, left=0.068, right=0.98, wspace=0.24)

    # ---- Panel (a): Stacked Weight Share by Importance Rank Tier ----
    despine(ax1)
    gx = np.arange(len(tiers))
    bw = 0.52

    ax1.bar(
        gx, rec_mass, width=bw, color=C_OURS, edgecolor="none",
        label=f"Recalled Core ({summ['rec512_dist_pct']:.1f}% blk)", zorder=4
    )
    ax1.bar(
        gx, miss_mass, bottom=rec_mass, width=bw, color="#F59E0B", alpha=0.85, edgecolor="none",
        label=f"Unmatched Tail ({100.0 - summ['rec512_dist_pct']:.1f}% blk)", zorder=4
    )

    for i in range(len(tiers)):
        top_y = tot_mass[i]
        ax1.text(
            gx[i], top_y + 4.9, f"{top_y:.1f}%",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111827", zorder=6
        )
        ax1.text(
            gx[i], top_y + 1.3, f"({blk_hit_pct[i]:.1f}% hit)",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold",
            color=C_OURS if i < 2 else "#64748B", zorder=6
        )

    # Clean summary box in open upper-right space above the short tail bars
    ax1.text(
        0.97, 0.73,
        f"Total Softmax Weight Retained: {summ['mass_ret_dist_pct']:.1f}%\n"
        f"(vs. Zero-Shot without Adapter: {summ['mass_ret_zero_pct']:.1f}%)",
        transform=ax1.transAxes, ha="right", va="top",
        fontsize=7.85, color="#1E293B", linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8),
        zorder=6
    )

    ax1.set_xlim(-0.55, len(tiers) - 0.45)
    ax1.set_ylim(0, 84)
    ax1.set_xticks(gx)
    ax1.set_xticklabels(tier_labels)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9, zorder=1)
    ax1.set_xlabel("Oracle Top-512 Blocks Ranked by Attention Weight")
    ax1.set_ylabel("Share of Top-512 Attention Weight (%)")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=False, fontsize=7.9)
    ax1.set_title("(a) Attention Weight by Block Rank Tier (m = 3)", loc="left", pad=11)

    # ---- Panel (b): Real L19 2D QSA Sparse Attention Map ----
    despine(ax2)
    rows_2d = attn_prof["map_2d_L19"]
    qx_h, ky_h, w_h = [], [], []
    qx_m, ky_m, w_m = [], [], []
    for row in rows_2d:
        qp = row["q"]
        for kp, wp, hit in zip(row["k"], row["w"], row["h"]):
            if hit == 1:
                kx, qy, ww = kp, qp, wp
                ky_h.append(kx)
                qx_h.append(qy)
                w_h.append(ww)
            else:
                ky_m.append(kp)
                qx_m.append(qp)
                w_m.append(wp)

    # Note: X = Key Token Position (ky_*), Y = Query Token Position (qx_*)
    x_m, y_m, wm_arr = np.array(ky_m), np.array(qx_m), np.array(w_m)
    x_h, y_h, wh_arr = np.array(ky_h), np.array(qx_h), np.array(w_h)

    # Plot low-weight background hits first in soft translucent blue so high-mass structures pop
    s_h = 1.6 + 11.5 * np.sqrt(np.clip(wh_arr, 0.0, 2.0))
    w_log = np.clip((np.log10(wh_arr + 0.008) - np.log10(0.008)) / 2.15, 0.0, 1.0)
    rgba_h = np.zeros((len(wh_arr), 4), dtype=np.float64)
    rgba_h[:, 0:3] = (29 / 255.0, 78 / 255.0, 216 / 255.0)
    rgba_h[:, 3] = 0.14 + 0.78 * (w_log ** 1.25)
    ax2.scatter(x_h, y_h, s=s_h, c=rgba_h, linewidths=0, zorder=3)

    # Plot unmatched tail misses on top as faint sparse amber flecks (3.2% total mass)
    s_m = 2.2 + 5.5 * np.sqrt(np.clip(wm_arr, 0.0, 1.5))
    rgba_m = np.zeros((len(wm_arr), 4), dtype=np.float64)
    rgba_m[:, 0:3] = (217 / 255.0, 119 / 255.0, 6 / 255.0)
    rgba_m[:, 3] = np.clip(0.28 + 0.40 * np.sqrt(np.clip(wm_arr, 0.0, 1.0)), 0.28, 0.68)
    ax2.scatter(x_m, y_m, s=s_m, c=rgba_m, linewidths=0, zorder=4)

    # Clean causal diagonal reference line
    ax2.plot([2150, 8192], [2150, 8192], color=C_SLATE, linestyle=":", linewidth=1.1, zorder=2)

    # Dummy handles for clean readable legend in empty upper-right (Key > Query) corner
    ax2.scatter([], [], s=24, color=C_OURS, alpha=0.92,
                label=f"Recalled Core ({summ['l19_map_rec512_pct']:.1f}% blk / {summ['l19_map_overlap_mass_pct']:.1f}% mass)")
    ax2.scatter([], [], s=18, color=C_HBM, alpha=0.65,
                label=f"Unmatched Tail ({100.0 - summ['l19_map_overlap_mass_pct']:.1f}% mass)")

    ax2.set_xlim(-160, 8350)
    ax2.set_ylim(8360, 2120)  # Inverted Y: top-left (0, 2.3K) -> bottom-right (8K, 8K)
    ax2.set_xticks([0, 2048, 4096, 6144, 8192])
    ax2.set_xticklabels(["0", "2K", "4K", "6K", "8K"])
    ax2.set_yticks([2304, 4096, 6144, 8192])
    ax2.set_yticklabels(["2.3K", "4K", "6K", "8K"])
    ax2.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.75)
    ax2.set_xlabel("Key Token Position (4-Token QSA Blocks)")
    ax2.set_ylabel("Query Token Position (72 Probes)")
    ax2.legend(loc="upper right", frameon=False, fontsize=7.85, handletextpad=0.35)
    ax2.set_title("(b) Layer-19 QSA Sparse Attention Map (Hit vs. Tail Miss)", loc="left", pad=11)

    save_fig(fig, "fig_near_lossless_1_attn")


# ==============================================================================
# Figure 2 (Point 2): 16K–1M Passkey Retrieval & Single-Turn Fidelity / NIAH
# ==============================================================================
def build_fig2_single_turn():
    hbm = fullcard["hbm"]
    mf = fullcard["offload_m3_v2"]

    rows_mf = mf["w3_bs1_ctx"]
    ctx_labels = []
    for r in rows_mf:
        s = int(r["seq_len"])
        if s >= 1048000:
            ctx_labels.append("1M")
        else:
            ctx_labels.append(f"{round(s / 1024)}K")
    pass_mf = [100.0 if r.get("niah_pass") else 0.0 for r in rows_mf]
    x_idx = np.arange(len(rows_mf))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.85))
    fig.subplots_adjust(top=0.86, bottom=0.17, left=0.068, right=0.98, wspace=0.23)

    # ---- Panel (a): 16K–1M Passkey Retrieval Scaling (bs = 1) ----
    despine(ax1)
    ax1.axvspan(-0.45, 4.5, color="#FFFDF7", zorder=0)
    ax1.axvspan(4.5, 9.45, color="#F4F8FF", zorder=0)
    ax1.axvline(4.5, color=C_SLATE, linestyle="--", linewidth=1.2, zorder=2)
    ax1.text(4.65, 58, "32 GB HBM Wall\n(Pure HBM <= 224K)", fontsize=8.0, color="#475569", fontweight="bold")

    # Pure HBM OOM boundary point at 256K (index 5)
    ax1.scatter([5], [0], color=C_FAIL, marker="X", s=64, zorder=6, label="Pure HBM OOM at 256K (Runtime Cap = 248K)")
    ax1.text(5.18, 4.5, "OOM", color=C_FAIL, fontsize=8.3, fontweight="bold", va="bottom")

    ax1.plot(
        x_idx, pass_mf, color=C_OURS, linestyle="-", marker="D", markersize=5.2, linewidth=2.5,
        label="MFlashKV + NVMe (m = 3): 10 / 10 (100%)", zorder=5
    )

    ax1.set_xlim(-0.45, 9.45)
    ax1.set_ylim(-6, 118)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(ctx_labels, fontsize=7.9)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax1.set_xlabel("Context Length (bs = 1 Decode)")
    ax1.set_ylabel("Passkey Exact Match Rate (%)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.14), frameon=False, fontsize=7.9)
    ax1.set_title("(a) 16K–1M Passkey Retrieval Accuracy (10 / 10 Exact)", loc="left", pad=11)

    # ---- Panel (b): Single-Turn Fidelity & Multi-Depth NIAH ----
    despine(ax2)
    cats = [
        f"Top-1 Token Acc\n(PPL {hbm['ppl']['ppl']:.2f} vs {mf['ppl']['ppl']:.2f})",
        "NIAH 4K\n(8 Tasks)",
        "NIAH 8K\n(8 Tasks)",
        "NIAH 16K\n(8 Tasks)",
        "Multi-Depth\nNIAH (All 24)",
    ]
    vals_hbm = [
        100.0 * hbm["ppl"]["top1_acc"],
        100.0 * hbm["niah"]["4k"],
        100.0 * hbm["niah"]["8k"],
        100.0 * hbm["niah"]["16k"],
        100.0 * hbm["niah"]["overall"],
    ]
    vals_mf = [
        100.0 * mf["ppl"]["top1_acc"],
        100.0 * mf["niah"]["4k"],
        100.0 * mf["niah"]["8k"],
        100.0 * mf["niah"]["16k"],
        100.0 * mf["niah"]["overall"],
    ]
    gx = np.arange(len(cats))
    bw = 0.34
    ax2.bar(gx - bw / 2, vals_hbm, width=bw, color=C_SLATE, edgecolor="none",
            label="Pure HBM (1× 5090 Baseline)", zorder=4)
    ax2.bar(gx + bw / 2, vals_mf, width=bw, color=C_OURS, edgecolor="none",
            label="MFlashKV + NVMe (m = 3, Full CUDA Graph)", zorder=4)

    for i in range(len(cats)):
        ax2.text(gx[i] - bw / 2, vals_hbm[i] + 1.8, f"{vals_hbm[i]:.1f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#475569")
        ax2.text(gx[i] + bw / 2, vals_mf[i] + 1.8, f"{vals_mf[i]:.1f}",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_OURS)

    ax2.set_ylim(0, 126)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(cats, fontsize=7.9)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax2.set_ylabel("Accuracy / Pass Rate (%)")
    ax2.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax2.set_title("(b) Single-Turn Distribution & Multi-Depth NIAH", loc="left", pad=11)

    save_fig(fig, "fig_near_lossless_2_single_turn")


# ==============================================================================
# Figure 3 (Point 3): SWE-bench Verified Agent Parity & Cross-Backend Alignment
# ==============================================================================
def diff_files(patch):
    return set(re.findall(r"^diff --git a/(.+?) b/", patch or "", flags=re.M))


def build_fig3_swebench():
    h_inst = swe["pure_hbm_tp2"]["instances"]
    m_inst = swe["mflashkv_1x5090"]["instances"]
    hbm_by_id = {x["instance_id"]: x for x in h_inst}
    mf_by_id = {x["instance_id"]: x for x in m_inst}
    all_ids = list(hbm_by_id.keys())
    django_ids = [k for k in all_ids if hbm_by_id[k]["repo"] == "django/django"]
    sympy_ids = [k for k in all_ids if hbm_by_id[k]["repo"] == "sympy/sympy"]

    def sub_pass_pct(by_id, ids):
        sub = [k for k in ids if by_id[k].get("diff_bytes", 0) > 0]
        return 100.0 * sum(1 for k in sub if by_id[k]["resolved"]) / len(sub), sum(1 for k in sub if by_id[k]["resolved"]), len(sub)

    h_all_p, h_all_ok, h_all_n = sub_pass_pct(hbm_by_id, all_ids)
    m_all_p, m_all_ok, m_all_n = sub_pass_pct(mf_by_id, all_ids)
    h_dj_p, _, _ = sub_pass_pct(hbm_by_id, django_ids)
    m_dj_p, _, _ = sub_pass_pct(mf_by_id, django_ids)
    h_sy_p, _, _ = sub_pass_pct(hbm_by_id, sympy_ids)
    m_sy_p, _, _ = sub_pass_pct(mf_by_id, sympy_ids)

    vals_hbm = [
        h_all_p,
        h_dj_p,
        h_sy_p,
        100.0 * sum(1 for k in all_ids if hbm_by_id[k]["exit_status"] != "RepeatedFormatError") / len(all_ids),
    ]
    vals_mf = [
        m_all_p,
        m_dj_p,
        m_sy_p,
        100.0 * sum(1 for k in all_ids if mf_by_id[k]["exit_status"] != "RepeatedFormatError") / len(all_ids),
    ]

    both_patch = [k for k in all_ids if diff_files(hbm_by_id[k].get("diff")) and diff_files(mf_by_id[k].get("diff"))]
    both_res = [k for k in all_ids if hbm_by_id[k]["resolved"] and mf_by_id[k]["resolved"]]
    pct_target_ov = 100.0 * sum(1 for k in both_patch if diff_files(hbm_by_id[k]["diff"]) & diff_files(mf_by_id[k]["diff"])) / len(both_patch)
    pct_same_files = 100.0 * sum(1 for k in both_res if diff_files(hbm_by_id[k]["diff"]) == diff_files(mf_by_id[k]["diff"])) / len(both_res)
    pct_patch_sim = 100.0 * statistics.median(
        difflib.SequenceMatcher(None, hbm_by_id[k]["diff"].strip(), mf_by_id[k]["diff"].strip()).ratio()
        for k in both_res
    )
    pct_turn_align = 100.0 * sum(1 for k in all_ids if abs(hbm_by_id[k]["assistant_turns"] - mf_by_id[k]["assistant_turns"]) <= 3) / len(all_ids)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.85))
    fig.subplots_adjust(top=0.86, bottom=0.17, left=0.068, right=0.98, wspace=0.23)

    # ---- Panel (a): SWE-bench Verified Patch Quality (Submitted) ----
    despine(ax1)
    cats1 = [
        f"All Submitted\n({h_all_ok}/{h_all_n} vs {m_all_ok}/{m_all_n})",
        "django\n(Submitted)",
        "sympy\n(Submitted)",
        "Valid Format\n(N = 100)",
    ]
    gx1 = np.arange(len(cats1))
    bw = 0.35
    ax1.bar(gx1 - bw / 2, vals_hbm, width=bw, color=C_SLATE, edgecolor="none",
            label="2× 5090 Pure HBM (TP = 2)", zorder=4)
    ax1.bar(gx1 + bw / 2, vals_mf, width=bw, color=C_OURS, edgecolor="none",
            label="1× 5090 + NVMe (781K Live KV)", zorder=4)

    for i in range(len(cats1)):
        ax1.text(gx1[i] - bw / 2, vals_hbm[i] + 1.8, f"{vals_hbm[i]:.1f}",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#475569")
        ax1.text(gx1[i] + bw / 2, vals_mf[i] + 1.8, f"{vals_mf[i]:.1f}",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_OURS)

    ax1.set_ylim(0, 122)
    ax1.set_xticks(gx1)
    ax1.set_xticklabels(cats1, fontsize=8.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax1.set_ylabel("Pass / Compliance Rate (%)")
    ax1.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax1.set_title("(a) SWE-bench Verified Patch Quality (Submitted)", loc="left", pad=11)

    # ---- Panel (b): Cross-Backend Patch & Trajectory Consistency ----
    despine(ax2)
    cats2 = [
        f"Target File\nOverlap ({len(both_patch)}/{len(both_patch)})",
        f"Exact Same\nFile Set ({int(round(pct_same_files * len(both_res) / 100))}/{len(both_res)})",
        "Median Patch\nSim (N = 55)",
        "Turn Diff <= ±3\n(N = 100)",
    ]
    vals2 = [pct_target_ov, pct_same_files, pct_patch_sim, pct_turn_align]
    gx2 = np.arange(len(cats2))
    ax2.bar(gx2, vals2, width=0.48, color=C_OURS, edgecolor="none",
            label="1× 5090 MFlashKV vs. 2× 5090 Pure HBM", zorder=4)

    for i, v in enumerate(vals2):
        ax2.text(gx2[i], v + 2.0, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_OURS)

    ax2.set_ylim(0, 120)
    ax2.set_xticks(gx2)
    ax2.set_xticklabels(cats2, fontsize=8.1)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax2.set_ylabel("Cross-Backend Agreement (%)")
    ax2.legend(loc="upper right", frameon=False, fontsize=8.0)
    ax2.set_title("(b) Cross-Backend Patch & Trajectory Alignment", loc="left", pad=11)

    save_fig(fig, "fig_frontier_quality_eval")


if __name__ == "__main__":
    build_fig1_attention()
    build_fig2_single_turn()
    build_fig3_swebench()
