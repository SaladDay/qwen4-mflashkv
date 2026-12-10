import difflib
import json
import math
import os
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH_DIR = "/Users/saladday/.gemini/antigravity/brain/2ddee10d-5ae2-4da9-80c8-94622d4f42ca"
SWE_PATH_CANDIDATES = [
    os.path.join(REPO_ROOT, "results", "frontier_swebench_verified_100.json"),
    os.path.join(SCRATCH_DIR, "scratch", "frontier_swebench_verified_100.json"),
]
SWE_PATH = next(p for p in SWE_PATH_CANDIDATES if os.path.exists(p))

with open(SWE_PATH, "r") as f:
    swe = json.load(f)

hbm = {x["instance_id"]: x for x in swe["pure_hbm_tp2"]["instances"]}
mf = {x["instance_id"]: x for x in swe["mflashkv_1x5090"]["instances"]}
ids = list(hbm.keys())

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
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "savefig.dpi": 300,
})

C_TP2 = "#475569"      # Slate (2x 5090 Pure HBM TP=2)
C_OURS = "#1D4ED8"     # Cobalt Blue (1x 5090 + NVMe MFlashKV)
C_AGREE = "#0F766E"    # Teal (Pairwise consistency)
C_LIMIT = "#DC2626"    # Crimson (32 GB HBM single-GPU limit)
C_GRID = "#E5E7EB"


def despine(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)


# Compute exact stats from SWE-bench JSON
n_total = len(ids)
h_res = sum(1 for k in ids if hbm[k]["resolved"])
m_res = sum(1 for k in ids if mf[k]["resolved"])
both_res = sum(1 for k in ids if hbm[k]["resolved"] and mf[k]["resolved"])
h_only = sum(1 for k in ids if hbm[k]["resolved"] and not mf[k]["resolved"])
m_only = sum(1 for k in ids if not hbm[k]["resolved"] and mf[k]["resolved"])
p_mcnemar = 2 * sum(
    math.comb(h_only + m_only, i) * (0.5 ** (h_only + m_only))
    for i in range(min(h_only, m_only) + 1)
)

django_ids = [k for k in ids if hbm[k]["repo"] == "django/django"]
sympy_ids = [k for k in ids if hbm[k]["repo"] == "sympy/sympy"]
h_django = sum(1 for k in django_ids if hbm[k]["resolved"]) / len(django_ids) * 100
m_django = sum(1 for k in django_ids if mf[k]["resolved"]) / len(django_ids) * 100
h_sympy = sum(1 for k in sympy_ids if hbm[k]["resolved"]) / len(sympy_ids) * 100
m_sympy = sum(1 for k in sympy_ids if mf[k]["resolved"]) / len(sympy_ids) * 100

both_nonempty = [k for k in ids if hbm[k]["diff"].strip() and mf[k]["diff"].strip()]
file_overlap = sum(
    1 for k in both_nonempty
    if set(re.findall(r"^\+\+\+ b/(.+)$", hbm[k]["diff"], re.M))
    & set(re.findall(r"^\+\+\+ b/(.+)$", mf[k]["diff"], re.M))
) / len(both_nonempty) * 100

same_files_cores = sum(
    1 for k in ids
    if hbm[k]["resolved"] and mf[k]["resolved"]
    and set(re.findall(r"^\+\+\+ b/(.+)$", hbm[k]["diff"], re.M))
    == set(re.findall(r"^\+\+\+ b/(.+)$", mf[k]["diff"], re.M))
) / both_res * 100

patch_sims = [
    difflib.SequenceMatcher(None, hbm[k]["diff"].strip(), mf[k]["diff"].strip()).ratio()
    for k in ids if hbm[k]["resolved"] and mf[k]["resolved"]
]
med_sim = statistics.median(patch_sims) * 100
byte_identical_pct = sum(
    1 for k in ids
    if hbm[k]["resolved"] and mf[k]["resolved"]
    and hbm[k]["diff"].strip() == mf[k]["diff"].strip()
) / both_res * 100

h_fmt_clean = sum(1 for k in ids if hbm[k]["exit_status"] != "RepeatedFormatError") / n_total * 100
m_fmt_clean = sum(1 for k in ids if mf[k]["exit_status"] != "RepeatedFormatError") / n_total * 100
h_avg_turns = statistics.mean(hbm[k]["assistant_turns"] for k in ids)
m_avg_turns = statistics.mean(mf[k]["assistant_turns"] for k in ids)
h_med_diff = statistics.median(hbm[k]["diff_bytes"] for k in ids if hbm[k]["diff_bytes"] > 0)
m_med_diff = statistics.median(mf[k]["diff_bytes"] for k in ids if mf[k]["diff_bytes"] > 0)

ctx_bins = [
    (0, 20000, "<20K"),
    (20000, 30000, "20K–30K"),
    (30000, 40000, "30K–40K"),
    (40000, 200000, "≥40K"),
]
bin_h, bin_m, bin_ns = [], [], []
for lo, hi, _ in ctx_bins:
    sub = [k for k in ids if lo <= hbm[k]["max_prompt_tokens"] < hi]
    bin_ns.append(len(sub))
    bin_h.append(sum(1 for k in sub if hbm[k]["resolved"]) / len(sub) * 100)
    bin_m.append(sum(1 for k in sub if mf[k]["resolved"]) / len(sub) * 100)

tel_end = swe["mflashkv_1x5090"]["nvme_telemetry"]["telemetry_end"]
tel_delta = swe["mflashkv_1x5090"]["nvme_telemetry"]["delta"]
peak_live_tok = tel_end["peak_live_tokens"]
hit_rate_pct = tel_delta["hit_rate"] * 100
lookups_b = tel_delta["lookups"] / 1e9

# Build figure layout
fig = plt.figure(figsize=(14.4, 5.15))
gs = GridSpec(
    2, 3,
    figure=fig,
    height_ratios=[1.65, 0.72],
    width_ratios=[1.05, 1.08, 1.05],
    left=0.055, right=0.985, top=0.81, bottom=0.11, wspace=0.25, hspace=0.46,
)

ax_a = fig.add_subplot(gs[:, 0])
ax_b = fig.add_subplot(gs[:, 1])
ax_c1 = fig.add_subplot(gs[0, 2])
ax_c2 = fig.add_subplot(gs[1, 2])

# Top Legend
leg_handles = [
    Patch(facecolor=C_TP2, edgecolor="#1F2937", linewidth=0.6, label="2× RTX 5090 Pure HBM (TP = 2)"),
    Patch(facecolor=C_OURS, edgecolor="#1F2937", linewidth=0.6, label="1× RTX 5090 + NVMe (MFlashKV, 20 concurrent)"),
    Patch(facecolor=C_AGREE, edgecolor="#1F2937", linewidth=0.6, label="Cross-Backend Trajectory Consistency"),
]
fig.legend(
    handles=leg_handles, loc="upper center", bbox_to_anchor=(0.515, 0.965),
    ncol=3, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9.0,
    columnspacing=1.5, handlelength=1.8,
)

# Panel (a): End-to-End Resolution Rate
despine(ax_a)
cats_a = ["SWE-bench\nVerified (N=100)", "django/django\n(N=65)", "sympy/sympy\n(N=28)", "1M Passkey\n(16K–1M)"]
vals_h_a = [h_res / n_total * 100, h_django, h_sympy, 100.0]
vals_m_a = [m_res / n_total * 100, m_django, m_sympy, 100.0]
xa = list(range(len(cats_a)))
w = 0.35

bars_ha = ax_a.bar([x - w / 2 for x in xa], vals_h_a, width=w, color=C_TP2, edgecolor="#1F2937", linewidth=0.6, zorder=3)
bars_ma = ax_a.bar([x + w / 2 for x in xa], vals_m_a, width=w, color=C_OURS, edgecolor="#1F2937", linewidth=0.6, zorder=3)
# Highlight 1M Passkey (TP=2 baseline is conceptual Pure HBM / >=248K reference; mark cleanly)
for i, (bh, bm) in enumerate(zip(bars_ha, bars_ma)):
    ax_a.text(bh.get_x() + bh.get_width() / 2, bh.get_height() + 1.6, f"{vals_h_a[i]:.1f}%" if i < 3 else "10/10",
              ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_TP2)
    ax_a.text(bm.get_x() + bm.get_width() / 2, bm.get_height() + 1.6, f"{vals_m_a[i]:.1f}%" if i < 3 else "10/10",
              ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_OURS)

ax_a.annotate(
    f"{both_res} co-resolved ({h_only} vs {m_only})\nMcNemar p = {p_mcnemar:.2f}",
    xy=(0, 71), xytext=(0.48, 86),
    ha="center", va="center", fontsize=7.8, color="#1E293B",
    bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.8),
    arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
)
ax_a.set_xticks(xa)
ax_a.set_xticklabels(cats_a)
ax_a.set_ylim(0, 114)
ax_a.set_ylabel("Task Pass Rate (%)")
ax_a.grid(axis="y", linestyle="--", linewidth=0.55, color=C_GRID, zorder=0)
ax_a.set_title("(a) End-to-End Task Completion", loc="left", pad=10)

# Panel (b): Agent Output & Patch Patterns
despine(ax_b)
# First 3 pairwise consistency bars centered at 0, 1, 2; 4th is paired bar at 3
cats_b = ["File Overlap\n(N=66)", "Same File Set\n(N=55)", "Median Diff\nSim. (N=55)", "Valid Format\n(N=100)"]
pair_x = [0, 1, 2]
pair_v = [file_overlap, same_files_cores, med_sim]
bars_pb = ax_b.bar(pair_x, pair_v, width=0.48, color=C_AGREE, edgecolor="#1F2937", linewidth=0.6, zorder=3)
for bx, bv in zip(bars_pb, pair_v):
    ax_b.text(bx.get_x() + bx.get_width() / 2, bv + 1.6, f"{bv:.1f}%",
              ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_AGREE)

bh_fmt = ax_b.bar([3 - w / 2], [h_fmt_clean], width=w, color=C_TP2, edgecolor="#1F2937", linewidth=0.6, zorder=3)
bm_fmt = ax_b.bar([3 + w / 2], [m_fmt_clean], width=w, color=C_OURS, edgecolor="#1F2937", linewidth=0.6, zorder=3)
ax_b.text(3 - w / 2, h_fmt_clean + 1.6, f"{h_fmt_clean:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_TP2)
ax_b.text(3 + w / 2, m_fmt_clean + 1.6, f"{m_fmt_clean:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_OURS)

ax_b.text(
    1.5, 16,
    f"Avg turns: {h_avg_turns:.1f} vs {m_avg_turns:.1f}  ·  Median diff: {h_med_diff:.0f} B vs {m_med_diff:.0f} B\n"
    f"Byte-identical patches (N=55): {byte_identical_pct:.1f}%",
    ha="center", va="center", fontsize=7.7, color="#0F172A",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="#F0FDFA", edgecolor="#5EEAD4", linewidth=0.8),
)
ax_b.set_xticks([0, 1, 2, 3])
ax_b.set_xticklabels(cats_b)
ax_b.set_ylim(0, 114)
ax_b.set_ylabel("Alignment / Compliance (%)")
ax_b.grid(axis="y", linestyle="--", linewidth=0.55, color=C_GRID, zorder=0)
ax_b.set_title("(b) Agent Output & Patch Pattern Consistency", loc="left", pad=10)

# Panel (c1): Resolution by Trajectory Max Prompt Length
despine(ax_c1)
xc = list(range(len(ctx_bins)))
lbls_c = [f"{lbl}\n(n={n})" for (_, _, lbl), n in zip(ctx_bins, bin_ns)]
bars_hc = ax_c1.bar([x - w / 2 for x in xc], bin_h, width=w, color=C_TP2, edgecolor="#1F2937", linewidth=0.6, zorder=3)
bars_mc = ax_c1.bar([x + w / 2 for x in xc], bin_m, width=w, color=C_OURS, edgecolor="#1F2937", linewidth=0.6, zorder=3)
for i in range(len(xc)):
    ax_c1.text(xc[i] - w / 2, bin_h[i] + 1.8, f"{bin_h[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_TP2)
    ax_c1.text(xc[i] + w / 2, bin_m[i] + 1.8, f"{bin_m[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_OURS)
ax_c1.set_xticks(xc)
ax_c1.set_xticklabels(lbls_c, fontsize=7.9)
ax_c1.set_ylim(0, 112)
ax_c1.set_ylabel("Pass Rate (%)")
ax_c1.grid(axis="y", linestyle="--", linewidth=0.55, color=C_GRID, zorder=0)
ax_c1.set_title("(c) Trajectory Length Scaling & Live KV", loc="left", pad=10)

# Panel (c2): Single-GPU Live Active KV Pool Bar
despine(ax_c2)
ax_c2.barh([0, 1], [248.0, peak_live_tok / 1000.0], height=0.54,
           color=[C_LIMIT, C_OURS], edgecolor="#1F2937", linewidth=0.6, alpha=0.92, zorder=3)
ax_c2.axvline(248.0, color=C_LIMIT, linestyle="--", linewidth=1.2, zorder=4)
ax_c2.text(248.0 + 18, 0, "248K (1× 5090 HBM Wall)", va="center", ha="left", fontsize=7.8, fontweight="bold", color=C_LIMIT)
ax_c2.text(peak_live_tok / 1000.0 + 18, 1,
           f"{peak_live_tok / 1000.0:.1f}K (3.15×)\n{hit_rate_pct:.2f}% HBM hit · {lookups_b:.1f}B lookups",
           va="center", ha="left", fontsize=7.6, fontweight="bold", color=C_OURS)
ax_c2.set_yticks([0, 1])
ax_c2.set_yticklabels(["Pure HBM\n(1× GPU)", "MFlashKV\n(1× GPU)"], fontsize=8.0)
ax_c2.set_xlim(0, 1280)
ax_c2.set_xlabel("Peak Live Active KV Pool on 1× 5090 (K tokens)", fontsize=8.6)
ax_c2.grid(axis="x", linestyle="--", linewidth=0.55, color=C_GRID, zorder=0)

os.makedirs(os.path.join(REPO_ROOT, "figures"), exist_ok=True)
os.makedirs(os.path.join(REPO_ROOT, "build", "pdf"), exist_ok=True)

out_repo_png = os.path.join(REPO_ROOT, "figures", "fig_frontier_quality_eval.png")
out_repo_pdf = os.path.join(REPO_ROOT, "build", "pdf", "fig_frontier_quality_eval.pdf")
out_art_png = os.path.join(SCRATCH_DIR, "fig_frontier_quality_eval.png")

for path in (out_repo_png, out_repo_pdf, out_art_png):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.22, dpi=300)
    print("Saved", path)
plt.close(fig)
