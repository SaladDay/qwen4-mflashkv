#!/usr/bin/env python3
"""Render rev-28 style English figures for the Feishu article:
  1. feishu_00_hero.png          — High-impact opening hero figure (2400 x 980 px)
  2. feishu_14_dflash2_decode.png — DFlash2 single-stream vs batch scaling (2400 x 900 px)
  3. feishu_15_dflash2_verify.png — SM120 FP8 + shared-page verify co-design (2400 x 840 px)

Matches `Qwen4 x MFlashKV · Figures` rev 28 visual language 1:1:
  - Pure white #FFFFFF canvas, 2400 px width
  - Rounded-tip gradient bars (#93A3BC slate, #7852DD purple, #EB3049 crimson)
  - OOM pills matching rev 28 11.png (#FDECEF fill, #B42334 bold text)
  - Zero redundant labels; every word carries distinct information
"""

import json
import os
import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.path import Path
from matplotlib.patches import PathPatch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "results")
FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "text.color": "#111111",
    "xtick.color": "#222222",
    "ytick.color": "#555555",
})

GRAY_TOP = "#8E9EB8"
GRAY_BOT = "#F1F4F8"
GRAY_EDGE = "#7E90AC"
GRAY_TXT = "#3F506E"

NAVY_TOP = "#4C5E7D"
NAVY_BOT = "#E8ECF3"
NAVY_EDGE = "#3F506E"
NAVY_TXT = "#2F3E58"

PURP_TOP = "#7852DD"
PURP_BOT = "#EFEAFB"
PURP_EDGE = "#6B44D3"
PURP_TXT = "#623AC9"

RED_TOP = "#EB3049"
RED_BOT = "#FDE6E9"
RED_EDGE = "#DF243D"
RED_TXT = "#D41E37"

OOM_BG = "#FCE8EC"
OOM_EDGE = "#F3C1CA"
OOM_TXT = "#B42334"

GRID_COLOR = "#ECEFF3"
AXIS_COLOR = "#3F506E"
DIVIDER_COLOR = "#E5E7EB"


def _top_rounded_rect_path(x0: float, x1: float, y0: float, y1: float,
                           rx: float, ry: float) -> Path:
    """Rectangle with square bottom corners (y0) and rounded top corners (y1)."""
    rx = min(rx, (x1 - x0) * 0.45)
    ry = min(ry, (y1 - y0) * 0.45)
    k = 0.55228475
    verts = [
        (x0, y0),
        (x0, y1 - ry),
        (x0, y1 - ry * (1 - k)),
        (x0 + rx * (1 - k), y1),
        (x0 + rx, y1),
        (x1 - rx, y1),
        (x1 - rx * (1 - k), y1),
        (x1, y1 - ry * (1 - k)),
        (x1, y1 - ry),
        (x1, y0),
        (x0, y0),
    ]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CLOSEPOLY,
    ]
    return Path(verts, codes)


def _right_rounded_rect_path(x0: float, x1: float, y0: float, y1: float,
                             rx: float, ry: float) -> Path:
    """Horizontal bar with square left corners (x0) and rounded right corners (x1)."""
    rx = min(rx, (x1 - x0) * 0.45)
    ry = min(ry, (y1 - y0) * 0.45)
    k = 0.55228475
    verts = [
        (x0, y0),
        (x1 - rx, y0),
        (x1 - rx * (1 - k), y0),
        (x1, y0 + ry * (1 - k)),
        (x1, y0 + ry),
        (x1, y1 - ry),
        (x1, y1 - ry * (1 - k)),
        (x1 - rx * (1 - k), y1),
        (x1 - rx, y1),
        (x0, y1),
        (x0, y0),
    ]
    codes = [
        Path.MOVETO,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CLOSEPOLY,
    ]
    return Path(verts, codes)


def draw_vbar(ax, xc: float, h: float, w: float, y_max: float,
              c_top: str, c_bot: str, c_edge: str, zorder: int = 3):
    if h <= 0:
        return
    x0, x1 = xc - w / 2.0, xc + w / 2.0
    rx = w * 0.11
    ry = y_max * 0.020
    path = _top_rounded_rect_path(x0, x1, 0.0, h, rx, ry)
    grad = np.linspace(0.0, 1.0, 256).reshape(256, 1)
    cmap = LinearSegmentedColormap.from_list("vg", [c_bot, c_top])
    im = ax.imshow(
        grad, extent=[x0, x1, 0.0, h], origin="lower", aspect="auto",
        cmap=cmap, interpolation="bicubic", zorder=zorder,
    )
    patch = PathPatch(path, facecolor="none", edgecolor=c_edge, linewidth=1.15, zorder=zorder + 1)
    ax.add_patch(patch)
    im.set_clip_path(patch)


def draw_hbar(ax, yc: float, w: float, h: float, x_max: float,
              c_right: str, c_left: str, c_edge: str, zorder: int = 3):
    if w <= 0:
        return
    y0, y1 = yc - h / 2.0, yc + h / 2.0
    rx = x_max * 0.018
    ry = h * 0.18
    path = _right_rounded_rect_path(0.0, w, y0, y1, rx, ry)
    grad = np.linspace(0.0, 1.0, 256).reshape(1, 256)
    cmap = LinearSegmentedColormap.from_list("hg", [c_left, c_right])
    im = ax.imshow(
        grad, extent=[0.0, w, y0, y1], origin="lower", aspect="auto",
        cmap=cmap, interpolation="bicubic", zorder=zorder,
    )
    patch = PathPatch(path, facecolor="none", edgecolor=c_edge, linewidth=1.15, zorder=zorder + 1)
    ax.add_patch(patch)
    im.set_clip_path(patch)


def style_vaxis(ax, y_max: float, y_ticks: list[float]):
    ax.set_ylim(0, y_max)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{int(v):,}" for v in y_ticks], fontsize=13.0, color="#555555")
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", length=0, pad=11)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(AXIS_COLOR)
    ax.spines["bottom"].set_linewidth(1.1)
    ax.spines["bottom"].set_zorder(6)
    for yt in y_ticks:
        if yt > 0:
            ax.axhline(yt, color=GRID_COLOR, linewidth=1.0, zorder=1)


def _find_check(checks: list[dict], name: str) -> dict:
    for c in checks:
        if c.get("name") == name:
            return c
    raise KeyError(name)


def _find_t3(rows: list[dict], bs: int, variant: str) -> dict:
    for r in rows:
        if int(r.get("bs", -1)) == bs and r.get("variant") == variant:
            return r
    raise KeyError(f"bs={bs} {variant}")


def render_fig00_hero(out_path: str):
    """Minimalist 4-panel opening Hero Figure (2400 x 886 px, exact rev 28 03.png DNA).

    Compares Stock SGLang vs. + MFlashKV on the same 1x RTX 5090 across 4 panels,
    with 2 top legend items and zero x-tick clutter.
    """
    fig = plt.figure(figsize=(12.0, 4.43), dpi=200)

    # Top centered 2-item legend matching rev 28 03.png 1:1
    ax_leg = fig.add_axes([0.0, 0.86, 1.0, 0.11])
    ax_leg.set_xlim(0, 12.0)
    ax_leg.set_ylim(0, 1.0)
    ax_leg.axis("off")

    legend_items = [
        (3.55, GRAY_TOP, "SGLang · 1× 5090"),
        (6.45, RED_TOP, "+ MFlashKV · 1× 5090"),
    ]
    for lx, col, lbl in legend_items:
        sw = FancyBboxPatch((lx, 0.28), 0.21, 0.38, boxstyle="round,pad=0.02,rounding_size=0.04",
                            facecolor=col, edgecolor="none")
        ax_leg.add_patch(sw)
        ax_leg.text(lx + 0.32, 0.47, lbl, fontsize=14.2, va="center", ha="left",
                    fontweight="bold", color="#111111")

    # 4 symmetric 2-bar panels, zero x-ticks (exact 03.png style)
    ax1 = fig.add_axes([0.055, 0.12, 0.175, 0.59])
    ax2 = fig.add_axes([0.312, 0.12, 0.175, 0.59])
    ax3 = fig.add_axes([0.562, 0.12, 0.175, 0.59])
    ax4 = fig.add_axes([0.805, 0.12, 0.165, 0.59])

    x2 = np.array([0.0, 1.0])
    bw = 0.62

    # ---- Panel 1: Active KV (GB) ----
    style_vaxis(ax1, y_max=100, y_ticks=[0, 25, 50, 75, 100])
    ax1.set_xticks([])
    draw_vbar(ax1, x2[0], 2.54, bw, 100, GRAY_TOP, GRAY_BOT, GRAY_EDGE)
    ax1.text(x2[0], 2.54 + 2.8, "2.5", ha="center", va="bottom",
             fontsize=13.5, fontweight="bold", color=GRAY_TXT)
    draw_vbar(ax1, x2[1], 85.90, bw, 100, RED_TOP, RED_BOT, RED_EDGE)
    ax1.text(x2[1], 85.90 + 2.8, "85.9", ha="center", va="bottom",
             fontsize=13.5, fontweight="bold", color=RED_TXT)
    ax1.set_xlim(-0.68, 1.68)
    ax1.set_title("Active KV (GB)", fontsize=15.0, fontweight="bold", pad=18, color="#111111")

    # ---- Panel 2: 32K peak (tok/s) ----
    style_vaxis(ax2, y_max=2050, y_ticks=[0, 500, 1000, 1500, 2000])
    ax2.set_xticks([])
    draw_vbar(ax2, x2[0], 806, bw, 2050, GRAY_TOP, GRAY_BOT, GRAY_EDGE)
    ax2.text(x2[0], 806 + 52, "806", ha="center", va="bottom",
             fontsize=13.5, fontweight="bold", color=GRAY_TXT)
    draw_vbar(ax2, x2[1], 1859, bw, 2050, RED_TOP, RED_BOT, RED_EDGE)
    ax2.text(x2[1], 1859 + 52, "1,859", ha="center", va="bottom",
             fontsize=13.5, fontweight="bold", color=RED_TXT)
    ax2.set_xlim(-0.68, 1.68)
    ax2.set_title("32K peak (tok/s)", fontsize=15.0, fontweight="bold", pad=18, color="#111111")

    # ---- Panel 3: 1M decode (tok/s) ----
    style_vaxis(ax3, y_max=160, y_ticks=[0, 40, 80, 120, 160])
    ax3.set_xticks([])
    pill = FancyBboxPatch(
        (x2[0] - 0.30, 4.5), 0.60, 18.0,
        boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=OOM_BG, edgecolor=OOM_EDGE, linewidth=1.0, zorder=5,
    )
    ax3.add_patch(pill)
    ax3.text(x2[0], 13.5, "OOM", ha="center", va="center",
             fontsize=11.5, fontweight="bold", color=OOM_TXT, zorder=6)
    draw_vbar(ax3, x2[1], 137.8, bw, 160, RED_TOP, RED_BOT, RED_EDGE)
    ax3.text(x2[1], 137.8 + 4.2, "137.8", ha="center", va="bottom",
             fontsize=13.5, fontweight="bold", color=RED_TXT)
    ax3.set_xlim(-0.68, 1.68)
    ax3.set_title("1M decode (tok/s)", fontsize=15.0, fontweight="bold", pad=18, color="#111111")

    # ---- Panel 4: Host RAM (GiB) ----
    style_vaxis(ax4, y_max=21.5, y_ticks=[0, 5, 10, 15, 20])
    ax4.set_xticks([])
    draw_vbar(ax4, x2[0], 19.07, bw, 21.5, GRAY_TOP, GRAY_BOT, GRAY_EDGE)
    ax4.text(x2[0], 19.07 + 0.55, "19.1", ha="center", va="bottom",
             fontsize=13.5, fontweight="bold", color=GRAY_TXT)
    draw_vbar(ax4, x2[1], 8.00, bw, 21.5, RED_TOP, RED_BOT, RED_EDGE)
    ax4.text(x2[1], 8.00 + 0.55, "8.0", ha="center", va="bottom",
             fontsize=13.5, fontweight="bold", color=RED_TXT)
    ax4.set_xlim(-0.68, 1.68)
    ax4.set_title("Host RAM (GiB)", fontsize=15.0, fontweight="bold", pad=18, color="#111111")

    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def render_fig14_dflash2_decode(out_path: str):
    with open(os.path.join(RES_DIR, "dflash2_parity_gate.json")) as f:
        pg = json.load(f)
    with open(os.path.join(RES_DIR, "exploratory_lab_results.json")) as f:
        el = json.load(f)
    with open(os.path.join(RES_DIR, "unified_matrix_results.json")) as f:
        mat = json.load(f)

    checks = pg["checks"]
    ce_hbm = el["track2_code_edit_32k_hbm"]["modes"]
    wrap = _find_check(checks, "wraparound_2100")
    ce_mf = _find_check(checks, "code_edit_32k")
    spill_1m = _find_check(checks, "1m_exact_spill_parity")
    ar_1m = mat["unified_approx"]["1048064x1"]
    bs4_base = _find_check(checks, "batch_bs4")
    bs4_rep = _find_check(checks, "replayssm_batch_bs4")
    ar_32k16 = mat["unified_approx"]["32768x16"]
    df_32k16_tps = 180.03

    fig = plt.figure(figsize=(12.0, 4.5), dpi=200)

    ax_leg = fig.add_axes([0.0, 0.86, 1.0, 0.11])
    ax_leg.set_xlim(0, 12.0)
    ax_leg.set_ylim(0, 1.0)
    ax_leg.axis("off")

    sw1 = FancyBboxPatch((3.62, 0.28), 0.22, 0.38, boxstyle="round,pad=0.02,rounding_size=0.04",
                         facecolor=GRAY_TOP, edgecolor="none")
    ax_leg.add_patch(sw1)
    ax_leg.text(3.96, 0.47, "Autoregressive", fontsize=14.2, va="center", ha="left", color="#111111")

    sw2 = FancyBboxPatch((6.38, 0.28), 0.22, 0.38, boxstyle="round,pad=0.02,rounding_size=0.04",
                         facecolor=RED_TOP, edgecolor="none")
    ax_leg.add_patch(sw2)
    ax_leg.text(6.72, 0.47, "DFlash2 · K = 8", fontsize=14.2, va="center", ha="left", color="#111111")

    ax_div = fig.add_axes([0.505, 0.11, 0.002, 0.70])
    ax_div.axvline(0.5, color=DIVIDER_COLOR, linewidth=1.2)
    ax_div.axis("off")

    ax_a = fig.add_axes([0.075, 0.16, 0.395, 0.56])
    ax_b = fig.add_axes([0.565, 0.16, 0.395, 0.56])

    a_labels = ["4K", "32K · HBM", "32K · MFlash", "1M"]
    a_ar = [float(wrap["ar_tok_s"]), float(ce_hbm["ar"]["tok_s"]),
            float(ce_mf["ar_tok_s"]), float(ar_1m["total_tps"])]
    a_df = [float(wrap["df_tok_s"]), float(ce_hbm["dflash2"]["tok_s"]),
            float(ce_mf["df_tok_s"]), float(spill_1m["df_tok_s"])]

    style_vaxis(ax_a, y_max=660, y_ticks=[0, 200, 400, 600])
    gx_a = np.arange(len(a_labels), dtype=float)
    bw = 0.33
    gap = 0.04
    for i in range(len(a_labels)):
        xa = gx_a[i] - (bw + gap) / 2.0
        xd = gx_a[i] + (bw + gap) / 2.0
        draw_vbar(ax_a, xa, a_ar[i], bw, 660, GRAY_TOP, GRAY_BOT, GRAY_EDGE)
        draw_vbar(ax_a, xd, a_df[i], bw, 660, RED_TOP, RED_BOT, RED_EDGE)
        ax_a.text(xa, a_ar[i] + 15, f"{round(a_ar[i]):,}", ha="center", va="bottom",
                  fontsize=12.8, fontweight="bold", color=GRAY_TXT)
        ax_a.text(xd, a_df[i] + 15, f"{round(a_df[i]):,}", ha="center", va="bottom",
                  fontsize=12.8, fontweight="bold", color=RED_TXT)

    ax_a.set_xlim(-0.62, len(a_labels) - 0.38)
    ax_a.set_xticks(gx_a)
    ax_a.set_xticklabels(a_labels, fontsize=12.5, color="#222222")
    ax_a.text(0.0, 1.12, "(a) Single request (tok/s)", transform=ax_a.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    b_labels = ["4K × 4", "4K × 4 · Replay", "32K × 16 · Replay"]
    b_ar = [float(bs4_base["ar_tok_s"]), float(bs4_base["ar_tok_s"]), float(ar_32k16["total_tps"])]
    b_df = [float(bs4_base["df_tok_s"]), float(bs4_rep["df_tok_s"]), df_32k16_tps]

    style_vaxis(ax_b, y_max=1680, y_ticks=[0, 500, 1000, 1500])
    gx_b = np.arange(len(b_labels), dtype=float)
    bw_b = 0.31
    for i in range(len(b_labels)):
        xa = gx_b[i] - (bw_b + gap) / 2.0
        xd = gx_b[i] + (bw_b + gap) / 2.0
        draw_vbar(ax_b, xa, b_ar[i], bw_b, 1680, GRAY_TOP, GRAY_BOT, GRAY_EDGE)
        draw_vbar(ax_b, xd, b_df[i], bw_b, 1680, RED_TOP, RED_BOT, RED_EDGE)
        ax_b.text(xa, b_ar[i] + 38, f"{round(b_ar[i]):,}", ha="center", va="bottom",
                  fontsize=12.8, fontweight="bold", color=GRAY_TXT)
        ax_b.text(xd, b_df[i] + 38, f"{round(b_df[i]):,}", ha="center", va="bottom",
                  fontsize=12.8, fontweight="bold", color=RED_TXT)

    ax_b.set_xlim(-0.62, len(b_labels) - 0.38)
    ax_b.set_xticks(gx_b)
    ax_b.set_xticklabels(b_labels, fontsize=12.5, color="#222222")
    ax_b.text(0.0, 1.12, "(b) Concurrent requests (tok/s)", transform=ax_b.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def render_fig15_dflash2_verify(out_path: str):
    with open(os.path.join(RES_DIR, "exploratory_lab_results.json")) as f:
        el = json.load(f)

    t3_rows = el["track3_sm120_trtllm_fp8_dedup"]["rows"]
    r_bf16 = _find_t3(t3_rows, 16, "bf16_p32_ident")
    r_fp8 = _find_t3(t3_rows, 16, "fp8_p64_ident")
    r_dedup = _find_t3(t3_rows, 16, "fp8_p64_dedup")

    labels = ["BF16", "FP8", "FP8 + shared"]
    scratch_mib = [float(r_bf16["kv_pool_mib_10layers"]),
                   float(r_fp8["kv_pool_mib_10layers"]),
                   float(r_dedup["kv_pool_mib_10layers"])]
    lat_us = [float(r_bf16["p50_us"]), float(r_fp8["p50_us"]), float(r_dedup["p50_us"])]

    fig = plt.figure(figsize=(12.0, 4.2), dpi=200)

    ax_div = fig.add_axes([0.505, 0.12, 0.002, 0.76])
    ax_div.axvline(0.5, color=DIVIDER_COLOR, linewidth=1.2)
    ax_div.axis("off")

    ax_a = fig.add_axes([0.085, 0.17, 0.38, 0.59])
    ax_b = fig.add_axes([0.575, 0.17, 0.38, 0.59])

    styles = [
        (GRAY_TOP, GRAY_BOT, GRAY_EDGE, GRAY_TXT),
        (PURP_TOP, PURP_BOT, PURP_EDGE, PURP_TXT),
        (RED_TOP, RED_BOT, RED_EDGE, RED_TXT),
    ]

    style_vaxis(ax_a, y_max=6000, y_ticks=[0, 2000, 4000, 6000])
    gx = np.arange(len(labels), dtype=float)
    bw = 0.46
    for i, val in enumerate(scratch_mib):
        ct, cb, ce, ctxt = styles[i]
        draw_vbar(ax_a, gx[i], val, bw, 6000, ct, cb, ce)
        ax_a.text(gx[i], val + 145, f"{round(val):,}", ha="center", va="bottom",
                  fontsize=13.2, fontweight="bold", color=ctxt)
    ax_a.set_xlim(-0.58, len(labels) - 0.42)
    ax_a.set_xticks(gx)
    ax_a.set_xticklabels(labels, fontsize=13.0, color="#222222")
    ax_a.text(0.0, 1.12, "(a) Verify scratch · bs = 16 (MiB)", transform=ax_a.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    style_vaxis(ax_b, y_max=435, y_ticks=[0, 100, 200, 300, 400])
    for i, val in enumerate(lat_us):
        ct, cb, ce, ctxt = styles[i]
        draw_vbar(ax_b, gx[i], val, bw, 435, ct, cb, ce)
        ax_b.text(gx[i], val + 11, f"{round(val):,}", ha="center", va="bottom",
                  fontsize=13.2, fontweight="bold", color=ctxt)
    ax_b.set_xlim(-0.58, len(labels) - 0.42)
    ax_b.set_xticks(gx)
    ax_b.set_xticklabels(labels, fontsize=13.0, color="#222222")
    ax_b.text(0.0, 1.12, "(b) Verify kernel · bs = 16 (μs)", transform=ax_b.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def render_fig11_matrix_single(src_11_path: str, out_path: str):
    """Strip top-left 'Approx.' tag from rev 28 11.png and center the legend."""
    im = np.array(Image.open(src_11_path).convert("RGB"))
    # Legend strip is at y=58..122, x=550..2105; 'Approx.' is at x=240..435
    leg_crop = im[58:122, 550:2105, :].copy()
    im[58:122, 235:2115, :] = 255  # clear entire top header band to pure white
    # Center leg_crop (width 1555) over heatmap grid (x=247..2040, center=1143)
    new_x0 = 1143 - (leg_crop.shape[1] // 2)
    im[58:122, new_x0:new_x0 + leg_crop.shape[1], :] = leg_crop
    Image.fromarray(im).save(out_path)


def render_fig12_tp2_single(out_path: str):
    """Render 2-curve rev 28 Fig 12 (2x 5090 TP=2 vs 1x 5090 MFlashKV, 2400 x 1148 px)."""
    with open(os.path.join(RES_DIR, "unified_efficiency_results.json")) as f:
        eff = json.load(f)
    with open(os.path.join(RES_DIR, "tp2_5090_pure_hbm.json")) as f:
        tp2 = json.load(f)

    ap_32k = [r for r in eff["unified_approx_8g"]["w2_32k_concurrency"] if r.get("status") == "OK"]
    ap_ctx = [r for r in eff["unified_approx_8g"]["w3_bs1_ctx"] if r.get("status") == "OK"]
    tp2_32k = [r for r in tp2["w2_32k_concurrency"] if r.get("status") == "OK"]
    tp2_ctx = [r for r in tp2["w3_bs1_ctx"] if r.get("status") == "OK"]

    # Exact rev 28 12.png dimensions: 2400 x 1148 px -> 12.0 x 5.74 in at 200 dpi
    fig = plt.figure(figsize=(12.0, 5.74), dpi=200)

    # Top minimalist 2-item legend matching rev 28 12.png
    ax_leg = fig.add_axes([0.0, 0.865, 1.0, 0.10])
    ax_leg.set_xlim(0, 12.0)
    ax_leg.set_ylim(0, 1.0)
    ax_leg.axis("off")

    c_tp2 = "#4A5A75"
    c_mf = "#EB3049"

    # Swatch 1: --□-- 2x 5090 · TP = 2
    ax_leg.plot([3.05, 3.65], [0.48, 0.48], color=c_tp2, linestyle=(0, (3.2, 2.4)), linewidth=2.4)
    ax_leg.plot([3.35], [0.48], marker="s", markersize=7.8, markerfacecolor="#FFFFFF",
                markeredgecolor=c_tp2, markeredgewidth=2.0)
    ax_leg.text(3.84, 0.48, "2× 5090 · TP = 2", fontsize=14.2, fontweight="bold",
                va="center", ha="left", color="#111111")

    # Swatch 2: ——○—— 1x 5090 · MFlashKV
    ax_leg.plot([6.50, 7.10], [0.48, 0.48], color=c_mf, linestyle="-", linewidth=2.6)
    ax_leg.plot([6.80], [0.48], marker="o", markersize=8.2, markerfacecolor="#FFFFFF",
                markeredgecolor=c_mf, markeredgewidth=2.2)
    ax_leg.text(7.29, 0.48, "1× 5090 · MFlashKV", fontsize=14.2, fontweight="bold",
                va="center", ha="left", color="#111111")

    ax_a = fig.add_axes([0.095, 0.14, 0.365, 0.59])
    ax_b = fig.add_axes([0.605, 0.14, 0.345, 0.59])

    # ==================== (a) 32K context ====================
    style_vaxis(ax_a, y_max=2320, y_ticks=[0, 500, 1000, 1500, 2000])
    xtp = [r["bs"] for r in tp2_32k]
    ytp = [r["tps_per_gpu"] for r in tp2_32k]
    xmf = [r["bs"] for r in ap_32k]
    ymf = [r["total_tps"] for r in ap_32k]

    ax_a.plot(xtp, ytp, color=c_tp2, linestyle=(0, (3.4, 2.4)), linewidth=2.3,
              marker="s", markersize=6.8, markerfacecolor="#FFFFFF",
              markeredgecolor=c_tp2, markeredgewidth=1.8, zorder=4)
    ax_a.plot(xmf, ymf, color=c_mf, linestyle="-", linewidth=2.6,
              marker="o", markersize=7.2, markerfacecolor="#FFFFFF",
              markeredgecolor=c_mf, markeredgewidth=2.0, zorder=5)

    peak_mf = max(ap_32k, key=lambda r: r["total_tps"])
    peak_tp = max(tp2_32k, key=lambda r: r["tps_per_gpu"])
    ax_a.text(peak_mf["bs"], peak_mf["total_tps"] + 70, f"{round(peak_mf['total_tps']):,}",
              ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=c_mf)
    ax_a.text(peak_tp["bs"] - 2.0, peak_tp["tps_per_gpu"] + 70, f"{round(peak_tp['tps_per_gpu']):,}",
              ha="center", va="bottom", fontsize=13.5, fontweight="bold", color=c_tp2)
    ax_a.text(xmf[-1] + 2.2, ymf[-1], f"{round(ymf[-1]):,}",
              ha="left", va="center", fontsize=13.5, fontweight="bold", color=c_mf)

    ax_a.set_xlim(0, 82)
    ax_a.set_xticks([1, 16, 32, 48, 64, 80])
    ax_a.set_xticklabels(["1", "16", "32", "48", "64", "80"], fontsize=13.0, color="#333333")
    ax_a.set_xlabel("Concurrent requests", fontsize=14.2, fontweight="bold", labelpad=14, color="#111111")
    ax_a.set_ylabel("tok/s/GPU", fontsize=14.2, fontweight="bold", labelpad=12, color="#111111")
    ax_a.text(0.0, 1.08, "(a) 32K context", transform=ax_a.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    # ==================== (b) Single request (log2 x-axis matching rev 28 12.png!) ====================
    style_vaxis(ax_b, y_max=172, y_ticks=[0, 40, 80, 120, 160])
    xtpc = [np.log2(r["seq_len"] / 1024.0) for r in tp2_ctx if r["seq_len"] >= 16384]
    ytpc = [r["tps_per_gpu"] for r in tp2_ctx if r["seq_len"] >= 16384]
    xmfc = [np.log2(r["seq_len"] / 1024.0) for r in ap_ctx if r["seq_len"] >= 16384]
    ymfc = [r["single_user_tps"] for r in ap_ctx if r["seq_len"] >= 16384]

    ax_b.plot(xtpc, ytpc, color=c_tp2, linestyle=(0, (3.4, 2.4)), linewidth=2.3,
              marker="s", markersize=6.8, markerfacecolor="#FFFFFF",
              markeredgecolor=c_tp2, markeredgewidth=1.8, zorder=4)
    ax_b.plot(xmfc, ymfc, color=c_mf, linestyle="-", linewidth=2.6,
              marker="o", markersize=7.2, markerfacecolor="#FFFFFF",
              markeredgecolor=c_mf, markeredgewidth=2.0, zorder=5)

    ax_b.text(xmfc[-1] + 0.16, ymfc[-1], f"{ymfc[-1]:.1f}",
              ha="left", va="center", fontsize=13.5, fontweight="bold", color=c_mf)
    ax_b.text(xtpc[-1] + 0.16, ytpc[-1], f"{ytpc[-1]:.1f}",
              ha="left", va="center", fontsize=13.5, fontweight="bold", color=c_tp2)

    ax_b.set_xlim(3.85, 10.15)
    ax_b.set_xticks([4.0, 6.0, 8.0, 10.0])
    ax_b.set_xticklabels(["16K", "64K", "256K", "1M"], fontsize=13.0, color="#333333")
    ax_b.set_xlabel("Context length", fontsize=14.2, fontweight="bold", labelpad=14, color="#111111")
    ax_b.set_ylabel("tok/s/GPU", fontsize=14.2, fontweight="bold", labelpad=12, color="#111111")
    ax_b.text(0.0, 1.08, "(b) Single request", transform=ax_b.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


def render_fig_dram_ablation(out_path: str):
    """Render minimalist rev-28 DRAM L2 cache budget ablation figure (2400 x 1148 px)."""
    with open(os.path.join(RES_DIR, "dram_budget_ablation.json")) as f:
        ab = json.load(f)

    by_key = {r["cell_key"]: r for r in ab["records"]}
    budgets_suffix = ["0", "1", "2", "4", "8"]
    wb_rows = [by_key[f"wB_32768x32_d{d}_m3"] for d in budgets_suffix]
    wa_rows = [by_key[f"wA_32768x64_d{d}_m3"] for d in budgets_suffix]

    x_pos = np.arange(len(budgets_suffix), dtype=float)
    x_labels = [f"{int(round(r['dram_kv_gib']))}" for r in wb_rows]

    yb_tps = [float(r["total_tps"]) for r in wb_rows]
    yb_mb = [float(r["mb_per_step"]) for r in wb_rows]
    ya_tps = [float(r["total_tps"]) for r in wa_rows]
    ya_mb = [float(r["mb_per_step"]) for r in wa_rows]

    wb_kv_gb = float(ab["workload_b_32kx32"]["live_kv_gb"])
    wa_kv_gb = float(ab["workload_a_32kx64"]["live_kv_gb"])
    lbl_b = f"32K × 32 · {wb_kv_gb:.1f} GB"
    lbl_a = f"32K × 64 · {wa_kv_gb:.1f} GB"

    fig = plt.figure(figsize=(12.0, 5.74), dpi=200)

    ax_leg = fig.add_axes([0.0, 0.865, 1.0, 0.10])
    ax_leg.set_xlim(0, 12.0)
    ax_leg.set_ylim(0, 1.0)
    ax_leg.axis("off")

    c_b = PURP_TOP  # #7852DD
    c_a = RED_TOP   # #EB3049

    # Swatch 1: ——○—— 32K × 32 · 10.7 GB
    ax_leg.plot([3.00, 3.60], [0.48, 0.48], color=c_b, linestyle="-", linewidth=2.6)
    ax_leg.plot([3.30], [0.48], marker="o", markersize=8.2, markerfacecolor="#FFFFFF",
                markeredgecolor=c_b, markeredgewidth=2.2)
    ax_leg.text(3.79, 0.48, lbl_b, fontsize=14.2, fontweight="bold",
                va="center", ha="left", color="#111111")

    # Swatch 2: ——□—— 32K × 64 · 21.5 GB
    ax_leg.plot([6.55, 7.15], [0.48, 0.48], color=c_a, linestyle="-", linewidth=2.6)
    ax_leg.plot([6.85], [0.48], marker="s", markersize=7.8, markerfacecolor="#FFFFFF",
                markeredgecolor=c_a, markeredgewidth=2.0)
    ax_leg.text(7.34, 0.48, lbl_a, fontsize=14.2, fontweight="bold",
                va="center", ha="left", color="#111111")

    ax_a = fig.add_axes([0.095, 0.14, 0.365, 0.59])
    ax_b = fig.add_axes([0.605, 0.14, 0.345, 0.59])

    # ==================== (a) Decode throughput ====================
    style_vaxis(ax_a, y_max=2180, y_ticks=[0, 500, 1000, 1500, 2000])
    ax_a.plot(x_pos, yb_tps, color=c_b, linestyle="-", linewidth=2.6,
              marker="o", markersize=7.4, markerfacecolor="#FFFFFF",
              markeredgecolor=c_b, markeredgewidth=2.1, zorder=5)
    ax_a.plot(x_pos, ya_tps, color=c_a, linestyle="-", linewidth=2.6,
              marker="s", markersize=7.0, markerfacecolor="#FFFFFF",
              markeredgecolor=c_a, markeredgewidth=2.0, zorder=4)

    ax_a.text(x_pos[0], yb_tps[0] + 68, f"{round(yb_tps[0]):,}", ha="center", va="bottom",
              fontsize=13.2, fontweight="bold", color=PURP_TXT)
    ax_a.text(x_pos[-1], yb_tps[-1] + 68, f"{round(yb_tps[-1]):,}", ha="center", va="bottom",
              fontsize=13.2, fontweight="bold", color=PURP_TXT)
    ax_a.text(x_pos[0], ya_tps[0] - 72, f"{round(ya_tps[0]):,}", ha="center", va="top",
              fontsize=13.2, fontweight="bold", color=RED_TXT)
    ax_a.text(x_pos[-1] + 0.16, ya_tps[-1], f"{round(ya_tps[-1]):,}", ha="left", va="center",
              fontsize=13.2, fontweight="bold", color=RED_TXT)

    ax_a.set_xlim(-0.45, 4.72)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(x_labels, fontsize=13.0, color="#333333")
    ax_a.set_xlabel("DRAM L2 cache budget (GiB)", fontsize=14.2, fontweight="bold", labelpad=14, color="#111111")
    ax_a.set_ylabel("tok/s", fontsize=14.2, fontweight="bold", labelpad=12, color="#111111")
    ax_a.text(0.0, 1.08, "(a) Decode throughput", transform=ax_a.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    # ==================== (b) SSD read traffic ====================
    style_vaxis(ax_b, y_max=168, y_ticks=[0, 40, 80, 120, 160])
    ax_b.plot(x_pos, ya_mb, color=c_a, linestyle="-", linewidth=2.6,
              marker="s", markersize=7.0, markerfacecolor="#FFFFFF",
              markeredgecolor=c_a, markeredgewidth=2.0, zorder=7, clip_on=False)
    ax_b.plot(x_pos, yb_mb, color=c_b, linestyle="-", linewidth=2.6,
              marker="o", markersize=7.4, markerfacecolor="#FFFFFF",
              markeredgecolor=c_b, markeredgewidth=2.1, zorder=8, clip_on=False)

    ax_b.text(x_pos[0], ya_mb[0] + 5.5, f"{ya_mb[0]:.1f}", ha="center", va="bottom",
              fontsize=13.2, fontweight="bold", color=RED_TXT)
    ax_b.text(x_pos[-1] + 0.16, ya_mb[-1], f"{ya_mb[-1]:.1f}", ha="left", va="center",
              fontsize=13.2, fontweight="bold", color=RED_TXT)
    ax_b.text(x_pos[0], yb_mb[0] + 5.5, f"{yb_mb[0]:.1f}", ha="center", va="bottom",
              fontsize=13.2, fontweight="bold", color=PURP_TXT)
    ax_b.text(x_pos[-1] + 0.16, yb_mb[-1] + 4.0, f"{yb_mb[-1]:.1f}", ha="left", va="center",
              fontsize=13.2, fontweight="bold", color=PURP_TXT)

    ax_b.set_xlim(-0.45, 4.72)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(x_labels, fontsize=13.0, color="#333333")
    ax_b.set_xlabel("DRAM L2 cache budget (GiB)", fontsize=14.2, fontweight="bold", labelpad=14, color="#111111")
    ax_b.set_ylabel("MB / step", fontsize=14.2, fontweight="bold", labelpad=12, color="#111111")
    ax_b.text(0.0, 1.08, "(b) SSD read traffic", transform=ax_b.transAxes,
              fontsize=15.8, fontweight="bold", ha="left", va="bottom", color="#111111")

    fig.savefig(out_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "dram_ablation"], default="all")
    args = ap.parse_args()
    p_ab = os.path.join(FIG_DIR, "feishu_dram_ablation.png")
    if args.only == "dram_ablation":
        render_fig_dram_ablation(p_ab)
        print("Rendered:", p_ab)
    else:
        p0 = os.path.join(FIG_DIR, "feishu_00_hero.png")
        p11 = os.path.join(FIG_DIR, "feishu_11_matrix_single.png")
        p12 = os.path.join(FIG_DIR, "feishu_12_tp2_single.png")
        p14 = os.path.join(FIG_DIR, "feishu_14_dflash2_decode.png")
        p15 = os.path.join(FIG_DIR, "feishu_15_dflash2_verify.png")
        render_fig00_hero(p0)
        render_fig11_matrix_single(os.path.join(FIG_DIR, "feishu_rev28", "11.png"), p11)
        render_fig12_tp2_single(p12)
        render_fig14_dflash2_decode(p14)
        render_fig15_dflash2_verify(p15)
        render_fig_dram_ablation(p_ab)
        print("Rendered:", p0, p11, p12, p14, p15, p_ab)
