#!/usr/bin/env python3
"""Publication-grade figure suite for the Unified MFlashKV / TriFlashKV Engine.

Generates all three unified figures at 300 dpi:
  1. figures/fig_unified_arch_overview.png
  2. figures/fig_unified_context_concurrency_matrix.png
  3. figures/fig_unified_tp2_per_gpu_efficiency.png

Usage:
  python3 scripts/plot_unified_results.py --arch       # Render architecture overview only
  python3 scripts/plot_unified_results.py --results    # Render matrix + efficiency from JSONs
  python3 scripts/plot_unified_results.py --all        # Render all available figures
"""

import argparse
import json
import math
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(REPO_ROOT, "figures")
RES_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# House Typography & Color Palette
# ---------------------------------------------------------------------------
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
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.7,
    "ytick.labelsize": 8.7,
    "savefig.dpi": 300,
})

C_HBM = "#D97706"         # Amber (1x 5090 Pure HBM)
C_TP2 = "#475569"         # Slate Gray (2x 5090 TP=2 Pure HBM per-GPU)
C_EXACT = "#1D4ED8"       # Cobalt Blue (Unified --exact, 24 GiB DRAM)
C_EXACT_4G = "#0284C7"    # Sky Blue (Unified --exact, 4 GiB DRAM)
C_APPROX = "#059669"      # Emerald Green (Unified --approx, 24 GiB DRAM)
C_APPROX_4G = "#0D9488"   # Deep Teal (Unified --approx, 4 GiB DRAM)
C_OOM = "#DC2626"         # Crimson (OOM)
C_OOM_DARK = "#7F1D1D"    # Dark Red (Unified OOM boundary)
C_OOM_BG = "#FEE2E2"      # Light Rose (OOM matrix background)
C_GRID = "#E5E7EB"
C_LEFT_BG = "#FFFDF7"
C_RIGHT_BG = "#F4F8FF"

HELVETICA_TTC = "/System/Library/Fonts/Helvetica.ttc"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    idx = 1 if bold else 0
    if os.path.exists(HELVETICA_TTC):
        try:
            return ImageFont.truetype(HELVETICA_TTC, size=size, index=idx)
        except Exception:
            pass
    fallbacks = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold else
        ["/System/Library/Fonts/Supplemental/Arial.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for fp in fallbacks:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Figure 1: Unified Architecture Overview (PIL 300 dpi)
# ---------------------------------------------------------------------------
def _draw_round_box(draw, box, fill, outline, radius=18, width=3):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_header_box(
    draw, box, title, lines, fill, outline,
    header_fill=None, title_font=None, body_font=None,
    radius=16, header_h=54, line_step=36, title_color="#111827", body_color="#1F2937",
):
    x0, y0, x1, y1 = box
    _draw_round_box(draw, box, fill=fill, outline=outline, radius=radius, width=3)
    if header_fill:
        draw.rounded_rectangle(
            (x0, y0, x1, y0 + header_h + 10),
            radius=radius, fill=header_fill, outline=outline, width=3,
        )
        draw.rectangle(
            (x0 + 3, y0 + header_h - 6, x1 - 3, y0 + header_h + 12),
            fill=fill,
        )
        draw.line([(x0, y0 + header_h), (x1, y0 + header_h)], fill=outline, width=2)
    else:
        draw.line([(x0 + 18, y0 + header_h), (x1 - 18, y0 + header_h)], fill=outline, width=2)

    draw.text((x0 + 22, y0 + 13), title, font=title_font, fill=title_color)
    curr_y = y0 + header_h + 16
    for line in lines:
        draw.text((x0 + 24, curr_y), line, font=body_font, fill=body_color)
        curr_y += line_step


def _draw_cylinder(draw, box, fill, outline, title, lines, title_font, body_font):
    x0, y0, x1, y1 = box
    ell_h = 44
    draw.rectangle((x0, y0 + ell_h // 2, x1, y1 - ell_h // 2), fill=fill)
    draw.pieslice((x0, y1 - ell_h, x1, y1), 0, 180, fill=fill, outline=outline, width=3)
    draw.line([(x0, y0 + ell_h // 2), (x0, y1 - ell_h // 2)], fill=outline, width=3)
    draw.line([(x1, y0 + ell_h // 2), (x1, y1 - ell_h // 2)], fill=outline, width=3)
    draw.ellipse((x0, y0, x1, y0 + ell_h), fill=fill, outline=outline, width=3)

    cx = (x0 + x1) // 2
    draw.text((cx, y0 + ell_h + 24), title, font=title_font, fill="#111827", anchor="mm")
    curr_y = y0 + ell_h + 66
    for line in lines:
        draw.text((cx, curr_y), line, font=body_font, fill="#4B5563", anchor="mm")
        curr_y += 34


def _draw_arrow(draw, pts, color="#2F3742", width=5, head_len=18, head_w=10, bidir=False):
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=color, width=width)

    def _head(p_from, p_to):
        dx = p_to[0] - p_from[0]
        dy = p_to[1] - p_from[1]
        norm = math.hypot(dx, dy)
        if norm == 0:
            return
        ux, uy = dx / norm, dy / norm
        px, py = -uy, ux
        base_x = p_to[0] - ux * head_len
        base_y = p_to[1] - uy * head_len
        p1 = (int(base_x + px * head_w), int(base_y + py * head_w))
        p2 = (int(base_x - px * head_w), int(base_y - py * head_w))
        draw.polygon([p_to, p1, p2], fill=color)

    _head(pts[-2], pts[-1])
    if bidir:
        _head(pts[1], pts[0])


def _draw_pill_label(draw, center, text, font, color="#1F2937", bg="#FFFFFF", outline="#CBD5E1"):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    px, py = 12, 6
    cx, cy = center
    rect = (cx - tw // 2 - px, cy - th // 2 - py, cx + tw // 2 + px, cy + th // 2 + py)
    draw.rounded_rectangle(rect, radius=10, fill=bg, outline=outline, width=2)
    draw.text((cx, cy), text, font=font, fill=color, anchor="mm")


def make_arch_overview(out_path: str | None = None):
    if out_path is None:
        out_path = os.path.join(FIG_DIR, "fig_unified_arch_overview.png")

    W, H = 3600, 2020
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_h1 = _load_font(46, bold=True)
    f_sub = _load_font(26, bold=False)
    f_zone = _load_font(29, bold=True)
    f_box_t = _load_font(26, bold=True)
    f_body = _load_font(22, bold=False)
    f_small = _load_font(21, bold=True)
    f_pill = _load_font(19, bold=True)
    f_badge = _load_font(21, bold=True)

    # Palette matching house draw.io + cobalt/emerald/amber accents
    C_STROKE = "#2F3742"
    C_CONT_FILL = "#F4F6F9"
    C_CONT_BORDER = "#4B5563"
    C_EXACT_FILL = "#EFF6FF"
    C_EXACT_CAP = "#DBEAFE"
    C_EXACT_BORDER = "#1D4ED8"
    C_APPROX_FILL = "#ECFDF5"
    C_APPROX_CAP = "#D1FAE5"
    C_APPROX_BORDER = "#059669"
    C_MTP_FILL = "#F5E8C6"
    C_MTP_BORDER = "#B58900"
    C_GR_READ_FILL = "#FFCC99"
    C_GR_READ_BORDER = "#B86B28"
    C_GR_WRITE_FILL = "#DCE8EA"
    C_GR_WRITE_BORDER = "#5B7A8C"
    C_QSA_FILL = "#E8EFDF"
    C_QSA_BORDER = "#5E7A4A"
    C_VOCAB_FILL = "#E1D5E7"
    C_VOCAB_CAP = "#EFE7F4"
    C_VOCAB_BORDER = "#826192"

    # Top Title Banner
    draw.text(
        (56, 34),
        "Qwen4-35B-A3B Unified 8.00 GiB MFlashKV Engine (QSA KV + 20.48 GB N-gram on SSD)",
        font=f_h1, fill="#111827",
    )
    draw.text(
        (56, 94),
        "1× RTX 5090 HBM + 8.00 GiB Unified Host Cache Budget (−58% vs 20.48 GB Stock SGLang N-gram Table) + 1× Local PCIe 4.0 NVMe SSD",
        font=f_sub, fill="#4B5563",
    )

    # ==================== TOP LAYER: ONE UNIFIED ENGINE, ONE SWITCH ====================
    top_frame = (50, 152, 3550, 558)
    _draw_round_box(draw, top_frame, fill="#F8FAFC", outline="#64748B", radius=22, width=3)
    draw.text(
        (82, 174),
        "Single Algorithmic Switch on One 8.00 GiB Unified Engine (Bit-Exact N-gram in Both Modes, Zero Extra Threads)",
        font=f_zone, fill="#1E293B",
    )

    # Left Card: --approx (Near-Lossless)
    b_approx = (82, 224, 1755, 533)
    _draw_header_box(
        draw, b_approx,
        "Mode A: Near-Lossless (--approx  |  PROFILE_APPROX_FP8)",
        [
            "• Spill (route 3): shared m = 3 Lookahead Query Adapter at Layer L-3 selects Top-512 single-pass",
            "• Spill: δ = 0.35 residency tie-breaking (d_page_table >= 0), zero Layer L re-scoring",
            "• KV-resident (route 1/2): Layer-L native selection with δ = 0, no Lookahead",
            "• QSA KV (7.50 GiB DRAM + 2.60 GiB HBM): Direct-UVA 50.6 GB/s when KV-resident, NVMe spill up to 8.39M toks",
            "• N-gram (0.50 GiB 4-way cache + 20.48 GB SSD): 100% bit-exact FP8 E4M3 -> BF16 (diff = 0.0)",
        ],
        fill=C_APPROX_FILL, outline=C_APPROX_BORDER, header_fill=C_APPROX_CAP,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=36,
        title_color="#065F46",
    )
    _draw_pill_label(draw, (1565, 250), "δ = 0.35 ON SPILL", f_badge, color="#FFFFFF", bg=C_APPROX_BORDER, outline=C_APPROX_BORDER)

    # Right Card: --exact (Strictly Lossless)
    b_exact = (1845, 224, 3518, 533)
    _draw_header_box(
        draw, b_exact,
        "Mode B: Strictly Lossless (--exact  |  PROFILE_EXACT)",
        [
            "• SelectionMode = SEL_EXACT_TWOPASS: SAME 8.00 GiB engine + SAME m = 3 Lookahead Adapter",
            "• Spill: Layer L-3 speculative prefetch fills d_spec_hbm (16,384 slots/bank) behind GDN+MoE",
            "• Adds ONE switch: Layer L native exact QSA Indexer (δ = 0.0, zero weight/LoRA edits)",
            "• Synchronous delta corrective fetch on rare L-3 misses (gpu_bypass when in HBM + DRAM)",
            "• QSA shadow parity: trtllm_out_max_abs_diff = 0.0; N-gram runtime parity (prefill + CG decode): diff = 0.0",
        ],
        fill=C_EXACT_FILL, outline=C_EXACT_BORDER, header_fill=C_EXACT_CAP,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=36,
        title_color="#1E3A8A",
    )
    _draw_pill_label(draw, (3365, 250), "δ = 0.0 BIT-EXACT", f_badge, color="#FFFFFF", bg=C_EXACT_BORDER, outline=C_EXACT_BORDER)

    # ==================== BOTTOM 3 ZONES: UNIFIED 8.00 GiB INFRASTRUCTURE ====================
    # Generous inter-zone corridors: gap(Z1,Z2)=175px, gap(Z2,Z3)=210px
    z1 = (50, 645, 1095, 1955)
    z2 = (1270, 645, 2320, 1955)
    z3 = (2530, 645, 3550, 1955)

    _draw_round_box(draw, z1, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=22, width=3)
    _draw_round_box(draw, z2, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=22, width=3)
    _draw_round_box(draw, z3, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=22, width=3)

    draw.text((80, 672), "Zone 1: Dual-Stream Full CUDA Graph (s_main + s_uva)", font=f_zone, fill=C_STROKE)
    draw.text((1300, 672), "Zone 2: HBM + 8.00 GiB Host Cache (−58%)", font=f_zone, fill=C_STROKE)
    draw.text((2560, 672), "Zone 3: Shared 8-Ring NVMe Pool (NUMA-0)", font=f_zone, fill=C_STROKE)

    # --- Zone 1 Boxes ---
    b_z1_1 = (80, 735, 1065, 1055)
    _draw_header_box(
        draw, b_z1_1,
        "1. N-gram Lookup & QSA Classify  (s_main)",
        [
            "• N-gram (decode n <= 2048): check 16 MiB GPU d_tags (4-way mix32)",
            "  - Hit: Direct-UVA 128B FP8 -> BF16; Miss: append NgramDoorbell",
            "• QSA (L-3 m=3 / L gate): lookup 32-bit exclusive d_page_table",
            "  - Split HBM hits / DRAM hits (L2 Touch Bitmap) / NVMe misses",
        ],
        fill=C_VOCAB_FILL, outline=C_VOCAB_BORDER, header_fill=C_VOCAB_CAP,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    b_z1_2 = (80, 1105, 1065, 1365)
    _draw_header_box(
        draw, b_z1_2,
        "2. 256-CTA Direct-UVA Gather  (s_uva  ||  s_main)",
        [
            "• Waits ev_classified; overlaps PCIe DMA behind NVMe IO",
            "• Vectorized uint4 copy from 7.50 GiB QSA DRAM Pool (50.6 GB/s)",
            "• KV-resident cells (32K×32, 1M×1): zero QSA SSD IO",
            "• Records ev_uva_done before final FlashInfer/TRTLLM pack",
        ],
        fill=C_EXACT_FILL, outline=C_EXACT_BORDER, header_fill=C_EXACT_CAP,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    b_z1_3 = (80, 1415, 1065, 1665)
    _draw_header_box(
        draw, b_z1_3,
        "3. Shared Doorbell & Tag/PtDelta Patch  (s_main)",
        [
            "• Zero-Doorbell Bypass when QSA & N-gram misses == 0",
            "• On miss: rings UnifiedLayerDoorbell / NgramDoorbell (1.14 μs RTT)",
            "• Patches 8B PtDelta (QSA) & tag_deltas + casts miss_fp8_out",
        ],
        fill=C_MTP_FILL, outline=C_MTP_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    b_z1_4 = (80, 1715, 1065, 1925)
    _draw_header_box(
        draw, b_z1_4,
        "4. Gather / Pack & Decode Tail Append  (s_main)",
        [
            "• Merge HBM + d_spec_hbm (L-3 staged) + Direct-UVA + Staging",
            "• Push 4 KiB FP8 flush_data every 4 tokens; Prefill uses fast D2H",
        ],
        fill=C_QSA_FILL, outline=C_QSA_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    _draw_arrow(draw, [(572, 1055), (572, 1105)], color=C_STROKE, width=4)
    _draw_arrow(draw, [(572, 1365), (572, 1415)], color=C_STROKE, width=4)
    _draw_arrow(draw, [(572, 1665), (572, 1715)], color=C_STROKE, width=4)

    # --- Zone 2 Boxes ---
    b_z2_1 = (1300, 735, 2290, 1070)
    _draw_header_box(
        draw, b_z2_1,
        "Tier-0: GPU HBM (2.60 GiB QSA + 16 MiB N-gram Tags)",
        [
            "• 680,960 QSA FP8 slots (2.60 GiB) + 16 MiB uint32_t[4M] d_tags",
            "• Exclusive invariant: Disjoint HBM / DRAM (promote -> dram_remove)",
            "• d_spec_hbm (128 MiB) shared for L-3 staging; d_spec_slot/h_spec_staging --exact only",
            "• 2.60 + 7.50 = 10.10 GiB keeps KV-resident cells (e.g., 32K×32, 1M×1) off disk",
        ],
        fill=C_QSA_FILL, outline=C_QSA_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    b_z2_2 = (1300, 1125, 2290, 1455)
    _draw_header_box(
        draw, b_z2_2,
        "Unified Poller & Auto RouteTier (Zero Extra Threads)",
        [
            "• Single MFlashUnifiedEngine poller serves QSA + NgramDoorbell",
            "• ROUTE_IDLE (0): suspends 8 io_uring workers (usleep during prefill)",
            "• ROUTE_HBM_ONLY (1) / ROUTE_DIRECT_UVA (2, KV-resident, 0 QSA SSD IO)",
            "• ROUTE_TRITIER_SPILL (3): overflow/spill up to 8.39M toks (85.9 GB) via NVMe",
        ],
        fill=C_VOCAB_FILL, outline=C_VOCAB_BORDER, header_fill=C_VOCAB_CAP,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    b_z2_3 = (1300, 1510, 2290, 1925)
    _draw_header_box(
        draw, b_z2_3,
        "Tier-1: Unified 8.00 GiB NUMA-0 Pinned DRAM (−58% vs Stock)",
        [
            "• 0.50 GiB (512 MiB) N-gram 4-Way 128B Row Cache (4.19M slots):",
            "  - 1,048,576 sets × 4 ways, 2-bit CLOCK + step-pin, Direct-UVA",
            "• 7.50 GiB Exclusive QSA KV Warm Pool (4 KiB FP8, 2-bit CLOCK + 2Q)",
            "  - GPU L2 Touch Bitmap flushed only on miss via atomicExch",
            "• 8.00 GiB Host cache budget vs Stock SGLang 20.48 GB (19.07 GiB) table",
        ],
        fill=C_GR_WRITE_FILL, outline=C_GR_WRITE_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    _draw_arrow(draw, [(1795, 1070), (1795, 1125)], color=C_STROKE, width=4, bidir=True)
    _draw_arrow(draw, [(1795, 1455), (1795, 1510)], color=C_GR_WRITE_BORDER, width=4, bidir=True)

    # --- Zone 3 Boxes (clean right corridor x=3415..3525 for DMA Read) ---
    b_z3_1 = (2560, 735, 3518, 1135)
    _draw_header_box(
        draw, b_z3_1,
        "Shared 8-Ring O_DIRECT io_uring Scheduler",
        [
            "• 8 NUMA-0 workers (SQPOLL | FIXED_BUF | FIXED_FILE, idle=200ms)",
            "• Fixed buffers on h_staging, h_spec_staging & 8 MiB h_ngram_staging",
            "• N-gram: deduplicates 4 KiB sectors (row_id >> 5) in parallel batches",
            "• QSA: Span Coalescing 16K–64K (max_gap_p1 = 0, p2 = 1)",
            "• Multi-ring 64K read hits 2,514 MB/s (2.13× single-ring 4K)",
        ],
        fill=C_GR_READ_FILL, outline=C_GR_READ_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    b_z3_2 = (2560, 1195, 3375, 1530)
    _draw_header_box(
        draw, b_z3_2,
        "Contiguous LBA + 512 KiB Deferred Flush",
        [
            "• QSA O(1) LBA map (mflash_u_lba_to_logical_base, 0 reverse tables)",
            "• N-gram read-only FP8 backing (O_RDONLY | O_DIRECT, 128B/row)",
            "• QSA decode append coalesced into 512 KiB sequential batches",
            "• Deferred flush reaches 3,748 MB/s (7.02× 4K FUA)",
        ],
        fill=C_GR_WRITE_FILL, outline=C_GR_WRITE_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=38,
    )

    b_z3_3 = (2575, 1600, 3500, 1925)
    _draw_cylinder(
        draw, b_z3_3, fill=C_MTP_FILL, outline=C_MTP_BORDER,
        title="Storage Backing: Local PCIe 4.0 NVMe SSD (/dev/nvme0n1)",
        lines=[
            "20.480 GB N-gram FP8 (/nvme_tmp/ple_table/qwen4_ngram_fp8.bin)",
            "+ Contiguous 4 KiB FP8 QSA KV Store (measured up to 8.39M toks / 85.9 GB)",
            "Bit-exact backing store -> HBM/DRAM evicts at zero writeback cost",
        ],
        title_font=f_box_t, body_font=f_small,
    )

    # Zone 3 internal arrows
    _draw_arrow(draw, [(3455, 1135), (3455, 1600)], color="#B45309", width=5, bidir=True)
    _draw_pill_label(draw, (3455, 1365), "DMA Read", f_pill, color="#B45309")
    _draw_arrow(draw, [(2970, 1530), (2970, 1600)], color="#0F766E", width=5)

    # ==================== ROUTING ARROWS BETWEEN TOP & ZONES ====================
    _draw_arrow(draw, [(572, 533), (572, 645)], color=C_APPROX_BORDER, width=5)
    _draw_pill_label(draw, (572, 592), "--approx: L-3 Single-Pass on Spill (δ=0.35)", f_pill, color=C_APPROX_BORDER)

    _draw_arrow(draw, [(1530, 533), (1530, 645)], color=C_APPROX_BORDER, width=4)
    _draw_pill_label(draw, (1530, 592), "No Layer-L Re-Scoring on Spill", f_pill, color=C_APPROX_BORDER)

    _draw_arrow(draw, [(2070, 533), (2070, 645)], color=C_EXACT_BORDER, width=4)
    _draw_pill_label(draw, (2070, 592), "--exact: Adds Layer-L Gate (δ=0.0)", f_pill, color=C_EXACT_BORDER)

    _draw_arrow(draw, [(2960, 533), (2960, 645)], color=C_EXACT_BORDER, width=4)
    _draw_pill_label(draw, (2960, 592), "Delta Corrective NVMe Read", f_pill, color=C_EXACT_BORDER)

    # ==================== INTER-ZONE HORIZONTAL ARROWS ====================
    # Zone 1 <-> Zone 2 (gap x = 1095..1270, center = 1182)
    _draw_arrow(draw, [(1065, 900), (1300, 900)], color=C_QSA_BORDER, width=5, bidir=True)
    _draw_pill_label(draw, (1182, 900), "HBM + Tags", f_pill, color=C_QSA_BORDER)

    _draw_arrow(draw, [(1300, 1235), (1065, 1235)], color=C_EXACT_BORDER, width=5)
    _draw_pill_label(draw, (1182, 1235), "Direct-UVA", f_pill, color=C_EXACT_BORDER)

    _draw_arrow(draw, [(1065, 1540), (1300, 1540)], color=C_MTP_BORDER, width=5, bidir=True)
    _draw_pill_label(draw, (1182, 1540), "Doorbell/Tags", f_pill, color=C_MTP_BORDER)

    _draw_arrow(draw, [(1300, 1785), (1065, 1785)], color=C_GR_WRITE_BORDER, width=5)
    _draw_pill_label(draw, (1182, 1785), "8G Cache Pool", f_pill, color=C_GR_WRITE_BORDER)

    # Zone 2 <-> Zone 3 (gap x = 2320..2530, disjoint vertical channels x=2375, 2425, 2475)
    _draw_arrow(draw, [(2290, 1290), (2375, 1290), (2375, 910), (2560, 910)], color="#B45309", width=5)
    _draw_pill_label(draw, (2375, 1100), "Batch IO", f_pill, color="#B45309")

    _draw_arrow(draw, [(2560, 1020), (2475, 1020), (2475, 1640), (2290, 1640)], color="#0F766E", width=5)
    _draw_pill_label(draw, (2475, 1550), "DMA Fill", f_pill, color="#0F766E")

    _draw_arrow(draw, [(2290, 1785), (2425, 1785), (2425, 1360), (2560, 1360)], color=C_GR_WRITE_BORDER, width=5)
    _draw_pill_label(draw, (2425, 1430), "512K Flush", f_pill, color=C_GR_WRITE_BORDER)

    img.save(out_path, dpi=(300, 300))
    print(f"Saved: {out_path} ({img.size[0]}x{img.size[1]})")


# ---------------------------------------------------------------------------
# Helpers for Result JSON Loading
# ---------------------------------------------------------------------------
def _ok_rows(rows):
    return [r for r in rows if r.get("status", "OK") == "OK"]


def _ctx_label(seq_len: int) -> str:
    if seq_len >= 1000000:
        return "1M"
    return f"{seq_len // 1024}K"


def _extract_matrix_map(raw: dict, mode_key: str) -> dict[tuple[int, int], dict]:
    """Return {(ctx, bs): rec} supporting either top-level mode dicts or flat 'cells'."""
    out = {}
    if mode_key in raw and isinstance(raw[mode_key], dict):
        items = raw[mode_key].values()
    elif "cells" in raw and isinstance(raw["cells"], dict):
        prefix = "exact_" if "exact" in mode_key else "approx_"
        items = [v for k, v in raw["cells"].items() if k.startswith(prefix) or v.get("profile_key") == mode_key]
    else:
        items = []

    for r in items:
        ctx = int(r.get("seq_len", r.get("ctx", 0)))
        bs = int(r.get("bs", 0))
        if ctx > 0 and bs > 0:
            # Normalize 1048576 / 1048064 to canonical column
            canon_ctx = 1048064 if ctx >= 1048000 else ctx
            out[(canon_ctx, bs)] = r
    return out


def _compute_oom_boundary(ok_grid: np.ndarray) -> tuple[list[float], list[float]]:
    """Compute stepped upper-right OOM boundary over a 7x7 (row=bs, col=ctx) boolean grid."""
    n_rows, n_cols = ok_grid.shape
    max_row_per_col = []
    for j in range(n_cols):
        valid_rows = [i for i in range(n_rows) if ok_grid[i, j]]
        max_row_per_col.append(max(valid_rows) if valid_rows else -1)

    bx, by = [], []
    # Trace staircase from left column to right column
    prev_y = max_row_per_col[0] + 0.5
    bx.append(-0.5)
    by.append(prev_y)
    for j in range(n_cols):
        cur_y = max_row_per_col[j] + 0.5
        if cur_y != prev_y:
            bx.append(j - 0.5)
            by.append(cur_y)
        bx.append(j + 0.5)
        by.append(cur_y)
        prev_y = cur_y
    return bx, by


# ---------------------------------------------------------------------------
# Figure 2: Combined 2-Panel Context × Concurrency Matrix
# ---------------------------------------------------------------------------
def make_matrix_figure(matrix_json_path: str | None = None, out_path: str | None = None):
    if matrix_json_path is None:
        matrix_json_path = os.path.join(RES_DIR, "unified_matrix_results.json")
    if out_path is None:
        out_path = os.path.join(FIG_DIR, "fig_unified_context_concurrency_matrix.png")

    with open(matrix_json_path, "r") as f:
        raw = json.load(f)

    if "dram_gib" not in raw or abs(float(raw["dram_gib"]) - 8.0) > 1e-9:
        raise ValueError(f"matrix JSON dram_gib={raw.get('dram_gib')} but figure labels assume 8.00 GiB")

    exact_map = _extract_matrix_map(raw, "unified_exact")
    approx_map = _extract_matrix_map(raw, "unified_approx")

    ctx_list = [16384, 32768, 65536, 131072, 262144, 524288, 1048064]
    ctx_labels = ["16K", "32K", "64K", "128K", "256K", "512K", "1M"]
    for _mode_name, _cmap in (("unified_exact", exact_map), ("unified_approx", approx_map)):
        if not _cmap:
            raise ValueError(f"matrix JSON has no cells for {_mode_name}")
        for (_c, _b), _r in _cmap.items():
            if _r.get("status") not in ("OK", "CUDA_OOM"):
                raise ValueError(f"{_mode_name}: cell {_c}x{_b} has non-OOM failure status={_r.get('status')!r}")
    has_bs96 = True
    bs_list = [1, 2, 4, 8, 16, 32, 64, 96]
    n_rows, n_cols = len(bs_list), len(ctx_list)

    def build_grid(cell_map, mode_name):
        mat = np.full((n_rows, n_cols), np.nan)
        ok_mask = np.zeros((n_rows, n_cols), dtype=bool)
        kv_gb_grid = np.zeros((n_rows, n_cols), dtype=float)
        for j, c in enumerate(ctx_list):
            # smallest bs in this column (incl. off-grid probes like 1M x 10) with a measured CUDA_OOM
            oom_bs = [b for (cc, b), r in cell_map.items()
                      if cc == c and r.get("status") == "CUDA_OOM" and "inferred_from_smaller_oom" not in r]
            first_oom = min(oom_bs) if oom_bs else None
            for i, b in enumerate(bs_list):
                rec = cell_map.get((c, b))
                kv_gb_grid[i, j] = (b * c * 10240.0) / 1e9
                if rec is None:
                    if first_oom is None or b <= first_oom:
                        raise ValueError(f"{mode_name}: cell {c}x{b} missing and not implied by a smaller-bs CUDA_OOM")
                    continue  # implied OOM (painted as OOM)
                status = rec.get("status")
                if status == "OK":
                    mat[i, j] = float(rec["total_tps"])
                    ok_mask[i, j] = True
                    if "qsa_kv_gb" in rec:
                        kv_gb_grid[i, j] = float(rec["qsa_kv_gb"])
                elif status != "CUDA_OOM":
                    raise ValueError(f"{mode_name}: cell {c}x{b} has non-OOM failure status={status!r}")
        return mat, ok_mask, kv_gb_grid

    mat_ex, ok_ex, kv_ex = build_grid(exact_map, "unified_exact")
    mat_ap, ok_ap, kv_ap = build_grid(approx_map, "unified_approx")

    all_vals = np.concatenate([mat_ex[~np.isnan(mat_ex)], mat_ap[~np.isnan(mat_ap)]])
    vmax = max(1600.0, float(np.ceil(np.max(all_vals) / 500.0) * 500.0)) if len(all_vals) else 3500.0

    fig_h = 6.55 if has_bs96 else 6.05
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, fig_h))
    fig.subplots_adjust(top=0.77, bottom=0.11, left=0.055, right=0.905, wspace=0.14)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color=C_OOM_BG)

    panels = [
        (ax_l, mat_ex, ok_ex, kv_ex, "(a) Unified Engine: Strictly Lossless (--exact, FP8, δ = 0.0)"),
        (ax_r, mat_ap, ok_ap, kv_ap, "(b) Unified Engine: Near-Lossless (--approx, FP8, m = 3, δ = 0.35 on spill)"),
    ]

    # Pure HBM feasibility boundary on [16K..1M] x [1..64/96] (seq * bs <= 248,320)
    hbm_bx = [-0.5, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5]
    hbm_by = [3.5, 3.5, 2.5, 2.5, 1.5, 1.5, 0.5, 0.5, -0.5]

    im_ref = None
    for idx_p, (ax, mat, ok_mask, kv_grid, title) in enumerate(panels):
        im = ax.imshow(mat, origin="lower", cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        im_ref = im

        for i in range(n_rows):
            for j in range(n_cols):
                val = mat[i, j]
                kv_gb = kv_grid[i, j]
                kv_str = f"{kv_gb:.1f}G" if kv_gb >= 1.0 else f"{kv_gb:.2f}G"
                if not np.isnan(val):
                    txt_col = "#FFFFFF" if val >= 0.52 * vmax else "#0F172A"
                    sub_col = "#E2E8F0" if val >= 0.52 * vmax else "#475569"
                    ax.text(j, i + 0.11, f"{int(round(val)):,}", ha="center", va="center",
                            fontsize=8.5, fontweight="bold", color=txt_col, zorder=5)
                    ax.text(j, i - 0.23, kv_str, ha="center", va="center",
                            fontsize=6.6, color=sub_col, zorder=5)
                else:
                    ax.text(j, i + 0.08, "OOM", ha="center", va="center",
                            fontsize=8.0, fontweight="bold", color=C_OOM, zorder=5)
                    ax.text(j, i - 0.22, kv_str, ha="center", va="center",
                            fontsize=6.4, color="#991B1B", alpha=0.8, zorder=5)

        # White cell grid
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)

        # Pure HBM red dashed staircase
        ax.plot(hbm_bx, hbm_by, color=C_OOM, linestyle="--", linewidth=2.2, zorder=6)

        # Dark-red Unified OOM boundary
        oom_bx, oom_by = _compute_oom_boundary(ok_mask)
        ax.plot(oom_bx, oom_by, color=C_OOM_DARK, linestyle="-", linewidth=2.6, clip_on=False, zorder=7)

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(ctx_labels)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([str(b) for b in bs_list])
        ax.set_xlabel("Context Length")
        if idx_p == 0:
            ax.set_ylabel("Concurrent Requests (Batch Size)")
        ax.set_title(title, loc="left", pad=12)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    # Speedup & capacity callout banner (including any extra probed 1M cells like bs=10/12)
    best_speedup = 0.0
    best_cell = None
    for i, b in enumerate(bs_list):
        for j, c in enumerate(ctx_list):
            if ok_ex[i, j] and ok_ap[i, j] and mat_ex[i, j] > 0:
                sp = mat_ap[i, j] / mat_ex[i, j]
                if sp > best_speedup:
                    best_speedup = sp
                    best_cell = (i, j, b, ctx_labels[j], mat_ex[i, j], mat_ap[i, j])

    def _max_kv_in_map(cell_map):
        vals = [
            float(r.get("qsa_kv_gb", (r["bs"] * r["seq_len"] * 10240.0) / 1e9))
            for r in cell_map.values() if r.get("status") == "OK"
        ]
        return max(vals) if vals else 0.0

    max_ap_kv = _max_kv_in_map(approx_map)
    max_ex_kv = _max_kv_in_map(exact_map)
    ok_ap_cnt = int(np.sum(ok_ap))
    ok_ex_cnt = int(np.sum(ok_ex))
    total_cells = n_rows * n_cols

    callout_parts = [
        "8.00 GiB Host Cache Budget (−58% vs 20.48 GB Stock N-gram Table)",
        f"Served cells: {ok_ap_cnt}/{total_cells} (--approx) vs {ok_ex_cnt}/{total_cells} (--exact)",
    ]
    if max_ap_kv > 0.0 or max_ex_kv > 0.0:
        callout_parts.append(f"Max Live KV: {max_ap_kv:.1f} GB (--approx) / {max_ex_kv:.1f} GB (--exact)")
    if best_cell is not None and best_speedup > 1.05:
        _, _, bb, bc, vex, vap = best_cell
        callout_parts.append(f"Peak --approx Speedup: {best_speedup:.2f}× @ {bc}×{bb} ({int(round(vap)):,} vs {int(round(vex)):,} tok/s)")
    fig.text(
        0.48, 0.882, "   |   ".join(callout_parts),
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.0),
    )

    # Shared colorbar
    cbar_ax = fig.add_axes([0.920, 0.11, 0.016, 0.66])
    cbar = fig.colorbar(im_ref, cax=cbar_ax)
    cbar.set_label("Total Decode Throughput (tok/s)", fontsize=9.4)
    cbar.ax.tick_params(labelsize=8.4)

    # Shared top legend
    handles = [
        Line2D([0], [0], color=C_OOM, linestyle="--", linewidth=2.2, label="1× 5090 Pure HBM Limit (248,320 Tokens)"),
        Line2D([0], [0], color=C_OOM_DARK, linestyle="-", linewidth=2.4, label="1× 5090 Unified Engine OOM Boundary"),
        Patch(facecolor=C_OOM_BG, edgecolor=C_OOM_DARK, linewidth=0.8, label="CUDA OOM (measured, or implied above first OOM; live KV GB shown)"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.48, 0.968),
        ncol=len(handles), frameon=False, fontsize=8.8, columnspacing=1.6,
    )

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.20, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: Combined 2-Panel Per-GPU Efficiency vs TP=2 Pure HBM
# ---------------------------------------------------------------------------
def make_efficiency_figure(eff_json_path: str | None = None, out_path: str | None = None):
    if eff_json_path is None:
        eff_json_path = os.path.join(RES_DIR, "unified_efficiency_results.json")
    if out_path is None:
        out_path = os.path.join(FIG_DIR, "fig_unified_tp2_per_gpu_efficiency.png")

    with open(eff_json_path, "r") as f:
        eff = json.load(f)
    if "dram_gib" not in eff or abs(float(eff["dram_gib"]) - 8.0) > 1e-9:
        raise ValueError(f"efficiency JSON dram_gib={eff.get('dram_gib')} but figure labels assume 8.00 GiB")
    for _k in ("unified_exact_8g", "unified_approx_8g"):
        for _bench in ("w2_32k_concurrency", "w3_bs1_ctx"):
            for _r in eff.get(_k, {}).get(_bench, []):
                if _r.get("status") not in ("OK", "CUDA_OOM"):
                    raise ValueError(f"{_k}/{_bench} bs={_r.get('bs')} ctx={_r.get('seq_len')} has non-OOM failure status={_r.get('status')!r}")
    with open(os.path.join(RES_DIR, "fullcard_1m_sglang.json"), "r") as f:
        fullcard = json.load(f)
    with open(os.path.join(RES_DIR, "tp2_5090_pure_hbm.json"), "r") as f:
        tp2 = json.load(f)

    hbm_32k = _ok_rows(fullcard["hbm"]["w2_32k_concurrency"])
    hbm_ctx = _ok_rows(fullcard["hbm"]["w3_bs1_ctx"])
    tp2_32k = _ok_rows(tp2["w2_32k_concurrency"])
    tp2_ctx = _ok_rows(tp2["w3_bs1_ctx"])

    def _get_series(keys, bench: str):
        for k in keys:
            rows = _ok_rows(eff.get(k, {}).get(bench, []))
            if rows:
                return rows
        return []

    def _get_oom_bs(keys, bench: str):
        for k in keys:
            for r in eff.get(k, {}).get(bench, []):
                if r.get("status") == "CUDA_OOM":
                    return r.get("bs")
        return None

    ex_32k = _get_series(["unified_exact_8g"], "w2_32k_concurrency")
    ap_32k = _get_series(["unified_approx_8g"], "w2_32k_concurrency")
    ex_oom_bs = _get_oom_bs(["unified_exact_8g"], "w2_32k_concurrency")
    ap_oom_bs = _get_oom_bs(["unified_approx_8g"], "w2_32k_concurrency")

    ex_ctx = _get_series(["unified_exact_8g"], "w3_bs1_ctx")
    ap_ctx = _get_series(["unified_approx_8g"], "w3_bs1_ctx")
    if not (ex_32k and ap_32k and ex_ctx and ap_ctx):
        raise ValueError("efficiency JSON missing unified_exact_8g / unified_approx_8g series")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.55))
    fig.subplots_adjust(top=0.71, bottom=0.13, left=0.062, right=0.975, wspace=0.20)

    handles = [
        Line2D([0], [0], color=C_HBM, marker="o", markersize=5.0, linewidth=2.1, label="1× 5090 Pure HBM (20.48 GB Host N-gram)"),
        Line2D([0], [0], color=C_TP2, linestyle="--", marker="s", markersize=4.4, linewidth=1.9, label="2× 5090 TP=2 Pure HBM (Per-GPU, 20.48 GB Host)"),
        Line2D([0], [0], color=C_EXACT, marker="D", markersize=4.8, linewidth=2.5, label="1× 5090 8 GiB Unified --exact (δ=0.0, −58% host cache)"),
        Line2D([0], [0], color=C_APPROX, marker="^", markersize=5.4, linewidth=2.6, label="1× 5090 8 GiB Unified --approx (δ=0.35 on spill, −58% host cache)"),
        Line2D([0], [0], color=C_OOM, marker="X", markersize=7.2, linestyle="None", label="OOM / Capacity Cutoff"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.515, 0.995),
        ncol=3, frameon=False, fontsize=8.3, handlelength=2.1, columnspacing=1.2,
    )

    def _despine(ax):
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_color("#4B5563")
        ax.spines["top"].set_linewidth(0.8)

    # ==================== Panel (a): 32K Concurrency Sweep ====================
    _despine(ax_l)
    max_bs = max(
        [r["bs"] for r in tp2_32k] + [r["bs"] for r in ex_32k] + [r["bs"] for r in ap_32k] + [72]
    )
    if ex_oom_bs:
        max_bs = max(max_bs, int(ex_oom_bs))
    if ap_oom_bs:
        max_bs = max(max_bs, int(ap_oom_bs))
    xlim_l = (0, max(84, max_bs + 8))
    all_y_l = (
        [r["tps_per_gpu"] for r in tp2_32k]
        + [r["total_tps"] for r in ex_32k]
        + [r["total_tps"] for r in ap_32k]
    )
    ylim_l = (0, max(2400.0, float(np.ceil(max(all_y_l) / 400.0) * 400.0) + 380.0))

    cutoff_bs = 248320.0 / 32768.0
    ax_l.set_xlim(*xlim_l)
    ax_l.set_ylim(*ylim_l)
    ax_l.axvspan(0, cutoff_bs, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_l.axvspan(cutoff_bs, xlim_l[1], color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_l.axvline(cutoff_bs, color=C_OOM, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
    ax_l.text(cutoff_bs + 1.0, ylim_l[1] * 0.94, "1× 32 GB HBM\nLimit (bs=7)",
              fontsize=7.6, color=C_OOM, fontweight="bold", va="top", ha="left", zorder=6)

    # 1x Pure HBM
    xh = [r["bs"] for r in hbm_32k]
    yh = [r["total_tps"] for r in hbm_32k]
    ax_l.plot(xh, yh, color=C_HBM, marker="o", markersize=4.5, linewidth=2.1, zorder=4)
    ax_l.plot([xh[-1], 8.0], [yh[-1], yh[-1]], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.8, zorder=3)
    ax_l.scatter([8.0], [yh[-1]], marker="X", s=78, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.7, zorder=7)

    # 2x TP=2 Pure HBM (per-GPU)
    xtp = [r["bs"] for r in tp2_32k]
    ytp = [r["tps_per_gpu"] for r in tp2_32k]
    ax_l.plot(xtp, ytp, color=C_TP2, linestyle="--", marker="s", markersize=4.2, linewidth=1.9, zorder=4)
    ax_l.plot([xtp[-1], 80.0], [ytp[-1], ytp[-1]], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.8, zorder=3)
    ax_l.scatter([80.0], [ytp[-1]], marker="X", s=78, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.7, zorder=7)
    ax_l.text(80.0, ytp[-1] - ylim_l[1] * 0.045, "TP=2 capacity\ncutoff (bs=80)",
              fontsize=7.2, color=C_OOM, fontweight="bold", ha="center", va="top", zorder=8)

    # Unified --exact (0 GiB Host DRAM, pure 2-tier)
    if ex_32k:
        ax_l.plot([r["bs"] for r in ex_32k], [r["total_tps"] for r in ex_32k],
                  color=C_EXACT, marker="D", markersize=4.6, linewidth=2.4, zorder=6)
        if ex_oom_bs is not None:
            lx, ly = ex_32k[-1]["bs"], ex_32k[-1]["total_tps"]
            ax_l.plot([lx, ex_oom_bs], [ly, ly], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.8, zorder=3)
            ax_l.scatter([ex_oom_bs], [ly], marker="X", s=78, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.7, zorder=7)
            ax_l.text(ex_oom_bs, ly - ylim_l[1] * 0.04, f"OOM (bs={ex_oom_bs})",
                      fontsize=7.1, color=C_OOM, fontweight="bold", ha="center", va="top", zorder=8)
        peak_ex = max(ex_32k, key=lambda r: r["total_tps"])
        ax_l.annotate(
            f"--exact peak {int(round(peak_ex['total_tps'])):,} (bs={peak_ex['bs']})",
            xy=(peak_ex["bs"], peak_ex["total_tps"]),
            xytext=(36.0, ylim_l[1] * 0.89),
            fontsize=7.7, fontweight="bold", color=C_EXACT, ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color=C_EXACT, lw=0.95, shrinkB=3, relpos=(0.0, 0.5)), zorder=8,
        )

    # Unified --approx (0 GiB Host DRAM, pure 2-tier)
    if ap_32k:
        ax_l.plot([r["bs"] for r in ap_32k], [r["total_tps"] for r in ap_32k],
                  color=C_APPROX, marker="^", markersize=5.2, linewidth=2.6, zorder=7)
        if ap_oom_bs is not None:
            lx, ly = ap_32k[-1]["bs"], ap_32k[-1]["total_tps"]
            ax_l.plot([lx, ap_oom_bs], [ly, ly], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.8, zorder=3)
            ax_l.scatter([ap_oom_bs], [ly], marker="X", s=78, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.7, zorder=7)
            ax_l.text(ap_oom_bs, ly - ylim_l[1] * 0.04, f"OOM (bs={ap_oom_bs})",
                      fontsize=7.1, color=C_OOM, fontweight="bold", ha="center", va="top", zorder=8)
        peak_ap = max(ap_32k, key=lambda r: r["total_tps"])
        ax_l.annotate(
            f"--approx peak {int(round(peak_ap['total_tps'])):,} (bs={peak_ap['bs']})",
            xy=(peak_ap["bs"], peak_ap["total_tps"]),
            xytext=(36.0, ylim_l[1] * 0.83),
            fontsize=7.7, fontweight="bold", color=C_APPROX, ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color=C_APPROX, lw=0.95, shrinkB=3, relpos=(0.0, 0.5)), zorder=8,
        )

    # Direct --approx vs --exact speedup callout in the spill regime (bs=64)
    if ex_32k and ap_32k:
        ex_by_bs = {r["bs"]: r["total_tps"] for r in ex_32k}
        ap_by_bs = {r["bs"]: r["total_tps"] for r in ap_32k}
        sp_bs = 64 if (64 in ex_by_bs and 64 in ap_by_bs) else None
        if sp_bs is not None and ex_by_bs[sp_bs] > 0:
            y_lo, y_hi = ex_by_bs[sp_bs], ap_by_bs[sp_bs]
            gap = ylim_l[1] * 0.012
            ax_l.annotate("", xy=(sp_bs, y_hi - gap), xytext=(sp_bs, y_lo + gap),
                          arrowprops=dict(arrowstyle="<->", color="#065F46", lw=1.3), zorder=8)
            ax_l.text(sp_bs + 1.2, (y_lo + y_hi) / 2.0, f"{y_hi / y_lo:.2f}×",
                      fontsize=8.6, fontweight="bold", color="#065F46", ha="left", va="center", zorder=8)

    xticks_l = [1, 8, 16, 24, 32, 48, 64, 72]
    if max_bs >= 88:
        xticks_l.extend([80, 96] if max_bs >= 96 else [80, int(max_bs)])
    elif max_bs > 72:
        xticks_l.append(int(max_bs))
    ax_l.set_xticks(xticks_l)
    ax_l.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_l.set_xlabel("Concurrent Requests (32K Context)")
    ax_l.set_ylabel("Per-GPU Decode Throughput (tok/s / GPU)")

    ax_lt = ax_l.twiny()
    ax_lt.spines["right"].set_visible(False)
    ax_lt.spines["top"].set_color("#4B5563")
    ax_lt.spines["top"].set_linewidth(0.8)
    ax_lt.set_xlim(ax_l.get_xlim())
    top_t_l = [1, 16, 32, 48, 64, 80, 96] if max_bs >= 88 else [1, 16, 32, 48, 64, 72]
    ax_lt.set_xticks(top_t_l)
    ax_lt.set_xticklabels([f"{(b * 32768 * 10240) / 1e9:.2f}" for b in top_t_l], fontsize=7.9, color="#4B5563")
    ax_lt.set_xlabel("Live QSA KV Cache (GB, FP8)", fontsize=8.6, color="#4B5563", labelpad=4)
    ax_l.set_title("(a) 32K Context Concurrency Sweep (tok/s / GPU)", loc="left", pad=26)

    # ==================== Panel (b): bs=1 Single-Stream 16K-1M Sweep ====================
    _despine(ax_r)
    cutoff_k = 248320.0 / 1024.0
    all_y_r = (
        [r["single_user_tps"] for r in hbm_ctx]
        + [r["tps_per_gpu"] for r in tp2_ctx]
        + [r["single_user_tps"] for r in ex_ctx]
        + [r["single_user_tps"] for r in ap_ctx]
    )
    ylim_r = (0, max(200.0, float(np.ceil(max(all_y_r) / 25.0) * 25.0) + 20.0))

    ax_r.set_xlim(0, 1110)
    ax_r.set_ylim(*ylim_r)
    ax_r.axvspan(0, cutoff_k, color=C_LEFT_BG, alpha=0.85, zorder=0)
    ax_r.axvspan(cutoff_k, 1110, color=C_RIGHT_BG, alpha=0.85, zorder=0)
    ax_r.axvline(cutoff_k, color=C_OOM, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
    ax_r.text(cutoff_k + 18, ylim_r[1] * 0.12, "1× 32 GB HBM Limit\n(248,320 tok)",
              fontsize=7.6, color=C_OOM, fontweight="bold", va="bottom", ha="left", zorder=6)

    xhc = [r["seq_len"] / 1024.0 for r in hbm_ctx]
    yhc = [r["single_user_tps"] for r in hbm_ctx]
    ax_r.plot(xhc, yhc, color=C_HBM, marker="o", markersize=4.5, linewidth=2.1, zorder=4)
    ax_r.plot([xhc[-1], 256.0], [yhc[-1], yhc[-1]], color=C_OOM, linestyle=":", linewidth=1.2, alpha=0.8, zorder=3)
    ax_r.scatter([256.0], [yhc[-1]], marker="X", s=78, color=C_OOM, edgecolors="#FFFFFF", linewidths=0.7, zorder=7)

    xtpc = [r["seq_len"] / 1024.0 for r in tp2_ctx]
    ytpc = [r["tps_per_gpu"] for r in tp2_ctx]
    ax_r.plot(xtpc, ytpc, color=C_TP2, linestyle="--", marker="s", markersize=4.2, linewidth=1.9, zorder=4)

    if ex_ctx:
        ax_r.plot([r["seq_len"] / 1024.0 for r in ex_ctx], [r["single_user_tps"] for r in ex_ctx],
                  color=C_EXACT, marker="D", markersize=4.6, linewidth=2.4, zorder=6)

    if ap_ctx:
        ax_r.plot([r["seq_len"] / 1024.0 for r in ap_ctx], [r["single_user_tps"] for r in ap_ctx],
                  color=C_APPROX, marker="^", markersize=5.2, linewidth=2.6, zorder=7)

    # Clean non-overlapping labels at 1M (placed cleanly above top curve, below middle & bottom curves)
    if ap_ctx:
        yap = ap_ctx[-1]["single_user_tps"]
        xap = ap_ctx[-1]["seq_len"] / 1024.0
        ax_r.annotate(
            f"{yap:.1f} tok/s (--approx)",
            xy=(xap, yap), xytext=(xap - 10, yap + ylim_r[1] * 0.09),
            fontsize=7.9, fontweight="bold", color=C_APPROX, ha="right", va="bottom",
            arrowprops=dict(arrowstyle="->", color=C_APPROX, lw=0.95), zorder=8,
        )
    if ex_ctx:
        yex = ex_ctx[-1]["single_user_tps"]
        xex = ex_ctx[-1]["seq_len"] / 1024.0
        ax_r.text(
            xex - 8, yex - ylim_r[1] * 0.035,
            f"{yex:.1f} tok/s (--exact)",
            fontsize=7.9, fontweight="bold", color=C_EXACT, ha="right", va="top", zorder=8,
        )
    ax_r.text(
        xtpc[-1] - 8, ytpc[-1] - ylim_r[1] * 0.035,
        f"{ytpc[-1]:.1f} (2× 5090 TP=2/GPU)",
        fontsize=7.7, fontweight="bold", color=C_TP2, ha="right", va="top", zorder=8,
    )

    ax_r.set_xticks([16, 242.5, 512, 768, 1023.5])
    ax_r.set_xticklabels(["16K", "242.5K", "512K", "768K", "1M"])
    ax_r.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_r.set_xlabel("Context Length (Tokens, bs = 1)")
    ax_r.set_ylabel("Per-GPU Decode Throughput (tok/s / GPU)")

    ax_rt = ax_r.twiny()
    ax_rt.spines["right"].set_visible(False)
    ax_rt.spines["top"].set_color("#4B5563")
    ax_rt.spines["top"].set_linewidth(0.8)
    ax_rt.set_xlim(ax_r.get_xlim())
    _top_r = [16, 242.5, 512, 768, 1023.5]
    ax_rt.set_xticks(_top_r)
    ax_rt.set_xticklabels([f"{(k * 1024 * 10240) / 1e9:.2f}" for k in _top_r], fontsize=7.9, color="#4B5563")
    ax_rt.set_xlabel("Live QSA KV Cache (GB, FP8)", fontsize=8.6, color="#4B5563", labelpad=4)
    ax_r.set_title("(b) bs = 1 Single-Stream Context Sweep (16K → 1M)", loc="left", pad=26)

    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Render Unified Engine figures.")
    parser.add_argument("--arch", action="store_true", help="Render fig_unified_arch_overview.png")
    parser.add_argument("--results", action="store_true", help="Render matrix + efficiency figures from JSONs")
    parser.add_argument("--all", action="store_true", help="Render all available figures")
    args = parser.parse_args()

    do_arch = args.arch or args.all or (not args.arch and not args.results)
    do_res = args.results or args.all or (not args.arch and not args.results)

    if do_arch:
        make_arch_overview()
    if do_res:
        m_path = os.path.join(RES_DIR, "unified_matrix_results.json")
        e_path = os.path.join(RES_DIR, "unified_efficiency_results.json")
        if os.path.exists(m_path):
            make_matrix_figure(m_path)
        else:
            print(f"[skip] waiting for {m_path}", file=sys.stderr)
        if os.path.exists(e_path):
            make_efficiency_figure(e_path)
        else:
            print(f"[skip] waiting for {e_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
