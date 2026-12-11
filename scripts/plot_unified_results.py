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
# House Typography & Color Palette (aligned with plot_exact_lossless / arch)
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
        "Qwen4-35B-A3B Unified MFlashKV Engine (Pure 2-Tier: HBM + NVMe)",
        font=f_h1, fill="#111827",
    )
    draw.text(
        (56, 94),
        "1× RTX 5090 (2.35 GiB HBM, 2-bit CLOCK) + 1× Local NVMe SSD (4 KiB FP8)  |  Full Decode CUDA Graph  |  Shared m = 3 Lookahead",
        font=f_sub, fill="#4B5563",
    )

    # ==================== TOP LAYER: ONE SHARED ENGINE, ONE SWITCH ====================
    top_frame = (50, 152, 3550, 558)
    _draw_round_box(draw, top_frame, fill="#F8FAFC", outline="#64748B", radius=22, width=3)
    draw.text(
        (82, 174),
        "Shared Pure 2-Tier Engine (dram_gib = 0.0, Zero Host DRAM Offload) — Differing by ONE Mode Switch",
        font=f_zone, fill="#1E293B",
    )

    # Left Card: --approx (Near-Lossless)
    b_approx = (82, 224, 1755, 533)
    _draw_header_box(
        draw, b_approx,
        "Mode A: Near-Lossless (--approx  |  PROFILE_APPROX_FP8)",
        [
            "• SelectionMode = SEL_LOOKAHEAD_SINGLE: shared m = 3 Lookahead Query Adapter at Layer L-3",
            "• Directly selects Top-512 with δ = 0.35 HBM residency tie-breaking (d_page_table >= 0)",
            "• Dispatches 8-Ring io_uring NVMe reads asynchronously behind 3 GDN + MoE layers (~3 ms)",
            "• Zero Layer L re-scoring, zero Layer L sync disk wait (spec_hbm_slots_per_bank = 0)",
            "• Uniform 4 KiB FP8 (1:1 4 KiB Contiguous LBA) — beats v1 (1,166 tok/s) with zero quantization",
        ],
        fill=C_APPROX_FILL, outline=C_APPROX_BORDER, header_fill=C_APPROX_CAP,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=36,
        title_color="#065F46",
    )
    _draw_pill_label(draw, (1565, 250), "SINGLE-PASS δ = 0.35", f_badge, color="#FFFFFF", bg=C_APPROX_BORDER, outline=C_APPROX_BORDER)

    # Right Card: --exact (Strictly Lossless)
    b_exact = (1845, 224, 3518, 533)
    _draw_header_box(
        draw, b_exact,
        "Mode B: Strictly Lossless (--exact  |  PROFILE_EXACT)",
        [
            "• SelectionMode = SEL_EXACT_TWOPASS: SAME engine + SAME m = 3 Lookahead Adapter",
            "• Layer L-3 speculative prefetch (spec_bonus = 0.35) fills d_spec_hbm (16,384 slots/bank)",
            "• Adds ONE switch: Layer L native exact QSA Indexer (δ = 0.0, zero bias, zero weight edits)",
            "• Synchronous delta corrective NVMe fetch on rare L-3 misses (gpu_bypass when 100% HBM)",
            "• Bit-exact equivalence vs Pure HBM: trtllm_out_max_abs_diff = 0.0 across all layers/steps",
        ],
        fill=C_EXACT_FILL, outline=C_EXACT_BORDER, header_fill=C_EXACT_CAP,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=36,
        title_color="#1E3A8A",
    )
    _draw_pill_label(draw, (3365, 250), "δ = 0.0 BIT-EXACT", f_badge, color="#FFFFFF", bg=C_EXACT_BORDER, outline=C_EXACT_BORDER)

    # ==================== BOTTOM 3 ZONES: PURE 2-TIER INFRASTRUCTURE ====================
    # Generous inter-zone corridors: gap(Z1,Z2)=175px, gap(Z2,Z3)=210px
    z1 = (50, 645, 1095, 1955)
    z2 = (1270, 645, 2320, 1955)
    z3 = (2530, 645, 3550, 1955)

    _draw_round_box(draw, z1, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=22, width=3)
    _draw_round_box(draw, z2, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=22, width=3)
    _draw_round_box(draw, z3, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=22, width=3)

    draw.text((80, 672), "Zone 1: Full Decode CUDA Graph (s_main)", font=f_zone, fill=C_STROKE)
    draw.text((1300, 672), "Zone 2: Tier-0 HBM & Doorbell Control", font=f_zone, fill=C_STROKE)
    draw.text((2560, 672), "Zone 3: Tier-1 NVMe SSD Pool (NUMA-1)", font=f_zone, fill=C_STROKE)

    # --- Zone 1 Boxes ---
    b_z1_1 = (80, 740, 1065, 1075)
    _draw_header_box(
        draw, b_z1_1,
        "1. L-3 Lookahead & Classify  (s_main)",
        [
            "• Shared m = 3 Lookahead Adapter predicts Layer L Top-512",
            "• Lookup 32-bit d_page_table[10][max_blks] (HBM vs NVMe -1)",
            "• --approx applies δ = 0.35 residency bias; zero Layer L scan",
            "• --exact adds Layer L exact Indexer (δ = 0.0) after L-3 overlap",
            "• Overlaps 8-Ring NVMe IO behind 3 GDN + MoE layers (~3 ms)",
        ],
        fill=C_VOCAB_FILL, outline=C_VOCAB_BORDER, header_fill=C_VOCAB_CAP,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=40,
    )

    b_z1_2 = (80, 1140, 1065, 1485)
    _draw_header_box(
        draw, b_z1_2,
        "2. Mapped Doorbell & 8B PtDelta Patch  (s_main)",
        [
            "• Zero-Doorbell Bypass if miss == 0 && !host_pt_dirty (0 PCIe)",
            "• On miss: writes nvme_work_items, rings UnifiedLayerDoorbell",
            "• Polls host-mapped ready_seq (1.14 μs RTT, zero stream sync)",
            "• Applies deduplicated 8B PtDelta (evict/insert) to d_page_table",
            "• Fixed pinned bounce pointers allow static CUDA Graph capture",
        ],
        fill=C_MTP_FILL, outline=C_MTP_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=40,
    )

    b_z1_3 = (80, 1550, 1065, 1920)
    _draw_header_box(
        draw, b_z1_3,
        "3. Gather / Pack & Decode Tail Append  (s_main)",
        [
            "• Merges HBM + NVMe Staging (+ d_spec_hbm in --exact) + tail",
            "• Outputs contiguous BF16 directly to FlashInfer / TRTLLM attn",
            "• Every 4 new tokens push 4 KiB FP8 flush_data to Doorbell ring",
            "• --approx: zero Layer L disk wait; --exact: delta-exact δ = 0.0",
            "• Zero quantization error, zero LoRA overhead across all steps",
        ],
        fill=C_QSA_FILL, outline=C_QSA_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=40,
    )

    _draw_arrow(draw, [(572, 1075), (572, 1140)], color=C_STROKE, width=5)
    _draw_arrow(draw, [(572, 1485), (572, 1550)], color=C_STROKE, width=5)

    # --- Zone 2 Boxes ---
    b_z2_1 = (1300, 740, 2290, 1280)
    _draw_header_box(
        draw, b_z2_1,
        "Tier-0: GPU HBM Cache (2.35 GiB Reserve, 4 KiB FP8)",
        [
            "• Hot resident blocks managed by 2-bit CLOCK + 2Q (ac >= 2)",
            "• d_decode_free_pool (16,384/layer) for zero-alloc decode KV",
            "• 2-slot HBM Staging Arena receives DMA blocks from NVMe",
            "• d_spec_hbm (128 MiB) active ONLY in --exact (0 in --approx)",
            "• ROUTE_HBM_ONLY (<= 248K toks): 0.0 PCIe / CPU overhead",
            "• Pure HBM OOM boundary: bs=8 (32K) / 248K toks (bs=1)",
            "• 100% native 4 KiB FP8 (zero compression/dequant artifacts)",
        ],
        fill=C_QSA_FILL, outline=C_QSA_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=42,
    )

    b_z2_2 = (1300, 1365, 2290, 1920)
    _draw_header_box(
        draw, b_z2_2,
        "Mapped PCIe Doorbell & RouteTier Control (0 GiB Host Pool)",
        [
            "• ROUTE_IDLE (0): Suspends 8 io_uring workers during Prefill/idle",
            "• ROUTE_HBM_ONLY (1): Active KV fits Tier-0 HBM",
            "• ROUTE_TRITIER_SPILL (3, dram_gib=0.0): Pure 2-Tier HBM <-> NVMe",
            "• UnifiedLayerDoorbell[10] (4K-aligned, 1.14 μs RTT mailbox)",
            "• Fixed h_staging / h_spec_staging pinned bounce buffers ONLY",
            "• Zero Host DRAM KV pool -> zero cudaHostAlloc / kcompactd",
            "• Direct 1× RTX 5090 + 1× Local NVMe SSD hardware footprint",
        ],
        fill=C_VOCAB_FILL, outline=C_VOCAB_BORDER, header_fill=C_VOCAB_CAP,
        title_font=f_box_t, body_font=f_body, header_h=52, line_step=42,
    )

    _draw_arrow(draw, [(1795, 1280), (1795, 1365)], color=C_STROKE, width=5, bidir=True)

    # --- Zone 3 Boxes (clean right corridor x=3415..3525 for DMA Read) ---
    b_z3_1 = (2560, 740, 3518, 1115)
    _draw_header_box(
        draw, b_z3_1,
        "Tier-Aware 8-Ring io_uring Scheduler",
        [
            "• 8 NUMA-1 workers (SQPOLL | FIXED_BUF | FIXED_FILE)",
            "• IORING_REGISTER_BUFFERS on h_staging / h_spec_staging",
            "• Page-index sort + Span Coalescing (16K–64K merge):",
            "  - Phase 1 / L-3 (max_gap = 0), Phase 2 / Direct (max_gap = 1)",
            "• Multi-ring 64K read hits 2,514 MB/s (2.13× 1-ring 4K)",
            "• sq_thread_idle = 200 ms; MFLASH_CPU_BASE isolates cores",
        ],
        fill=C_GR_READ_FILL, outline=C_GR_READ_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=36,
    )

    b_z3_2 = (2560, 1180, 3375, 1525)
    _draw_header_box(
        draw, b_z3_2,
        "Contiguous LBA + 512 KiB Deferred Flush",
        [
            "• O(1) math mflash_u_lba_to_logical_base (no reverse table)",
            "• Uniform FMT_FP8_4K: 1:1 4 KiB block-to-sector LBA",
            "• Zero-alloc decode append queued behind active reads",
            "• Coalesces sequential appends into 512 KiB batches",
            "• Deferred flush reaches 3,748 MB/s (7.02× 4K FUA)",
        ],
        fill=C_GR_WRITE_FILL, outline=C_GR_WRITE_BORDER,
        title_font=f_box_t, body_font=f_body, header_h=50, line_step=36,
    )

    b_z3_3 = (2575, 1605, 3500, 1920)
    _draw_cylinder(
        draw, b_z3_3, fill=C_MTP_FILL, outline=C_MTP_BORDER,
        title="Tier-1: Local PCIe 4.0 NVMe SSD (O_DIRECT)",
        lines=[
            "/dev/nvme0n1  |  Contiguous 64B-Aligned FP8 Arena",
            "Full sequential baseline copy -> HBM evicts at zero writeback cost",
            "Scales 1× RTX 5090 to 1M tokens & high batch concurrency",
        ],
        title_font=f_box_t, body_font=f_small,
    )

    # Zone 3 internal arrows
    _draw_arrow(draw, [(3455, 1115), (3455, 1605)], color="#B45309", width=5, bidir=True)
    _draw_pill_label(draw, (3455, 1360), "DMA Read", f_pill, color="#B45309")
    _draw_arrow(draw, [(2970, 1525), (2970, 1605)], color="#0F766E", width=5)

    # ==================== ROUTING ARROWS BETWEEN TOP & ZONES ====================
    _draw_arrow(draw, [(572, 533), (572, 645)], color=C_APPROX_BORDER, width=5)
    _draw_pill_label(draw, (572, 592), "--approx: L-3 Single-Pass (δ=0.35)", f_pill, color=C_APPROX_BORDER)

    _draw_arrow(draw, [(1530, 533), (1530, 645)], color=C_APPROX_BORDER, width=4)
    _draw_pill_label(draw, (1530, 592), "0 Spec HBM / 0 Layer-L Wait", f_pill, color=C_APPROX_BORDER)

    _draw_arrow(draw, [(2070, 533), (2070, 645)], color=C_EXACT_BORDER, width=4)
    _draw_pill_label(draw, (2070, 592), "--exact: Adds Layer-L Gate (δ=0.0)", f_pill, color=C_EXACT_BORDER)

    _draw_arrow(draw, [(2960, 533), (2960, 645)], color=C_EXACT_BORDER, width=4)
    _draw_pill_label(draw, (2960, 592), "Delta Corrective NVMe Read", f_pill, color=C_EXACT_BORDER)

    # ==================== INTER-ZONE HORIZONTAL ARROWS ====================
    # Zone 1 <-> Zone 2 (gap x = 1095..1270, center = 1182)
    _draw_arrow(draw, [(1065, 910), (1300, 910)], color=C_QSA_BORDER, width=5, bidir=True)
    _draw_pill_label(draw, (1182, 910), "HBM Hits", f_pill, color=C_QSA_BORDER)

    _draw_arrow(draw, [(1300, 1210), (1065, 1210)], color=C_EXACT_BORDER, width=5)
    _draw_pill_label(draw, (1182, 1210), "Staging/Spec", f_pill, color=C_EXACT_BORDER)

    _draw_arrow(draw, [(1065, 1420), (1300, 1420)], color=C_MTP_BORDER, width=5, bidir=True)
    _draw_pill_label(draw, (1182, 1420), "Doorbell/Pt", f_pill, color=C_MTP_BORDER)

    _draw_arrow(draw, [(1065, 1740), (1300, 1740)], color=C_GR_WRITE_BORDER, width=5)
    _draw_pill_label(draw, (1182, 1740), "Tail Flush", f_pill, color=C_GR_WRITE_BORDER)

    # Zone 2 <-> Zone 3 (gap x = 2320..2530, disjoint vertical channels x=2375, 2425, 2475)
    _draw_arrow(draw, [(2290, 1460), (2375, 1460), (2375, 910), (2560, 910)], color="#B45309", width=5)
    _draw_pill_label(draw, (2375, 1180), "Batch IO", f_pill, color="#B45309")

    _draw_arrow(draw, [(2560, 1020), (2475, 1020), (2475, 1080), (2290, 1080)], color="#0F766E", width=5)
    _draw_pill_label(draw, (2475, 1050), "DMA Fill", f_pill, color="#0F766E")

    _draw_arrow(draw, [(2290, 1760), (2425, 1760), (2425, 1360), (2560, 1360)], color=C_GR_WRITE_BORDER, width=5)
    _draw_pill_label(draw, (2425, 1550), "512K Flush", f_pill, color=C_GR_WRITE_BORDER)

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

    exact_map = _extract_matrix_map(raw, "unified_exact")
    approx_map = _extract_matrix_map(raw, "unified_approx")

    ctx_list = [16384, 32768, 65536, 131072, 262144, 524288, 1048064]
    ctx_labels = ["16K", "32K", "64K", "128K", "256K", "512K", "1M"]
    bs_list = [1, 2, 4, 8, 16, 32, 64]

    def build_grid(cell_map):
        mat = np.full((7, 7), np.nan)
        ok_mask = np.zeros((7, 7), dtype=bool)
        kv_gb_grid = np.zeros((7, 7), dtype=float)
        for i, b in enumerate(bs_list):
            for j, c in enumerate(ctx_list):
                rec = cell_map.get((c, b))
                kv_gb_grid[i, j] = (b * c * 10240.0) / 1e9
                if rec and rec.get("status") == "OK":
                    mat[i, j] = float(rec["total_tps"])
                    ok_mask[i, j] = True
                    if "qsa_kv_gb" in rec:
                        kv_gb_grid[i, j] = float(rec["qsa_kv_gb"])
        return mat, ok_mask, kv_gb_grid

    mat_ex, ok_ex, kv_ex = build_grid(exact_map)
    mat_ap, ok_ap, kv_ap = build_grid(approx_map)

    all_vals = np.concatenate([mat_ex[~np.isnan(mat_ex)], mat_ap[~np.isnan(mat_ap)]])
    vmax = max(1600.0, float(np.ceil(np.max(all_vals) / 500.0) * 500.0)) if len(all_vals) else 3500.0

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 6.05))
    fig.subplots_adjust(top=0.77, bottom=0.11, left=0.055, right=0.905, wspace=0.14)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color=C_OOM_BG)

    panels = [
        (ax_l, mat_ex, ok_ex, kv_ex, "(a) Unified Engine: Strictly Lossless (--exact, FP8, δ = 0.0)"),
        (ax_r, mat_ap, ok_ap, kv_ap, "(b) Unified Engine: Near-Lossless (--approx, FP8, m = 3, δ = 0.35)"),
    ]

    # Pure HBM feasibility boundary on [16K..1M] x [1..64] (seq * bs <= 248,320)
    hbm_bx = [-0.5, 0.5, 0.5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5]
    hbm_by = [3.5, 3.5, 2.5, 2.5, 1.5, 1.5, 0.5, 0.5, -0.5]

    im_ref = None
    for idx_p, (ax, mat, ok_mask, kv_grid, title) in enumerate(panels):
        im = ax.imshow(mat, origin="lower", cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        im_ref = im

        for i in range(7):
            for j in range(7):
                val = mat[i, j]
                kv_gb = kv_grid[i, j]
                kv_str = f"{kv_gb:.1f}G" if kv_gb >= 1.0 else f"{kv_gb:.2f}G"
                if not np.isnan(val):
                    txt_col = "#FFFFFF" if val >= 0.52 * vmax else "#0F172A"
                    sub_col = "#E2E8F0" if val >= 0.52 * vmax else "#475569"
                    ax.text(j, i + 0.11, f"{int(round(val)):,}", ha="center", va="center",
                            fontsize=8.6, fontweight="bold", color=txt_col, zorder=5)
                    ax.text(j, i - 0.23, kv_str, ha="center", va="center",
                            fontsize=6.7, color=sub_col, zorder=5)
                else:
                    ax.text(j, i + 0.08, "OOM", ha="center", va="center",
                            fontsize=8.1, fontweight="bold", color=C_OOM, zorder=5)
                    ax.text(j, i - 0.22, kv_str, ha="center", va="center",
                            fontsize=6.5, color="#991B1B", alpha=0.8, zorder=5)

        # White cell grid
        ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.6)
        ax.tick_params(which="minor", bottom=False, left=False)

        # Pure HBM red dashed staircase
        ax.plot(hbm_bx, hbm_by, color=C_OOM, linestyle="--", linewidth=2.2, zorder=6)

        # Dark-red Unified OOM boundary
        oom_bx, oom_by = _compute_oom_boundary(ok_mask)
        ax.plot(oom_bx, oom_by, color=C_OOM_DARK, linestyle="-", linewidth=2.6, clip_on=False, zorder=7)

        ax.set_xticks(range(7))
        ax.set_xticklabels(ctx_labels)
        ax.set_yticks(range(7))
        ax.set_yticklabels([str(b) for b in bs_list])
        ax.set_xlabel("Context Length")
        if idx_p == 0:
            ax.set_ylabel("Concurrent Requests (Batch Size)")
        ax.set_title(title, loc="left", pad=12)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    # Speedup & capacity callout on Panel (b)
    # Find max speedup cell and max active KV cell dynamically
    best_speedup = 0.0
    best_cell = None
    for i, b in enumerate(bs_list):
        for j, c in enumerate(ctx_list):
            if ok_ex[i, j] and ok_ap[i, j] and mat_ex[i, j] > 0:
                sp = mat_ap[i, j] / mat_ex[i, j]
                if sp > best_speedup:
                    best_speedup = sp
                    best_cell = (i, j, b, ctx_labels[j], mat_ex[i, j], mat_ap[i, j])

    max_ap_kv = float(np.max(kv_ap[ok_ap])) if np.any(ok_ap) else 0.0
    max_ex_kv = float(np.max(kv_ex[ok_ex])) if np.any(ok_ex) else 0.0
    ok_ap_cnt = int(np.sum(ok_ap))
    ok_ex_cnt = int(np.sum(ok_ex))

    callout_parts = [f"Active Cells: {ok_ap_cnt}/49 (--approx) vs {ok_ex_cnt}/49 (--exact)"]
    if max_ap_kv > 0.0 or max_ex_kv > 0.0:
        callout_parts.append(f"Max Live KV: {max_ap_kv:.1f} GB (--approx) / {max_ex_kv:.1f} GB (--exact)")
    if best_cell is not None and best_speedup > 1.05:
        _, _, bb, bc, vex, vap = best_cell
        callout_parts.append(f"Peak --approx Speedup: {best_speedup:.2f}× @ {bc}×{bb} ({int(round(vap)):,} vs {int(round(vex)):,} tok/s)")
    fig.text(
        0.48, 0.882, "   |   ".join(callout_parts),
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.0),
    )

    # Shared colorbar
    cbar_ax = fig.add_axes([0.920, 0.11, 0.016, 0.66])
    cbar = fig.colorbar(im_ref, cax=cbar_ax)
    cbar.set_label("Total Decode Throughput (tok/s)", fontsize=9.4)
    cbar.ax.tick_params(labelsize=8.4)

    # Shared top legend
    handles = [
        Line2D([0], [0], color=C_OOM, linestyle="--", linewidth=2.2, label="1× 5090 Pure HBM Limit (248K Tokens)"),
        Line2D([0], [0], color=C_OOM_DARK, linestyle="-", linewidth=2.4, label="1× 5090 Unified Engine OOM Boundary"),
        Patch(facecolor=C_OOM_BG, edgecolor=C_OOM_DARK, linewidth=0.8, label="CUDA OOM Cell (Live KV GB shown)"),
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
                if r.get("status") != "OK":
                    return r.get("bs")
        return None

    ex_32k = _get_series(["unified_exact_0g", "unified_exact"], "w2_32k_concurrency")
    ap_32k = _get_series(["unified_approx_0g", "unified_approx"], "w2_32k_concurrency")
    ex_oom_bs = _get_oom_bs(["unified_exact_0g", "unified_exact"], "w2_32k_concurrency")
    ap_oom_bs = _get_oom_bs(["unified_approx_0g", "unified_approx"], "w2_32k_concurrency")

    ex_ctx = _get_series(["unified_exact_0g", "unified_exact"], "w3_bs1_ctx")
    ap_ctx = _get_series(["unified_approx_0g", "unified_approx"], "w3_bs1_ctx")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.55))
    fig.subplots_adjust(top=0.71, bottom=0.13, left=0.062, right=0.975, wspace=0.20)

    handles = [
        Line2D([0], [0], color=C_HBM, marker="o", markersize=5.0, linewidth=2.1, label="1× 5090 Pure HBM"),
        Line2D([0], [0], color=C_TP2, linestyle="--", marker="s", markersize=4.4, linewidth=1.9, label="2× 5090 TP=2 Pure HBM (Per-GPU)"),
        Line2D([0], [0], color=C_EXACT, marker="D", markersize=4.8, linewidth=2.5, label="1× 5090 Unified --exact (HBM+NVMe, δ=0.0)"),
        Line2D([0], [0], color=C_APPROX, marker="^", markersize=5.4, linewidth=2.6, label="1× 5090 Unified --approx (HBM+NVMe, δ=0.35)"),
        Line2D([0], [0], color=C_OOM, marker="X", markersize=7.2, linestyle="None", label="OOM Cutoff"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.515, 0.995),
        ncol=3, frameon=False, fontsize=8.5, handlelength=2.1, columnspacing=1.35,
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
    ylim_l = (0, max(2400.0, float(np.ceil(max(all_y_l) / 400.0) * 400.0) + 250.0))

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
    ax_l.text(80.0, ytp[-1] - ylim_l[1] * 0.045, "TP=2 OOM\n(bs=80)",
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
            f"Exact Peak {int(round(peak_ex['total_tps'])):,} (bs={peak_ex['bs']})",
            xy=(peak_ex["bs"], peak_ex["total_tps"]),
            xytext=(peak_ex["bs"] + 2.0, peak_ex["total_tps"] - ylim_l[1] * 0.08),
            fontsize=7.7, fontweight="bold", color=C_EXACT, ha="left", va="top",
            arrowprops=dict(arrowstyle="->", color=C_EXACT, lw=0.95), zorder=8,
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
            f"Approx Peak {int(round(peak_ap['total_tps'])):,} (bs={peak_ap['bs']})",
            xy=(peak_ap["bs"], peak_ap["total_tps"]),
            xytext=(max(16, peak_ap["bs"] - 8), peak_ap["total_tps"] + ylim_l[1] * 0.07),
            fontsize=7.8, fontweight="bold", color=C_APPROX, ha="left", va="bottom",
            arrowprops=dict(arrowstyle="->", color=C_APPROX, lw=0.95), zorder=8,
        )

    xticks_l = [1, 8, 16, 24, 32, 48, 64, 72]
    if max_bs > 72:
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
    top_t_l = [1, 16, 32, 48, 64, 72]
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
    ax_r.text(cutoff_k + 18, ylim_r[1] * 0.12, "1× 32 GB HBM\nLimit (248K)",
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

    ax_r.set_xticks([16, 248, 512, 768, 1024])
    ax_r.set_xticklabels(["16K", "248K", "512K", "768K", "1M"])
    ax_r.grid(True, linestyle="--", linewidth=0.55, color=C_GRID, alpha=0.9)
    ax_r.set_xlabel("Context Length (Tokens, bs = 1)")
    ax_r.set_ylabel("Per-GPU Decode Throughput (tok/s / GPU)")

    ax_rt = ax_r.twiny()
    ax_rt.spines["right"].set_visible(False)
    ax_rt.spines["top"].set_color("#4B5563")
    ax_rt.spines["top"].set_linewidth(0.8)
    ax_rt.set_xlim(ax_r.get_xlim())
    ax_rt.set_xticks([16, 248.32, 512, 768, 1023.5])
    ax_rt.set_xticklabels(["0.17", "2.54", "5.37", "8.05", "10.73"], fontsize=7.9, color="#4B5563")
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
