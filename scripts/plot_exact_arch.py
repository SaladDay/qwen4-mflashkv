#!/usr/bin/env python3
"""Render Tri-Tier VRAM x DRAM x NVMe exact lossless architecture diagram."""

import os
from PIL import Image, ImageDraw, ImageFont

# Draw.io / house palette matching fig_arch_qwen4_mflashkv.png
C_BG = "#FFFFFF"
C_STROKE = "#2F3742"
C_TEXT = "#1F2937"
C_SUBTEXT = "#4B5563"
C_CONT_FILL = "#F4F6F9"
C_CONT_BORDER = "#4B5563"
C_DASH_BORDER = "#78909C"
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
C_ARROW_BLUE = "#1D4ED8"
C_ARROW_TEAL = "#0F766E"
C_ARROW_AMBER = "#B45309"

HELVETICA_TTC = "/System/Library/Fonts/Helvetica.ttc"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    # Helvetica.ttc index 0 = Regular, index 1 = Bold on macOS
    idx = 1 if bold else 0
    try:
        return ImageFont.truetype(HELVETICA_TTC, size=size, index=idx)
    except Exception:
        return ImageFont.load_default()


def draw_round_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str,
    outline: str,
    radius: int = 18,
    width: int = 3,
):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_header_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    lines: list[str],
    fill: str,
    outline: str,
    header_fill: str | None = None,
    title_font=None,
    body_font=None,
    radius: int = 16,
    header_h: int = 58,
):
    x0, y0, x1, y1 = box
    draw_round_box(draw, box, fill=fill, outline=outline, radius=radius, width=3)
    if header_fill:
        # Top cap banner
        draw.rounded_rectangle(
            (x0, y0, x1, y0 + header_h + 10),
            radius=radius,
            fill=header_fill,
            outline=outline,
            width=3,
        )
        draw.rectangle(
            (x0 + 3, y0 + header_h - 6, x1 - 3, y0 + header_h + 12),
            fill=fill,
        )
        draw.line([(x0, y0 + header_h), (x1, y0 + header_h)], fill=outline, width=2)
    else:
        draw.line([(x0 + 18, y0 + header_h), (x1 - 18, y0 + header_h)], fill=outline, width=2)

    draw.text((x0 + 24, y0 + 14), title, font=title_font, fill=C_TEXT)
    curr_y = y0 + header_h + 20
    for line in lines:
        draw.text((x0 + 26, curr_y), line, font=body_font, fill=C_TEXT)
        curr_y += 40


def draw_cylinder(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str,
    outline: str,
    title: str,
    lines: list[str],
    title_font,
    body_font,
):
    x0, y0, x1, y1 = box
    ell_h = 46
    # Body rectangle + bottom arc + top ellipse
    draw.rectangle((x0, y0 + ell_h // 2, x1, y1 - ell_h // 2), fill=fill)
    draw.pieslice((x0, y1 - ell_h, x1, y1), 0, 180, fill=fill, outline=outline, width=3)
    draw.line([(x0, y0 + ell_h // 2), (x0, y1 - ell_h // 2)], fill=outline, width=3)
    draw.line([(x1, y0 + ell_h // 2), (x1, y1 - ell_h // 2)], fill=outline, width=3)
    draw.ellipse((x0, y0, x1, y0 + ell_h), fill=fill, outline=outline, width=3)

    cx = (x0 + x1) // 2
    draw.text((cx, y0 + ell_h + 24), title, font=title_font, fill=C_TEXT, anchor="mm")
    curr_y = y0 + ell_h + 70
    for line in lines:
        draw.text((cx, curr_y), line, font=body_font, fill=C_SUBTEXT, anchor="mm")
        curr_y += 38


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[int, int]],
    color: str = C_STROKE,
    width: int = 5,
    head_len: int = 18,
    head_w: int = 10,
    bidir: bool = False,
):
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=color, width=width)

    def _head(p_from, p_to):
        import math
        dx = p_to[0] - p_from[0]
        dy = p_to[1] - p_from[1]
        norm = math.hypot(dx, dy)
        if norm == 0:
            return
        ux, uy = dx / norm, dy / norm
        px, py = -uy, ux
        tip = p_to
        base_x = tip[0] - ux * head_len
        base_y = tip[1] - uy * head_len
        p1 = (int(base_x + px * head_w), int(base_y + py * head_w))
        p2 = (int(base_x - px * head_w), int(base_y - py * head_w))
        draw.polygon([tip, p1, p2], fill=color)

    _head(pts[-2], pts[-1])
    if bidir:
        _head(pts[1], pts[0])


def draw_pill_label(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    text: str,
    font,
    color: str = C_TEXT,
    bg: str = "#FFFFFF",
    outline: str = "#CBD5E1",
):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    px, py = 10, 6
    cx, cy = center
    rect = (cx - tw // 2 - px, cy - th // 2 - py, cx + tw // 2 + px, cy + th // 2 + py)
    draw.rounded_rectangle(rect, radius=10, fill=bg, outline=outline, width=2)
    draw.text((cx, cy), text, font=font, fill=color, anchor="mm")


def main():
    W, H = 3600, 1780
    img = Image.new("RGB", (W, H), C_BG)
    draw = ImageDraw.Draw(img)

    f_h1 = load_font(46, bold=True)
    f_sub = load_font(27, bold=False)
    f_zone = load_font(31, bold=True)
    f_box_t = load_font(28, bold=True)
    f_body = load_font(24, bold=False)
    f_small = load_font(22, bold=True)
    f_pill = load_font(19, bold=True)

    # Top Title Banner
    draw.text(
        (60, 42),
        "Qwen4-35B-A3B + MFlashKV Tri-Tier Exact Lossless Engine (v10)",
        font=f_h1,
        fill=C_STROKE,
    )
    draw.text(
        (60, 102),
        "Layer-L Exact Fill (--exact, FP8)  |  Full Decode CUDA Graph  |  Exclusive VRAM + NUMA-0 Pinned DRAM + NUMA-1 8-Ring NVMe",
        font=f_sub,
        fill=C_SUBTEXT,
    )

    # Zone Containers (wider inter-zone gaps for crisp arrow pills)
    z1 = (50, 170, 1060, 1715)
    z2 = (1250, 170, 2360, 1715)
    z3 = (2550, 170, 3550, 1715)

    draw_round_box(draw, z1, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=24, width=4)
    draw_round_box(draw, z2, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=24, width=4)
    draw_round_box(draw, z3, fill=C_CONT_FILL, outline=C_CONT_BORDER, radius=24, width=4)

    draw.text((85, 198), "Zone 1: GPU CUDA Graph Pipeline (RTX 5090, NUMA 0)", font=f_zone, fill=C_STROKE)
    draw.text((1285, 198), "Zone 2: Exclusive VRAM + Pinned DRAM & Control Plane", font=f_zone, fill=C_STROKE)
    draw.text((2585, 198), "Zone 3: Lock-Free NVMe Pool (NUMA 1, D5-P5530)", font=f_zone, fill=C_STROKE)

    # --- Zone 1 Boxes ---
    b_l3 = (85, 275, 1025, 585)
    draw_header_box(
        draw, b_l3,
        "Layer L-3 Lookahead (MoE + GDN Overlap Window)",
        [
            "• Pre-score Q_L · K[L-3] with spec_bonus = 0.35",
            "• Push top-k_pre miss candidates via Mapped Doorbell",
            "• Overlap DRAM/NVMe IO behind L-3..L compute (~3 ms)",
            "• Strict Phase-1 contiguous read merge (max_gap = 0)",
        ],
        fill=C_VOCAB_FILL, outline=C_VOCAB_BORDER, header_fill=C_VOCAB_CAP,
        title_font=f_box_t, body_font=f_body,
    )

    b_gate = (85, 665, 1025, 1045)
    draw_header_box(
        draw, b_gate,
        "Layer L Exact Top-512 Selection Gate (δ = 0.0)",
        [
            "• Compute exact Top-512 token indices on GPU",
            "• Resident in HBM or Direct-UVA Pool? Zero stall",
            "• Missing tokens? Trigger Phase-2 corrective fetch",
            "• GPU Wait-Kernel polls Doorbell until L-ready",
            "• Gather into KV cache -> trtllm_out max_abs_diff = 0.0",
        ],
        fill=C_MTP_FILL, outline=C_MTP_BORDER,
        title_font=f_box_t, body_font=f_body,
    )

    b_m5 = (85, 1130, 540, 1665)
    draw_header_box(
        draw, b_m5,
        "Mode 5: Direct-UVA",
        [
            "• Trigger: KV fits Host Pool",
            "  (16–24 GiB NUMA-0 Pinned)",
            "• uint4x4 Vectorized Kernel",
            "  reaches 50.6 GB/s PCIe",
            "• Zero Staging, Zero SSD IO",
            "• 1,889 tok/s @ 32K×32",
            "• 138.7 tok/s @ 1M×1",
            "• Beats 2× TP=2 Per-GPU",
        ],
        fill=C_QSA_FILL, outline=C_QSA_BORDER,
        title_font=f_box_t, body_font=f_body,
    )

    b_m4 = (570, 1130, 1025, 1665)
    draw_header_box(
        draw, b_m4,
        "Mode 4: 3-Tier / NVMe",
        [
            "• Trigger: Spill beyond DRAM",
            "  (0–4 GiB Pinned Victim)",
            "• 2-Slot Staging Ping-Pong",
            "  inside CUDA Graph",
            "• Victim Hit (4 GiB): 91.3%",
            "• 864 tok/s @ 32K×32 (4 GiB)",
            "• 543 tok/s @ 32K×32 (0 GiB)",
            "• 124.7 tok/s @ 1M×1 (4 GiB)",
        ],
        fill=C_GR_READ_FILL, outline=C_GR_READ_BORDER,
        title_font=f_box_t, body_font=f_body,
    )

    # Zone 1 internal arrows
    draw_arrow(draw, [(555, 585), (555, 665)], color=C_STROKE, width=5)
    draw_arrow(draw, [(312, 1045), (312, 1130)], color=C_QSA_BORDER, width=5)
    draw_arrow(draw, [(798, 1045), (798, 1130)], color=C_GR_READ_BORDER, width=5)

    # --- Zone 2 Boxes ---
    b_hbm = (1285, 275, 2325, 585)
    draw_header_box(
        draw, b_hbm,
        "Tier-1: GPU HBM Cache (2.35 GiB Reserve, Exclusive)",
        [
            "• Stores hot resident tokens + 2-slot Staging Arena",
            "• Exclusive Ownership: Zero HBM/DRAM/NVMe duplication",
            "• Pure HBM limit: OOM at bs=8 (32K) / 248K (bs=1)",
            "• Mode 3 (Resident Bypass) runs at 0.0 overhead",
        ],
        fill=C_QSA_FILL, outline=C_QSA_BORDER,
        title_font=f_box_t, body_font=f_body,
    )

    b_door = (1285, 665, 2325, 1045)
    draw_header_box(
        draw, b_door,
        "Mapped PCIe Doorbell & CUDA Graph Control Plane",
        [
            "• Host-mapped pinned status flags (1.14 μs RTT)",
            "• Zero cudaStreamSynchronize inside Decode Graph",
            "• Fixed pinned bounce pointers allow static Graph capture",
            "• Phase-1 Lookahead & Phase-2 Corrective status masks",
            "• Fallback: Device-mapped HBM staging without DMA-BUF",
        ],
        fill=C_VOCAB_FILL, outline=C_VOCAB_BORDER, header_fill=C_VOCAB_CAP,
        title_font=f_box_t, body_font=f_body,
    )

    b_dram = (1285, 1130, 2325, 1665)
    draw_header_box(
        draw, b_dram,
        "Tier-2: Sharded NUMA-0 Pinned DRAM Pool (0–24 GiB)",
        [
            "• Co-located on CPU Socket 0 (direct PCIe root with GPU 0)",
            "• Mode 5 Pool (16–24 GiB): Holds 100% spilled tokens",
            "• Mode 4 Victim Cache (4 GiB): Sharded 2-bit CLOCK ring",
            "  - Re-hit sets refbit without atomic lock contention",
            "  - Demoted cold pages pushed to Tier-3 Deferred Flush",
            "• 64-shard hashing avoids cross-core cacheline bouncing",
            "• Direct-UVA reads save Host-to-HBM bounce latency",
        ],
        fill=C_GR_WRITE_FILL, outline=C_GR_WRITE_BORDER,
        title_font=f_box_t, body_font=f_body,
    )

    # Zone 2 internal arrows
    draw_arrow(draw, [(1805, 585), (1805, 665)], color=C_STROKE, width=4, bidir=True)
    draw_arrow(draw, [(1805, 1045), (1805, 1130)], color=C_GR_WRITE_BORDER, width=4, bidir=True)

    # --- Zone 3 Boxes (leave clean right corridor x=3425..3535 for Read DMA arrow) ---
    b_sched = (2585, 275, 3515, 655)
    draw_header_box(
        draw, b_sched,
        "v10 Tier-Aware 8-Ring io_uring Scheduler",
        [
            "• 8 NUMA-1 Worker Threads (SQPOLL | FIXED_BUF | FIXED_FILE)",
            "• 2.5× larger read batch via page-index sort + span merge",
            "• Phase-1 Lookahead (max_gap = 0): strict contiguous merge",
            "• Phase-2 Correct / Mode 5 (max_gap = 1): fill tiny 1-slot gaps",
            "• Beats Official 1-CTA TMA scatter (50.6 vs 7.0–35.0 GB/s)",
            "• Multi-ring 64K read hits 2,514 MB/s (2.13× 1-ring 4K)",
        ],
        fill=C_GR_READ_FILL, outline=C_GR_READ_BORDER,
        title_font=f_box_t, body_font=f_body,
    )

    b_write = (2585, 735, 3400, 1135)
    draw_header_box(
        draw, b_write,
        "v10 Contiguous LBA + Deferred Append Flush",
        [
            "• Direct O(1) LBA map: offset(q_idx, lidx) = slot × stride",
            "• Eliminates dynamic allocator & per-page fragmentation",
            "• Zero-alloc Decode Append queued behind active reads",
            "• Coalesces sequential KV appends into 512 KiB batches",
            "• Deferred flush reaches 3,748 MB/s (7.02× 1-thr 4K FUA)",
            "• Prevents background writes from stalling Phase-2 reads",
        ],
        fill=C_GR_WRITE_FILL, outline=C_GR_WRITE_BORDER,
        title_font=f_box_t, body_font=f_body,
    )

    b_ssd = (2610, 1250, 3510, 1655)
    draw_cylinder(
        draw, b_ssd, fill=C_MTP_FILL, outline=C_MTP_BORDER,
        title="Tier-3: Intel D5-P5530 PCIe 4.0 NVMe SSD",
        lines=[
            "/dev/nvme0n1  |  O_DIRECT Block Device  |  Fixed 64B-Aligned Arena",
            "16K–64K Read Merge: 1,975–2,514 MB/s  |  Clean Spill up to 24+ GB",
            "No GPU-RDMA / DMA-BUF required on GeForce RTX 5090",
        ],
        title_font=f_box_t, body_font=f_small,
    )

    # Zone 3 internal arrows (right corridor avoids crossing b_write!)
    draw_arrow(draw, [(3465, 655), (3465, 1250)], color=C_ARROW_AMBER, width=6, bidir=True)
    draw_pill_label(draw, (3415, 935), "DMA Read", f_pill, color=C_ARROW_AMBER)
    draw_arrow(draw, [(2990, 1135), (2990, 1250)], color=C_ARROW_TEAL, width=6)

    # --- Inter-Zone Arrows ---
    # Zone 1 -> Zone 2: L-3 -> Doorbell
    draw_arrow(draw, [(1025, 430), (1155, 430), (1155, 780), (1285, 780)], color=C_ARROW_BLUE, width=5)
    draw_pill_label(draw, (1155, 600), "L-3 Misses", f_pill, color=C_ARROW_BLUE)

    # Zone 2 -> Zone 1: Doorbell -> Gate
    draw_arrow(draw, [(1285, 910), (1025, 910)], color=C_VOCAB_BORDER, width=5)
    draw_pill_label(draw, (1155, 910), "Ready Signal", f_pill, color=C_VOCAB_BORDER)

    # Zone 2 -> Zone 1: Direct-UVA DRAM -> Mode 5
    draw_arrow(draw, [(1285, 1480), (1140, 1480), (1140, 1742), (312, 1742), (312, 1665)], color=C_ARROW_BLUE, width=6)
    draw_pill_label(draw, (815, 1742), "Direct-UVA PCIe Zero-Copy (50.6 GB/s)", f_pill, color=C_ARROW_BLUE)

    # Zone 2 <-> Zone 1: Staging / HBM
    draw_arrow(draw, [(1285, 1340), (1025, 1340)], color=C_GR_READ_BORDER, width=5)
    draw_pill_label(draw, (1155, 1340), "Victim Read", f_pill, color=C_GR_READ_BORDER)

    # Zone 2 -> Zone 3: Doorbell -> Scheduler
    draw_arrow(draw, [(2325, 780), (2420, 780), (2420, 460), (2585, 460)], color=C_ARROW_AMBER, width=5)
    draw_pill_label(draw, (2420, 620), "Batch IO", f_pill, color=C_ARROW_AMBER)

    # Zone 3 -> Zone 2: Scheduler -> DRAM / Staging
    draw_arrow(draw, [(2585, 565), (2505, 565), (2505, 1280), (2325, 1280)], color=C_ARROW_TEAL, width=5)
    draw_pill_label(draw, (2505, 1110), "DMA Fill", f_pill, color=C_ARROW_TEAL)

    # Zone 2 -> Zone 3: Async Sequential Flush
    draw_arrow(draw, [(2325, 1430), (2460, 1430), (2460, 935), (2585, 935)], color=C_GR_WRITE_BORDER, width=5)
    draw_pill_label(draw, (2460, 1430), "Async 512K Flush", f_pill, color=C_GR_WRITE_BORDER)

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_repo = os.path.join(repo_root, "figures", "fig_arch_exact_tritier.png")
    os.makedirs(os.path.dirname(out_repo), exist_ok=True)
    img.save(out_repo, dpi=(300, 300))
    print(f"Saved: {out_repo}")


if __name__ == "__main__":
    main()
