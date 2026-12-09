import os
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "figures")
BUILD_DIR = os.path.join(REPO_ROOT, "build")
BASE_IMG_PATH = os.path.join(REPO_ROOT, "assets", "qwen_official_arch_base.png")
HELVETICA_TTC = "/System/Library/Fonts/Helvetica.ttc"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(BUILD_DIR, exist_ok=True)

base_img = Image.open(BASE_IMG_PATH).convert("RGBA")
W0, H0 = base_img.size  # 2885 x 2930

LEFT_PAD = 220
RIGHT_PAD = 1030
W = LEFT_PAD + W0 + RIGHT_PAD  # 4135
H = H0

# Exact sampled draw.io / diagrams.net colors from qwen_official_arch_base.png
C_STROKE = "#2F3742"
C_CONT_BORDER = "#4B5563"
C_DASH_BORDER = "#78909C"

C_CONT_FILL = "#F4F6F9"
C_MTP_FILL = "#F5E8C6"
C_GR_READ_FILL = "#FFCC99"
C_GR_WRITE_FILL = "#DCE8EA"
C_GR_WRITE_BORDER = "#5B7A8C"
C_QSA_FILL = "#E8EFDF"
C_VOCAB_FILL = "#E1D5E7"
C_VOCAB_BORDER = "#9673A6"

# Render vector boxes & orthogonal arrows onto a transparent RGBA layer
dpi = 300
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
fig.patch.set_alpha(0.0)
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax.patch.set_alpha(0.0)
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def add_rbox(x0, y0, x1, y1, fc, ec, lw=1.35, ls="-", r=18, z=4):
    patch = FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def ortho_arrow(pts):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=C_STROKE, linewidth=1.4, zorder=6)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>,head_length=6.5,head_width=4.2",
        color=C_STROKE, linewidth=1.4, zorder=6,
    ))


# 1. Left Stack Orthogonal m = 3 Bypass (GDN Layer L-3 -> QSA Layer L)
lx_edge = LEFT_PAD + 74
lx_out = LEFT_PAD - 56
y_gdn_l3 = 1688
y_qsa_l = 1212

ax.plot([lx_edge, lx_out, lx_out], [y_gdn_l3, y_gdn_l3, y_qsa_l],
        color=C_STROKE, linewidth=1.5, linestyle=(0, (5, 4)), zorder=6)
ax.add_patch(FancyArrowPatch(
    (lx_out, y_qsa_l), (lx_edge, y_qsa_l),
    arrowstyle="-|>,head_length=6.5,head_width=4.2",
    color=C_STROKE, linewidth=1.5, linestyle=(0, (5, 4)), zorder=6,
))

# 2. Right Sidecar Group (matches official Hybrid Block x L/4 outer frame)
cx0 = LEFT_PAD + 2991
cx1 = LEFT_PAD + 3831
cy0 = 910
cy1 = 2508

# Outer dashed frame (#78909C)
add_rbox(cx0, cy0, cx1, cy1, fc="none", ec=C_DASH_BORDER, lw=1.5, ls=(0, (6, 5)), r=4, z=2)

# Inner rounded container (#F4F6F9, #4B5563)
in_x0 = LEFT_PAD + 3046
in_x1 = LEFT_PAD + 3776
add_rbox(in_x0, 965, in_x1, 2453, fc=C_CONT_FILL, ec=C_CONT_BORDER, lw=1.35, r=56, z=3)

# Five style-matched draw.io component boxes (470 x 146 px, Bottom -> Top)
bx0 = LEFT_PAD + 3136
bx1 = LEFT_PAD + 3606
bx_mid = (bx0 + bx1) / 2

# 1) NVMe SSD
ssd_y0, ssd_y1 = 2192, 2338
add_rbox(bx0, ssd_y0, bx1, ssd_y1, fc=C_VOCAB_FILL, ec=C_VOCAB_BORDER, lw=1.4, r=16, z=4)

# 2) Lookahead Adapter
la_y0, la_y1 = 1914, 2060
add_rbox(bx0, la_y0, bx1, la_y1, fc=C_MTP_FILL, ec=C_STROKE, lw=1.4, r=16, z=4)

# 3) HBM K_I Index
idx_y0, idx_y1 = 1636, 1782
add_rbox(bx0, idx_y0, bx1, idx_y1, fc=C_GR_READ_FILL, ec=C_STROKE, lw=1.4, r=16, z=4)

# 4) Async io_uring
io_y0, io_y1 = 1358, 1504
add_rbox(bx0, io_y0, bx1, io_y1, fc=C_GR_WRITE_FILL, ec=C_GR_WRITE_BORDER, lw=1.4, r=16, z=4)

# 5) HBM Block Cache
hc_y0, hc_y1 = 1080, 1226
add_rbox(bx0, hc_y0, bx1, hc_y1, fc=C_QSA_FILL, ec=C_STROKE, lw=1.4, r=16, z=4)

# 3. Orthogonal Arrows (100% 90-deg straight segments, #2F3742, lw=1.4)
ortho_arrow([(bx_mid, la_y0), (bx_mid, idx_y1)])
ortho_arrow([(bx_mid, idx_y0), (bx_mid, io_y1)])
ortho_arrow([(bx_mid, io_y0), (bx_mid, hc_y1)])

# NVMe SSD -> Async io_uring via clean right orthogonal channel
rx = LEFT_PAD + 3691
ortho_arrow([(bx1, 2265), (rx, 2265), (rx, 1431), (bx1, 1431)])

# Tap official pre-MoE box bottom border (2271, 1925) -> y=1987 corridor -> Lookahead Adapter
tap_x = LEFT_PAD + 2271
tap_y0 = 1925
corr_y = 1987
ortho_arrow([(tap_x, tap_y0), (tap_x, corr_y), (bx0, corr_y)])

# Return Prefetched KV from HBM Block Cache -> right edge of official Qwen Sparse Attn (2668, 1153)
ret_y = 1153
ret_x_end = LEFT_PAD + 2668
ortho_arrow([(bx0, ret_y), (ret_x_end, ret_y)])

overlay_png = os.path.join(BUILD_DIR, "_arch_vector_overlay.png")
fig.savefig(overlay_png, dpi=dpi, transparent=True)
plt.close(fig)

# Lossless 1:1 pixel composite onto pure white RGBA canvas + exact PIL Helvetica.ttc typography
canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
canvas.paste(base_img, (LEFT_PAD, 0))

overlay = Image.open(overlay_png).convert("RGBA")
if overlay.size != (W, H):
    overlay = overlay.resize((W, H), Image.LANCZOS)
canvas = Image.alpha_composite(canvas, overlay)

draw = ImageDraw.Draw(canvas)
f_box = ImageFont.truetype(HELVETICA_TTC, 45, index=0)     # Helvetica Regular (~33 px cap-height)
f_sub = ImageFont.truetype(HELVETICA_TTC, 32, index=0)     # Subscript 'I'
f_hdr = ImageFont.truetype(HELVETICA_TTC, 32, index=1)     # Helvetica Bold (~23 px cap-height)
f_stack = ImageFont.truetype(HELVETICA_TTC, 48, index=0)   # Helvetica Regular (~35 px cap-height)
BLACK = (0, 0, 0, 255)

draw.text((bx_mid, 1153 - 6), "HBM Block Cache", fill=BLACK, font=f_box, anchor="mm")
draw.text((bx_mid, 1431 - 6), "Async io_uring", fill=BLACK, font=f_box, anchor="mm")
draw.text((bx_mid, 1709 - 6), "HBM Block Index", fill=BLACK, font=f_box, anchor="mm")

draw.text((bx_mid, 1987 - 6), "Lookahead Adapter", fill=BLACK, font=f_box, anchor="mm")
draw.text((bx_mid, 2265 - 6), "NVMe SSD", fill=BLACK, font=f_box, anchor="mm")

draw.text((cx1 - 4, cy0 - 38), "MFlashKV Sidecar", fill=BLACK, font=f_hdr, anchor="rs")
draw.text((lx_out - 20, (y_gdn_l3 + y_qsa_l) / 2.0 - 4), "m = 3", fill=BLACK, font=f_stack, anchor="rm")

png_out = os.path.join(OUT_DIR, "fig_arch_qwen4_mflashkv.png")
pdf_out = os.path.join(BUILD_DIR, "fig_arch_qwen4_mflashkv.pdf")
rgb_out = canvas.convert("RGB")
rgb_out.save(png_out, dpi=(dpi, dpi))
rgb_out.save(pdf_out, resolution=float(dpi))
print("Saved", png_out, "size=", rgb_out.size)
