import os
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle, Arc

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "figures")
BUILD_DIR = os.path.join(REPO_ROOT, "build")
BASE_IMG_PATH = os.path.join(REPO_ROOT, "assets", "qwen_official_arch_base.png")
HELVETICA_TTC = "/System/Library/Fonts/Helvetica.ttc"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(BUILD_DIR, exist_ok=True)


def load_font(size: int, bold: bool = False):
    if os.path.exists(HELVETICA_TTC):
        return ImageFont.truetype(HELVETICA_TTC, size, index=1 if bold else 0)
    fallback_candidates = (
        ["/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold else
        ["/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for fp in fallback_candidates:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


base_img = Image.open(BASE_IMG_PATH).convert("RGBA")
W0, H0 = base_img.size  # 2885 x 2930

LEFT_PAD = 220
RIGHT_PAD = 1050
W = LEFT_PAD + W0 + RIGHT_PAD  # 4155
H = H0
dpi = 300

# Sampled draw.io / diagrams.net colors from qwen_official_arch_base.png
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
C_VOCAB_CAP = "#EFE7F4"
C_VOCAB_BORDER = "#826192"

fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
fig.patch.set_alpha(0.0)
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax.patch.set_alpha(0.0)
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def add_rbox(x0, y0, x1, y1, fc, ec, lw=1.35, ls="-", r=16, z=4):
    patch = FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def ortho_arrow(pts, z=6):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=C_STROKE, linewidth=1.4, zorder=z)
    ax.add_patch(FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle="-|>,head_length=6.5,head_width=4.2",
        color=C_STROKE, linewidth=1.4, zorder=z,
    ))


def draw_cylinder(x0, y_top, x1, y_bot, ry=24, fc=C_VOCAB_FILL, cap_fc=C_VOCAB_CAP, ec=C_VOCAB_BORDER, lw=1.45, z=4):
    w = x1 - x0
    xc = (x0 + x1) / 2.0
    ax.add_patch(Ellipse((xc, y_bot), w, ry * 2, facecolor=fc, edgecolor="none", zorder=z))
    ax.add_patch(Rectangle((x0, y_top), w, y_bot - y_top, facecolor=fc, edgecolor="none", zorder=z))
    ax.add_patch(Arc((xc, y_bot), w, ry * 2, angle=0, theta1=0, theta2=180,
                     edgecolor=ec, linewidth=lw, zorder=z + 0.2))
    ax.plot([x0, x0], [y_top, y_bot], color=ec, linewidth=lw, zorder=z + 0.2)
    ax.plot([x1, x1], [y_top, y_bot], color=ec, linewidth=lw, zorder=z + 0.2)
    ax.add_patch(Ellipse((xc, y_top), w, ry * 2, facecolor=cap_fc, edgecolor=ec, linewidth=lw, zorder=z + 0.3))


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
cx1 = LEFT_PAD + 3851
cy0 = 910
cy1 = 2520

add_rbox(cx0, cy0, cx1, cy1, fc="none", ec=C_DASH_BORDER, lw=1.5, ls=(0, (6, 5)), r=4, z=2)

in_x0 = LEFT_PAD + 3044
in_x1 = LEFT_PAD + 3798
add_rbox(in_x0, 962, in_x1, 2468, fc=C_CONT_FILL, ec=C_CONT_BORDER, lw=1.35, r=52, z=3)

bx0 = LEFT_PAD + 3110
bx1 = LEFT_PAD + 3626
bx_mid = (bx0 + bx1) / 2.0

# (a) HBM Block Cache with 4-KiB slot capsule echoing Qwen's Expanded Residual capsule
hc_y0, hc_y1 = 1044, 1236
add_rbox(bx0, hc_y0, bx1, hc_y1, fc=C_QSA_FILL, ec=C_STROKE, lw=1.4, r=18, z=4)
tray_x0, tray_x1 = bx0 + 56, bx1 - 56
tray_y0, tray_y1 = 1148, 1212
add_rbox(tray_x0, tray_y0, tray_x1, tray_y1, fc="#FFFFFF", ec=C_CONT_BORDER, lw=1.2, r=12, z=4.5)
n_sq = 5
sq_sz = 34
span = tray_x1 - tray_x0 - 64
for i in range(n_sq):
    sx = tray_x0 + 32 + i * (span - sq_sz) / (n_sq - 1)
    sy = (tray_y0 + tray_y1 - sq_sz) / 2.0
    sfc = C_GR_WRITE_FILL if i == n_sq - 1 else "#E8EFDF"
    sls = (0, (3, 2)) if i == n_sq - 1 else "-"
    add_rbox(sx, sy, sx + sq_sz, sy + sq_sz, fc=sfc, ec=C_STROKE, lw=1.25, ls=sls, r=5, z=5)

# (b) Async io_uring
io_y0, io_y1 = 1352, 1488
add_rbox(bx0, io_y0, bx1, io_y1, fc=C_GR_WRITE_FILL, ec=C_GR_WRITE_BORDER, lw=1.4, r=16, z=4)

# (c) HBM Block Index with compact 1/32 directory cells bar
idx_y0, idx_y1 = 1604, 1784
add_rbox(bx0, idx_y0, bx1, idx_y1, fc=C_GR_READ_FILL, ec=C_STROKE, lw=1.4, r=18, z=4)
ix0, ix1 = bx0 + 76, bx1 - 76
iy0, iy1 = 1706, 1758
add_rbox(ix0, iy0, ix1, iy1, fc="#FFFFFF", ec=C_CONT_BORDER, lw=1.2, r=10, z=4.5)
n_ticks = 10
for t in range(1, n_ticks):
    tx = ix0 + t * (ix1 - ix0) / n_ticks
    ax.plot([tx, tx], [iy0 + 8, iy1 - 8], color=C_CONT_BORDER, linewidth=1.05, zorder=5)

# (d) Lookahead Adapter
la_y0, la_y1 = 1919, 2055
add_rbox(bx0, la_y0, bx1, la_y1, fc=C_MTP_FILL, ec=C_STROKE, lw=1.4, r=16, z=4)

# PCIe 4.0 hardware tier divider
div_y = 2124
gap_half = 74
ax.plot([bx0 - 18, bx_mid - gap_half], [div_y, div_y],
        color=C_DASH_BORDER, linewidth=1.25, linestyle=(0, (5, 4)), zorder=3.5)
ax.plot([bx_mid + gap_half, bx1 + 18], [div_y, div_y],
        color=C_DASH_BORDER, linewidth=1.25, linestyle=(0, (5, 4)), zorder=3.5)

# (e) NVMe SSD as draw.io 2D storage cylinder
cyl_top, cyl_bot = 2198, 2384
draw_cylinder(bx0 + 18, cyl_top, bx1 - 18, cyl_bot, ry=24, z=4)

# 3. Orthogonal Arrows
ortho_arrow([(bx_mid, la_y0), (bx_mid, idx_y1)])
ortho_arrow([(bx_mid, idx_y0), (bx_mid, io_y1)])
ortho_arrow([(bx_mid, io_y0), (bx_mid, hc_y1)])

rx = LEFT_PAD + 3714
ortho_arrow([(bx1 - 18, 2300), (rx, 2300), (rx, 1420), (bx1, 1420)])

tap_x = LEFT_PAD + 2271
ortho_arrow([(tap_x, 1925), (tap_x, 1987), (bx0, 1987)])
ortho_arrow([(bx0, 1153), (LEFT_PAD + 2668, 1153)])

overlay_png = os.path.join(BUILD_DIR, "_arch_vector_overlay.png")
fig.savefig(overlay_png, dpi=dpi, transparent=True)
plt.close(fig)

# Lossless 1:1 pixel composite onto pure white RGBA canvas + PIL Helvetica typography
canvas = Image.new("RGBA", (W, H), (255, 255, 255, 255))
canvas.paste(base_img, (LEFT_PAD, 0))

overlay = Image.open(overlay_png).convert("RGBA")
if overlay.size != (W, H):
    overlay = overlay.resize((W, H), Image.LANCZOS)
canvas = Image.alpha_composite(canvas, overlay)

draw = ImageDraw.Draw(canvas)
f_box = load_font(44, bold=False)
f_hdr = load_font(32, bold=True)
f_tag = load_font(26, bold=True)
f_stack = load_font(48, bold=False)
BLACK = (0, 0, 0, 255)
TAG_GRAY = (100, 116, 132, 255)

draw.text((bx_mid, 1098 - 4), "HBM Block Cache", fill=BLACK, font=f_box, anchor="mm")
draw.text((bx_mid, 1420 - 4), "Async io_uring", fill=BLACK, font=f_box, anchor="mm")
draw.text((bx_mid, 1656 - 4), "HBM Block Index", fill=BLACK, font=f_box, anchor="mm")
draw.text((bx_mid, 1987 - 4), "Lookahead Adapter", fill=BLACK, font=f_box, anchor="mm")
draw.text((bx_mid, 2304 - 4), "NVMe SSD", fill=BLACK, font=f_box, anchor="mm")

draw.text((bx_mid, div_y - 2), "PCIe 4.0", fill=TAG_GRAY, font=f_tag, anchor="mm")

draw.text((cx1 - 4, cy0 - 38), "MFlashKV Sidecar", fill=BLACK, font=f_hdr, anchor="rs")
draw.text((lx_out - 20, (y_gdn_l3 + y_qsa_l) / 2.0 - 4), "m = 3", fill=BLACK, font=f_stack, anchor="rm")

png_out = os.path.join(OUT_DIR, "fig_arch_qwen4_mflashkv.png")
pdf_out = os.path.join(BUILD_DIR, "fig_arch_qwen4_mflashkv.pdf")
rgb_out = canvas.convert("RGB")
rgb_out.save(png_out, dpi=(dpi, dpi))
rgb_out.save(pdf_out, resolution=float(dpi))
print("Saved", png_out, "size=", rgb_out.size)
