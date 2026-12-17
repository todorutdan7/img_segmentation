"""Drawing of the two-stage liver-crop cascade (src/cascade.py), in the style of
the architecture diagrams.

    python -m src.utils.diagram_cascade          # -> architecture/nifti/liver_crop_cascade.png

The CT slices in it are a schematic, not a real scan. The parameter count is
read from the real U-Net R50, and the table at the bottom from the stage-1 box
files (<run>/liver_boxes_test.json) of the fixed split and the 5 folds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Ellipse, Rectangle

from src.utils.diagram import ENC, DEC, GATE, HEAD, GREY, box, arrow, panel_title, blank
from src.utils.diagram_r50 import NOTE, measure, table

S = 512                    # slice size
MARGIN = 0.1               # --crop-margin
INK = "#1B2631"
IO = "#34495E"
LIVER_RGB = "#44B26B"
TUMOUR_RGB = "#E5483D"

# the schematic slice, in pixel coordinates (x right, y down; the liver on the
# image's left, as radiology shows it)
LIVER = [(62, 245), (78, 175), (128, 128), (200, 105), (270, 108), (318, 128), (322, 160),
         (285, 182), (250, 205), (232, 250), (222, 305), (190, 340), (135, 345), (88, 318)]
TUMOURS = [((140, 235), 26), ((205, 300), 11), ((265, 150), 6)]
STRAY = ((398, 300), 44, 64, -30)          # part of the spleen taken for liver


def crop_box(side_scale=1.0, dy=0.0, dx=0.0):
    """the square crop around LIVER as cascade.square_box makes it, in px:
    (x0, y0, side). side_scale / dy / dx: a training jitter"""
    xs, ys = zip(*LIVER)
    cy, cx = (min(ys) + max(ys)) / 2, (min(xs) + max(xs)) / 2
    side = max(max(ys) - min(ys), max(xs) - min(xs)) * (1 + 2 * MARGIN) * side_scale
    cy, cx = cy + dy * side, cx + dx * side
    return cx - side / 2, cy - side / 2, side


# ------------------------------------------------------------------ the slices

def thumb(ax, x, y, w, h, zoom=False):
    """a square inset at (x, y) in ax's data units, showing the slice (or the crop)"""
    t = ax.inset_axes([x - w / 2, y - h / 2, w, h], transform=ax.transData)
    if zoom:
        x0, y0, s = crop_box()
        t.set_xlim(x0, x0 + s)
        t.set_ylim(y0 + s, y0)
    else:
        t.set_xlim(0, S)
        t.set_ylim(S, 0)
    t.set_aspect("equal", adjustable="box")
    t.set_xticks([])
    t.set_yticks([])
    t.set_facecolor("black")
    for s in t.spines.values():
        s.set_color(INK)
        s.set_linewidth(1.2)
    return t


def ct(t):
    """the grey CT picture"""
    add = t.add_patch
    add(Ellipse((256, 262), 474, 352, fc="#3A3A3A", ec="none"))           # fat
    add(Ellipse((256, 262), 444, 322, fc="#575757", ec="none"))           # muscle and soft tissue
    add(Ellipse((355, 185), 112, 78, fc="#2E2E2E", ec="none"))            # stomach
    add(Ellipse((405, 285), 72, 122, angle=-30, fc="#767676", ec="none"))  # spleen
    add(Ellipse((168, 368), 46, 70, angle=-20, fc="#6C6C6C", ec="none"))  # kidneys
    add(Ellipse((344, 368), 46, 70, angle=20, fc="#6C6C6C", ec="none"))
    add(Circle((292, 330), 15, fc="#8A8A8A", ec="none"))                  # aorta
    add(Circle((256, 380), 30, fc="#D9D9D9", ec="none"))                  # vertebra
    add(Circle((256, 414), 10, fc="#3A3A3A", ec="none"))                  # spinal canal
    add(Polygon(LIVER, fc="#808080", ec="none"))                         # liver
    for (cx, cy), r in TUMOURS:
        add(Circle((cx, cy), r, fc="#5E5E5E", ec="none"))                # darker tumours


def masks(t, tumours=(0, 1, 2), stray=False, alpha=0.62):
    """predicted liver (green) and tumour (red) over the slice"""
    t.add_patch(Polygon(LIVER, fc=LIVER_RGB, ec="none", alpha=alpha))
    if stray:
        (cx, cy), w, h, a = STRAY
        t.add_patch(Ellipse((cx, cy), w, h, angle=a, fc=LIVER_RGB, ec="none", alpha=alpha))
    for i in tumours:
        (cx, cy), r = TUMOURS[i]
        t.add_patch(Circle((cx, cy), r, fc=TUMOUR_RGB, ec="none", alpha=0.9))


def crop_outline(t, scale=1.0, dy=0.0, dx=0.0, ls="--", lw=1.8, alpha=1.0):
    x0, y0, s = crop_box(scale, dy, dx)
    t.add_patch(Rectangle((x0, y0), s, s, fill=False, ec=GATE, lw=lw, ls=ls, alpha=alpha))


def dim_outside(t):
    x0, y0, s = crop_box()
    for r in [(0, 0, S, y0), (0, y0 + s, S, S - y0 - s), (0, y0, x0, s), (x0 + s, y0, S - x0 - s, s)]:
        t.add_patch(Rectangle(r[:2], r[2], r[3], fc="black", ec="none", alpha=0.62))


def tag(t, text, where="bl"):
    x, ha = (0.04, "left") if where[1] == "l" else (0.96, "right")
    y, va = (0.04, "bottom") if where[0] == "b" else (0.96, "top")
    t.text(x, y, text, transform=t.transAxes, ha=ha, va=va, fontsize=7.6, color="white",
           bbox=dict(boxstyle="round,pad=0.25", fc="black", ec="none", alpha=0.65))


# ------------------------------------------------------------------ panel 1: test time

def pipeline(ax, P):
    blank(ax, xlim=(-7, 104), ylim=(0, 94))
    panel_title(ax, "Test time - from the CT slice to the final mask",
                f"one patient at a time   •   both stages are a U-Net R50 2.5D ({P['total']:,} "
                f"parameters each), trained separately   •   code: src/cascade.py")
    xs, bw, bh = [10, 36, 62, 88], 21, 8
    y1, y2 = 56, 38                       # the two rows of boxes
    ty1, ty2, tw, th = 75.5, 18, 16, 23   # the slices above row 1 and below row 2

    ax.text(-5.5, (ty1 + y1) / 2 - 2, "STAGE 1\nfind the liver", rotation=90, ha="center",
            va="center", fontsize=11.5, fontweight="bold", color=ENC, linespacing=1.4)
    ax.text(-5.5, (ty2 + y2) / 2 + 2, "STAGE 2\nfind the tumour in the box", rotation=90,
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=DEC, linespacing=1.4)

    row1 = [("INPUT   CT, 3 slices", "3 x 512 x 512   HU window, -1..1", IO),
            ("STAGE 1   U-Net R50 2.5D", "full slice  •  liver, tumour, background", ENC),
            ("3D clean-up", "largest liver piece kept, per patient", GREY),
            ("LIVER BOX", "1 square per patient: liver +10% a side", GATE)]
    row2 = [("CROP + ENLARGE", "every slice cut to the box → 512 x 512", GATE),
            ("STAGE 2   U-Net R50 2.5D", "trained on crops  •  4 flips averaged", DEC),
            ("PASTE BACK", "shrunk to the box, outside = background", GREY),
            ("3D clean-up → OUTPUT", "background / liver / tumour, 512 x 512", HEAD)]
    for y, row in ((y1, row1), (y2, row2)):
        for i, (x, (title, sub, c)) in enumerate(zip(xs, row)):
            box(ax, x, y, bw, bh, title, sub, color=c, fs=9.6)
            if i:
                arrow(ax, (xs[i - 1] + bw / 2 + 0.6, y), (x - bw / 2 - 0.6, y), color=c, lw=2)

    # the box and the CT go down to stage 2
    yb = (y1 + y2) / 2
    ax.plot([xs[3], xs[3], xs[0] + 5], [y1 - bh / 2 - 0.6, yb, yb], color=GATE, lw=2,
            solid_capstyle="round", zorder=2)
    arrow(ax, (xs[0] + 5, yb), (xs[0] + 5, y2 + bh / 2 + 0.6), color=GATE, lw=2)
    ax.text((xs[0] + xs[3]) / 2 + 4, yb, "the box: the same for every slice of the patient, "
            "so the 3 slices of the 2.5D input still line up", ha="center", va="center",
            fontsize=8.4, color=GATE, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"))
    arrow(ax, (xs[0] - 5, y1 - bh / 2 - 0.6), (xs[0] - 5, y2 + bh / 2 + 0.6), color=IO, lw=1.6,
          ls="--")
    ax.text(xs[0] - 4.2, yb, "same\nCT", ha="left", va="center", fontsize=8, color=IO)

    # the slices
    x0, y0, side = crop_box()
    t = thumb(ax, xs[0], ty1, tw, th)
    ct(t)
    tag(t, "512 x 512")
    t = thumb(ax, xs[1], ty1, tw, th)
    ct(t)
    masks(t, tumours=(0,), stray=True)
    t.annotate("stray\npiece", xy=(398, 300), xytext=(360, 470), color="white", fontsize=7.6,
               ha="center", arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    tag(t, "only its liver is used", "tl")
    t = thumb(ax, xs[2], ty1, tw, th)
    ct(t)
    masks(t, tumours=(0,))
    tag(t, "stray piece removed", "tl")
    t = thumb(ax, xs[3], ty1, tw, th)
    ct(t)
    crop_outline(t)
    tag(t, f"box {side:.0f} px", "tl")

    t = thumb(ax, xs[0], ty2, tw, th, zoom=True)
    ct(t)
    tag(t, f"zoom {S / side:.2f}x per side")
    t = thumb(ax, xs[1], ty2, tw, th, zoom=True)
    ct(t)
    masks(t)
    tag(t, f"lesions {S / side:.2f}x bigger")
    t = thumb(ax, xs[2], ty2, tw, th)
    ct(t)
    dim_outside(t)
    masks(t)
    crop_outline(t)
    tag(t, "back at 512 x 512")
    t = thumb(ax, xs[3], ty2, tw, th)
    t.add_patch(Ellipse((256, 262), 474, 352, fc="none", ec="#4A4A4A", lw=1))
    masks(t, alpha=1.0)
    tag(t, "scored like every other run")

    ax.text(48.5, 2.2, "The slices are a drawing, not a real scan. Green = liver, red = tumour, "
            "orange = the crop box.", ha="center", fontsize=8.8, color=NOTE, style="italic")


# ------------------------------------------------------------------ panel 2: the boxes

def boxes_panel(ax):
    blank(ax, xlim=(-7, 104), ylim=(0, 100))
    panel_title(ax, "Where each box comes from",
                "stage 2 never trains on stage 1's boxes: it trains on the true liver, "
                "moved and resized a little at random, so an imperfect box at test time is "
                "nothing new")
    xs, bw, bh = [17, 37.5, 58, 78.5], 17.5, 9.5
    heads = ["the liver taken from", "the box", "random change", "used for"]
    rows = [("training", [("reference labels", "liver + tumour", IO, None),
                          ("square, +10% a side", "around the true liver", GATE, None),
                          ("jitter", "side x0.9-1.15, centre ±5% of the side", GATE, None),
                          ("stage 2 learns", "on the crop, enlarged to 512 x 512", DEC, None)]),
            ("validation", [("reference labels", "liver + tumour", IO, None),
                            ("square, +10% a side", "around the true liver", GATE, None),
                            ("none", "the box as it is", GATE, "white"),
                            ("picks the best epoch", "tumour Dice per patient, on the crops",
                             GREY, None)]),
            ("test", [("stage 1's prediction", "liver after its 3D clean-up", ENC, None),
                      ("square, +10% a side", "around the predicted liver", GATE, None),
                      ("none", "the box as it is", GATE, "white"),
                      ("the score", "pasted back, scored on the full slice", HEAD, None)])]
    top = 76
    for x, h in zip(xs, heads):
        ax.text(x, top + 9, h, ha="center", fontsize=9.2, fontweight="bold", color=INK)
    for r, (name, cells) in enumerate(rows):
        y = top - r * 21
        ax.text(-5.5, y, name, ha="left", va="center", fontsize=10.5, fontweight="bold", color=INK)
        for i, (x, (title, sub, c, fc)) in enumerate(zip(xs, cells)):
            box(ax, x, y, bw, bh, title, sub, color=c, fs=9.2, fc=fc,
                tc=c if fc else "white", lw=1.6 if fc else 0)
            if i:
                arrow(ax, (xs[i - 1] + bw / 2 + 0.5, y), (x - bw / 2 - 0.5, y), color=GREY, lw=1.4)

    # the jitter, drawn
    t = thumb(ax, 95.5, top - 21, 12.5, 52)
    ct(t)
    masks(t, tumours=())
    rng = np.random.default_rng(3)
    for _ in range(3):
        crop_outline(t, rng.uniform(0.9, 1.15), rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05),
                     lw=1.2, alpha=0.75)
    crop_outline(t, ls="-", lw=2)
    ax.text(95.5, top - 21 - 21, "true box (solid) and\nthree jittered ones:\na new one each "
            "time\na slice is read", ha="center", va="top", fontsize=8.2, color=NOTE)
    ax.text(48.5, 6, "Stage 1 must have tested the same patients (same split and fold): its "
            "boxes are read from <stage-1 run>/liver_boxes_test.json, which train.py writes the "
            "first time.", ha="center", fontsize=8.8, color=NOTE, style="italic")


# ------------------------------------------------------------------ panel 3: measured

def box_files():
    """(label, path) of every stage-1 box file there is"""
    from src.config import RUNS_DIR
    out = [("fixed split   (r50/unet_r50_2.5d_lr1e-4)",
            Path(RUNS_DIR) / "nifti/r50/unet_r50_2.5d_lr1e-4")]
    out += [(f"fold {i}   (kfold/unet_r50_2.5d_lr1e-4_fold{i})",
             Path(RUNS_DIR) / f"nifti/kfold/unet_r50_2.5d_lr1e-4_fold{i}") for i in range(5)]
    return [(lab, p / "liver_boxes_test.json") for lab, p in out
            if (p / "liver_boxes_test.json").exists()]


def measured_panel(ax, files):
    def row(label, cover):
        zoom = [c["zoom"] for c in cover.values()]
        liv = {k: c["liver"] for k, c in cover.items() if c["liver"] is not None}
        tum = {k: c["tumour"] for k, c in cover.items() if c["tumour"] is not None}
        worst = min(liv, key=liv.get)
        lv = f"{liv[worst]:.0%}" + (f"   ({worst})" if liv[worst] < 0.999 else "")
        return [label, f"{len(cover)}", f"{np.median(zoom):.2f}",
                f"{min(zoom):.2f} - {max(zoom):.2f}", lv, f"{min(tum.values()):.0%}"]

    rows, folds = [], {}
    for label, f in files:
        cover = json.loads(f.read_text())["inside_box"]
        rows.append(row(label, cover))
        if label.startswith("fold"):
            folds.update(cover)
    total = row("all 5 folds", folds) if folds else ["", "", "", "", "", ""]
    head = ["stage 1 run", "test patients", "zoom, median", "zoom, range",
            "true liver inside, worst", "true tumour inside, worst"]
    table(ax, "The boxes, measured",
          "on stage 1's test patients, from its liver_boxes_test.json   •   zoom = 512 / box side: "
          "how many times bigger every lesion looks per side",
          head, rows, total,
          "Stage 2 cannot see what the box leaves out. That happened once: fold 4's volume-43, "
          "where stage 1 found only part of the liver (zoom 5.69). True tumour was inside the box "
          "for every patient.",
          [30, 11, 11, 12, 17, 15])


# ------------------------------------------------------------------ the figure

def draw(out, dpi):
    P = measure("unet_r50", 3, S)
    files = box_files()
    n = 3 if files else 2
    fig = plt.figure(figsize=(17.5, 21 if files else 17))
    gs = fig.add_gridspec(n, 1, height_ratios=[2.45, 1.25, 0.95][:n], hspace=0.1, left=0.03,
                          right=0.975, top=0.955, bottom=0.015)
    fig.suptitle(f"Liver-crop cascade - two-stage pipeline (NIfTI, {S} x {S}, 2.5D)", fontsize=19,
                 fontweight="bold", y=0.985, color=INK)
    pipeline(fig.add_subplot(gs[0]), P)
    boxes_panel(fig.add_subplot(gs[1]))
    if files:
        measured_panel(fig.add_subplot(gs[2]), files)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"[saved] {out}")


def main():
    from src.config import ARCH_DIR
    p = argparse.ArgumentParser(description="drawing of the liver-crop cascade")
    p.add_argument("--dpi", type=int, default=100)
    a = p.parse_args()
    out = Path(ARCH_DIR) / "nifti"
    out.mkdir(parents=True, exist_ok=True)
    draw(out / "liver_crop_cascade.png", a.dpi)


if __name__ == "__main__":
    main()
