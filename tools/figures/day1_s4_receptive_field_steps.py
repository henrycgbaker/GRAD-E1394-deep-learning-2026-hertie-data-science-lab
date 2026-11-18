"""d1-s4-receptive-field-step-1, -2: the receptive-field pyramid (doc figure s4-receptive-field-3d) one layer at a time.

    .venv/bin/python tools/figures/day1_s4_receptive_field_steps.py

Same sheets, canvas and labels as the original, so the steps replace each other in place on the slide:
step 1 follows one unit of layer 1 (it sees 3 x 3 inputs), step 2 one unit of layer 2 (5 x 5); the original
figure, one unit of layer 3 (7 x 7), is the last step. Geometry copied from tools/figures/doc/figs/s4-receptive-field-3d.py.
Output: assets/figures/d1-s4-receptive-field-step-{1,2,3}.png, cropped to one common box (3 = the doc figure, cropped)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
OUT = Path(__file__).resolve().parents[2] / "assets" / "figures"
OCHRE, GOLDF, EDGE, MUTED, INK, FAINT = "#c9a24f", "#ecd9a8", "#9aa3ad", "#808080", "#111111", "#cfd4d9"
ex, ey = np.array([1.0, -0.22]), np.array([0.7, 0.42])
GAP = 4.2
sizes = [9, 7, 5, 3]


def pt(L, i, j):  # layer L, row i, col j (fractional ok); sheets centred on one axis
    n = sizes[L]
    off = (9 - n) / 2
    return np.array([0.0, L * GAP]) + (j + off) * ex * 0.62 + (9 - i - off) * ey * 0.62


def draw(top: int) -> None:
    """The pyramid under one unit of layer `top`; the sheets above it are drawn pale, without a region."""
    fig, ax = plt.subplots(figsize=(10, 9.5)); ax.set_aspect("equal"); ax.axis("off")
    regions = {L: ((sizes[L] - (2 * (top - L) + 1)) // 2,) * 2 + (2 * (top - L) + 1,) for L in range(top + 1)}
    for L in range(4):
        n = sizes[L]
        above = L > top
        for i in range(n):
            for j in range(n):
                on = not above and regions[L][0] <= i < regions[L][0] + regions[L][2] and regions[L][1] <= j < regions[L][1] + regions[L][2]
                fc = (OCHRE if L == top else GOLDF) if on else ("#eeeeee" if L == 0 else "white")
                q = [pt(L, i, j), pt(L, i, j + 1), pt(L, i + 1, j + 1), pt(L, i + 1, j)]
                ax.add_patch(Polygon(q, closed=True, fc=fc, ec=FAINT if above else EDGE, lw=0.9, zorder=2 + 4 * L))
        q = [pt(L, 0, 0), pt(L, 0, n), pt(L, n, n), pt(L, n, 0)]
        ax.add_patch(Polygon(q, closed=True, fc="none", ec=FAINT if above else INK, lw=1.6, zorder=3 + 4 * L))
        if not above:
            r0, c0, k = regions[L]
            q = [pt(L, r0, c0), pt(L, r0, c0 + k), pt(L, r0 + k, c0 + k), pt(L, r0 + k, c0)]
            ax.add_patch(Polygon(q, closed=True, fc="none", ec=OCHRE, lw=3, zorder=4 + 4 * L))
        names = ["input", "layer 1", "layer 2", "layer 3"]
        ax.text(*(pt(L, n / 2, 0) + np.array([-1.0, 0])), names[L], ha="right", va="center", fontsize=17, color=FAINT if above else MUTED)
        if L:
            ax.text(pt(0, 4.5, 9)[0] + 1.6, pt(L, n / 2, n / 2)[1],
                    "one unit sees " + f"${[3, 5, 7][L - 1]} \\times {[3, 5, 7][L - 1]}$" + " inputs", ha="left", va="center", fontsize=16,
                    color=INK if L == top else ("white" if above else MUTED))
        ax.text(*(pt(L, n, n) + np.array([0.3, -0.15])), f"${n} \\times {n}$", fontsize=14, color=FAINT if above else MUTED, ha="left", va="center")
    for L in range(top):  # pyramid edges: corners of each gold region to the corners of the gold region above
        r0, c0, k = regions[L]; R0, C0, K = regions[L + 1]
        for (a, b), (A, B) in zip(((r0, c0), (r0, c0 + k), (r0 + k, c0 + k), (r0 + k, c0)),
                                  ((R0, C0), (R0, C0 + K), (R0 + K, C0 + K), (R0 + K, C0))):
            p, q = pt(L, a, b), pt(L + 1, A, B)
            ax.plot([p[0], q[0]], [p[1], q[1]], color=OCHRE, lw=1.4, ls=(0, (4, 3)), zorder=30)
    ax.set_xlim(-3.2, 17); ax.set_ylim(-1.2, 3 * GAP + 3.0)
    fig.tight_layout()
    fig.savefig(OUT / f"d1-s4-receptive-field-step-{top}.png", dpi=220)
    plt.close(fig)


def crop_to_drawing(pad: int = 30) -> None:
    """The pyramid fills under half of its canvas: crop all three steps to one common box, so the slide shows it larger
    and the steps still replace each other in place. Step 3 is the doc figure itself (draw(3) reproduces it pixel for pixel)."""
    from PIL import Image, ImageChops

    ims = [Image.open(OUT / f"d1-s4-receptive-field-step-{k}.png").convert("RGB") for k in (1, 2)]
    ims.append(Image.open(OUT / "doc" / "figs" / "s4-receptive-field-3d.png").convert("RGB"))
    assert len({im.size for im in ims}) == 1, [im.size for im in ims]
    boxes = [ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox() for im in ims]
    w, h = ims[0].size
    box = (max(0, min(b[0] for b in boxes) - pad), max(0, min(b[1] for b in boxes) - pad),
           min(w, max(b[2] for b in boxes) + pad), min(h, max(b[3] for b in boxes) + pad))
    for k, im in zip((1, 2, 3), ims):
        im.crop(box).save(OUT / f"d1-s4-receptive-field-step-{k}.png")
    print("canvas", (w, h), "->", (box[2] - box[0], box[3] - box[1]))


if __name__ == "__main__":
    draw(1)
    draw(2)
    crop_to_drawing()
