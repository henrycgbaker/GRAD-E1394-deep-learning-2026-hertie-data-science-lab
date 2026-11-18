"""s2-new-column-steps: two animated versions of s1-new-column-rank (same 5 observations, same neuron w = (6, 6),
b = -8.4), split into two slides.
  s2-no-squash-steps-0..2 (+ .gif):  z = 6x1 + 6x2 - 8.4.  0: the table with z;  1: try to rebuild z from x1, x2 with
      a recipe a + b x1 + c x2 (least squares): it matches every row exactly (ticks);  2: so z is redundant
      (linearly dependent on x1, x2): it is greyed out and struck through.
  s2-squash-steps-0..2 (+ .gif):     h = sigma(z).  0: the table with h;  1: the best possible recipe a + b x1 + c x2
      misses (crosses, gaps shown);  2: no recipe works, so h is a new column (linearly independent): it stays.
Run: python s2-new-column-steps.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from nn_style import BLUE, MUTED
RED, INK, GREEN, GH = "#b3302f", "#111111", "#5f9c92", "#c8c8c8"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
w, b = np.array([6.0, 6.0]), -8.4
rows = np.array([(0.15, 0.20), (0.85, 0.30), (0.40, 0.90), (0.80, 0.90), (0.95, 0.75)])
X = np.column_stack([np.ones(len(rows)), rows])
z = rows @ w + b
h = 1 / (1 + np.exp(-z))


def fit(y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef, X @ coef


def frame(newcol, name, sub, col, step, stem, recipe_lbl, verdict):
    coef, yhat = fit(newcol)
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.set_xlim(0, 4.6); ax.set_ylim(-1.1, 7.2); ax.axis("off")
    hdr = [r"$x_1$", r"$x_2$", name, recipe_lbl]
    subs = [r"$\mathrm{income}$", r"$\mathrm{urban}$", sub, ""]
    gone = step == 2 and name == r"$z$"
    for j in range(4):
        if j == 3 and step == 0:
            continue
        c = INK if j < 2 else (col if j == 2 else MUTED)
        if j == 2 and gone:
            c = GH
        ax.text(0.5 + j * 1.15, 6.35, hdr[j], fontsize=20 if j < 3 else 15, ha="center", color=c)
        ax.text(0.5 + j * 1.15, 5.8, subs[j], fontsize=13, ha="center", color=MUTED if not (j == 2 and gone) else GH)
    for i, ((a, c2), v, f) in enumerate(zip(rows, newcol, yhat)):
        yy = 4.8 - i * 1.0
        for j, val in enumerate((a, c2, v)):
            ec = col if j == 2 else "#8a8a8a"
            tc = INK
            if j == 2 and gone:
                ec, tc = GH, GH
            ax.add_patch(Rectangle((0.05 + j * 1.15, yy - 0.42), 0.9, 0.84, fc="#f4f4f4" if j < 2 else "white",
                                   ec=ec, lw=2.2 if j == 2 else 1.4, ls=(0, (4, 3)) if (j == 2 and gone) else "-"))
            ax.text(0.5 + j * 1.15, yy, rf"${val:.2f}$", fontsize=17, ha="center", va="center", color=tc)
        if j == 2 and gone:
            ax.plot([0.05 + 2 * 1.15, 0.95 + 2 * 1.15], [yy, yy], color=GH, lw=2)
        if step >= 1:
            ok = abs(f - v) < 1e-9
            ax.add_patch(Rectangle((0.05 + 3 * 1.15, yy - 0.42), 0.9, 0.84, fc="white", ec=MUTED, lw=1.2,
                                   ls=(0, (3, 3))))
            ax.text(0.5 + 3 * 1.15, yy, rf"${f:.2f}$", fontsize=16, ha="center", va="center", color=MUTED)
            ax.text(1.02 + 3 * 1.15, yy, r"$\checkmark$" if ok else r"$\times$", fontsize=20, ha="left",
                    va="center", color=GREEN if ok else RED)
    if step >= 1:
        a0, b1, c1 = coef
        ax.text(0.5 + 3 * 1.15, 5.8, rf"${a0:+.1f} {b1:+.1f}x_1 {c1:+.1f}x_2$", fontsize=12, ha="center", color=MUTED)
    if step == 2:
        ax.text(2.3, -0.6, verdict, fontsize=16, ha="center", color=col)
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=200, facecolor="white")
    plt.close(fig)
    return os.path.join(OUT, stem + ".png")


def gif(paths, stem):
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims[0].save(os.path.join(OUT, stem + ".gif"), save_all=True, append_images=ims[1:],
                duration=[2200, 2600, 3500], loop=0)


pz = [frame(z, r"$z$", r"$6x_1 + 6x_2 - 8.4$", BLUE, s, f"s2-no-squash-steps-{s}",
            r"$\mathrm{rebuilt\ from}\ x_1, x_2$",
            r"$z\ \mathrm{is\ just\ a\ recipe\ of}\ x_1, x_2:\ \mathrm{nothing\ new,\ drop\ it}$") for s in range(3)]
ph = [frame(h, r"$h$", r"$\sigma(6x_1 + 6x_2 - 8.4)$", RED, s, f"s2-squash-steps-{s}",
            r"$\mathrm{best\ rebuild\ from}\ x_1, x_2$",
            r"$\mathrm{no\ recipe\ of}\ x_1, x_2\ \mathrm{gives}\ h:\ \mathrm{a\ genuinely\ new\ column}$") for s in range(3)]
gif(pz, "s2-no-squash-steps"); gif(ph, "s2-squash-steps")
print("wrote", pz + ph)
