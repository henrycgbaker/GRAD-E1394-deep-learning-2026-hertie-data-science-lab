"""d2-s5-lm-token-observation: one observation X (T x d) and one token x_t (1 x d). The matrix is the
"the court overturned the ban" of the embedding figure (T = 5, d = 10, grey data cells, same random rows).
  -1  the whole matrix outlined in blue: one observation, X, T x d
  -2  one row picked out in black: one token, x_3 (court is x_2; the third word is 'overturned'), 1 x d
Labels follow the matrix-figure convention: name on top (black), the picked row below it (coloured, indexed),
dimensions alone at the bottom (the picked row's 1 x d beside it). Words are row labels only."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, BLUE, W, SENT

NAME = "d2-s5-lm-token-observation"
D, S = 10, 56
X0, Y0 = 300, 190
CW, CH = 1080, 600
PICK = 2                                     # 0-based: x_3 = 'overturned'


def draw(k):
    rng = np.random.default_rng(11)
    c = Canvas(CW, CH)
    T = len(SENT)
    for t, w in enumerate(SENT):
        for j in range(D):
            g = 0.88 - 0.55 * abs(rng.uniform(-1, 1))
            c.ax.add_patch(Rectangle((X0 + j * S, Y0 + t * S), S, S, fc=(g, g, g), ec="#8a8a8a", lw=1.4, zorder=2))
        c.text(X0 - 24, Y0 + t * S + S / 2, W(w), fs=30, ha="right", color=INK)
    c.text(X0 + D * S / 2, Y0 - 90, r"$\mathbf{X}$", fs=40, color=INK)
    if k == 1:
        c.ax.add_patch(Rectangle((X0, Y0), D * S, T * S, fc="none", ec=BLUE, lw=7, zorder=6))
    if k == 2:
        c.ax.add_patch(Rectangle((X0, Y0 + PICK * S), D * S, S, fc="none", ec=INK, lw=6, zorder=6))
        c.text(X0 + D * S / 2, Y0 - 35, rf"$\mathbf{{x}}_{{{PICK + 1}}}$", fs=34, color=BLUE)
        c.text(X0 + D * S + 30, Y0 + PICK * S + S / 2, rf"$1 \times d$", fs=30, color=BLUE, ha="left")
    c.text(X0 + D * S / 2, Y0 + T * S + 55, rf"$T \times d = {T} \times {D}$", fs=32, color=MUTED)
    return c


if __name__ == "__main__":
    for k in (1, 2):
        draw(k).save(f"{NAME}-{k}", OUT)
    draw(2).save(NAME, OUT)
