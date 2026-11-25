"""d2-s5-lm-token-observation: one observation X (T x d) and one token x_t (1 x d). The matrix is the
"the court overturned the ban" of the embedding figure (T = 5, d = 10, grey data cells, same random rows).
  -1  one row picked out in black: one token, x_3 (court is x_2; the third word is 'overturned'), 1 x d
  -2  the whole matrix outlined in blue: one observation, X, T x d
(token first, then observation, as the slide builds; d2-s5-lm-token-observation.gif plays both, .png = frame 2)
Labels follow the matrix-figure convention: name on top (black), the picked row below it (coloured, indexed),
dimensions alone at the bottom (the picked row's 1 x d beside it). Words are row labels only."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, BLUE, W, SENT
from c3_style import block, highlight

NAME = "d2-s5-lm-token-observation"
D, S = 10, 56
X0, Y0 = 340, 190
CW, CH = 1120, 600
PICK = 2                                     # 0-based: x_3 = 'overturned'


def draw(k):
    rng = np.random.default_rng(11)
    c = Canvas(CW, CH)
    T = len(SENT)
    vals = rng.uniform(-1, 1, (T, D))                         # same draw, row by row, as before
    block(c, X0, Y0, vals, S=S, scale=1.0)                    # C3: grey data block (c3_style)
    if k == 1:                                                 # fade the other rows: a white veil per run
        for a, b in ((0, PICK), (PICK + 1, T)):
            if b > a:
                ya = Y0 + a * S - (3 if a == 0 else -2)
                yb = Y0 + b * S + (3 if b == T else -2)
                c.ax.add_patch(Rectangle((X0 - 3, ya), D * S + 6, yb - ya, fc="white", ec="none", alpha=0.62,
                                         zorder=5))
    for t, w in enumerate(SENT):
        off = k == 1 and t != PICK                             # frame 1: everything but x_3 greyed out
        c.text(X0 - 24, Y0 + t * S + S / 2, W(w), fs=30, ha="right", color="#c8c8c8" if off else INK)
    if k == 1:                                                 # one token: x_3, no X
        highlight(c, X0, Y0 + PICK * S, 1, D, S=S, color=BLUE)
        c.text(X0 + D * S + 26, Y0 + PICK * S + S / 2, rf"$\mathbf{{x}}_{{{PICK + 1}}}$", fs=34, color=BLUE,
               ha="left")
        c.text(X0 + D * S + 26, Y0 + PICK * S + S / 2 + 52, r"$1 \times d$", fs=26, color=MUTED, ha="left")
    if k == 2:                                                 # one observation: X
        c.text(X0 + D * S / 2, Y0 - 50, r"$\mathbf{X}$", fs=40, color=INK)
        highlight(c, X0, Y0, T, D, S=S, color=INK)
        c.text(X0 + D * S / 2, Y0 + T * S + 55, r"$T \times d$", fs=32, color=MUTED)
    return c


if __name__ == "__main__":
    from d2_s6_common import snap, write_gif
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2)]
    draw(2).save(NAME, OUT)
    write_gif(frames, [2600, 3600], f"{NAME}.gif")
