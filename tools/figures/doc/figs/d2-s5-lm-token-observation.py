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

NAME = "d2-s5-lm-token-observation"
D, S = 10, 56
X0, Y0 = 340, 190
CW, CH = 1120, 600
PICK = 2                                     # 0-based: x_3 = 'overturned'


def draw(k):
    rng = np.random.default_rng(11)
    c = Canvas(CW, CH)
    T = len(SENT)
    faded = lambda g: 1 - 0.3 * (1 - g)                       # noqa: E731  greyed-out cell
    for t, w in enumerate(SENT):
        off = k == 1 and t != PICK                             # frame 1: everything but x_3 greyed out
        for j in range(D):
            g = 0.88 - 0.55 * abs(rng.uniform(-1, 1))
            g = faded(g) if off else g
            c.ax.add_patch(Rectangle((X0 + j * S, Y0 + t * S), S, S, fc=(g, g, g),
                                     ec="#d0d0d0" if off else "#8a8a8a", lw=1.4, zorder=2 if off else 3))
        c.text(X0 - 24, Y0 + t * S + S / 2, W(w), fs=30, ha="right", color="#c8c8c8" if off else INK)
    if k == 1:                                                 # one token: x_3, no X
        c.ax.add_patch(Rectangle((X0, Y0 + PICK * S), D * S, S, fc="none", ec=BLUE, lw=6, zorder=6))
        c.text(X0 + D * S + 26, Y0 + PICK * S + S / 2, rf"$\mathbf{{x}}_{{{PICK + 1}}}$", fs=34, color=BLUE,
               ha="left")
        c.text(X0 + D * S + 26, Y0 + PICK * S + S / 2 + 52, r"$1 \times d$", fs=26, color=MUTED, ha="left")
    if k == 2:                                                 # one observation: X
        c.text(X0 + D * S / 2, Y0 - 50, r"$\mathbf{X}$", fs=40, color=INK)
        c.ax.add_patch(Rectangle((X0, Y0), D * S, T * S, fc="none", ec=INK, lw=7, zorder=6))
        c.text(X0 + D * S / 2, Y0 + T * S + 55, r"$T \times d$", fs=32, color=MUTED)
    return c


if __name__ == "__main__":
    from d2_s6_common import snap, write_gif
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2)]
    draw(2).save(NAME, OUT)
    write_gif(frames, [2600, 3600], f"{NAME}.gif")
