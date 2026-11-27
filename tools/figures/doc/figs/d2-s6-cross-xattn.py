"""S6 (D3), Henry's decision of 2026-11-24: cross-attention starts from TWO different X matrices, drawn as two figures on
two slides.  X_target (the German being written, 6 x 4) makes Q through W_Q; X_source (the English being read, 5 x 4)
makes K and V through W_K and W_V.  Numbers: d2_s6_xattn_nums (new toy numbers, three different non-identity projections).
Day 1 S2 matrix-multiplication look: X left, W above the product; the product's cells start plain WHITE and fill in one
ROW per click; the dims arrive on the last click.  Colours: W_Q blue, W_K ochre, W_V teal (names Q, K, V in those colours); the data X, Q, K, V on the grey value scale
(2026-11-25: each matrix / its max |v|; numbers ink).
2026-11-25 C3 restyle (c3_style.py): square cells, mid-dark grid, thin frame, light shading; W_Q, W_K, W_V in their
colours; Q, K, V grey with a soft glow in the colour of the W that made them (name in that colour, lifted clear).
  q  (target side)  frames 1 inputs and W_Q, Q empty; 2..7 row 1..6 of Q; 8 dims      -> d2-s6-cross-xq-1..8.png
  kv (source side)  frames 1 inputs, W_K, W_V, K and V empty; 2..6 row 1..5 of K and V; 7 dims -> d2-s6-cross-xkv-1..7.png"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from d2_s5_attn_common import Canvas, QC, KC, VC, INK, OUT, it, num, cell, frame_box, tint, SRC, TGT, CELL_EC
from c3_style import block, glow, shade as c3shade, GRID as C3GRID, FRAME as C3FRAME
from matplotlib.patches import Rectangle
from d2_s6_xattn_nums import XS, XT, WQ_X, WK_X, WV_X, Q_X, K_X, V_X

CWD = CH = 80                              # C3: square cells
FN = 26
XG = tint("#9a9a9a", 0.25)                 # X matrices: neutral grey
HT = 1150
Y_TOP = 130                                # top of the W row
Y_BOT = Y_TOP + 4 * CH + 140               # top of the X / product rows
X0 = 320                                   # left edge of X (room for the words)
XW = X0 + 4 * CWD + 70                     # first W / product column block
XW2 = XW + 3 * CWD + 150                   # second one (V)
DIM = "#7a7a7a"


def dgrey(v, vmax):
    """Data cells are grey (2026-11-25, softened): v / max|v| of its matrix, g = 0.72 - 0.20 v (0.52 .. 0.92)."""
    g = 0.72 - 0.20 * float(np.clip(v / (vmax or 1.0), -1, 1))
    return "#%02x%02x%02x" % ((round(g * 255),) * 3)



def grid(c, x, y, M, fc, rows=None, glowc=None):
    """Matrix M at (x, y) in the C3 look. fc None = data (grey, by value), else the weight's colour.
    rows = set of rows filled (None: all); the other rows are dashed placeholders. glowc: halo for Q, K, V."""
    R, C = M.shape
    m = np.abs(M).max() or 1.0
    shown = range(R) if rows is None else sorted(rows)
    if glowc and len(shown):
        glow(c, x, y, C * CWD, R * CH, glowc)
    if fc is not None or rows is None or len(shown) in (0, R):
        block(c, x, y, M, weight=fc, S=CWD, scale=m, show=bool(len(shown)) or rows is None)
    else:
        for i in range(R):
            for j in range(C):
                if i in rows:
                    c.ax.add_patch(Rectangle((x + j * CWD, y + i * CH), CWD, CH, fc=c3shade(M[i, j] / m),
                                             ec=C3GRID, lw=1.6, zorder=2))
                else:
                    c.ax.add_patch(Rectangle((x + j * CWD, y + i * CH), CWD, CH, fc="white", ec="#c9c9c9", lw=1.2,
                                             ls=(0, (3, 3)), zorder=2))
        c.ax.add_patch(Rectangle((x, y), C * CWD, R * CH, fc="none", ec=C3FRAME, lw=1.9, zorder=4,
                                 joinstyle="miter"))
    for i in shown:
        for j in range(C):
            c.text(x + (j + .5) * CWD, y + (i + .5) * CH, num(M[i, j], 0), fs=FN, z=7)


def side(c, X, words, blocks, filled, live, dims):
    """X at the left, each (name, W, P, colour, x) block: W on top, product P below it."""
    n = X.shape[0]
    c.text(X0 + 2 * CWD, Y_BOT - 44, rf"$\mathbf{{X}}_{{\mathrm{{{ 'target' if n == 6 else 'source'}}}}}$", fs=36)
    grid(c, X0, Y_BOT, X, None)
    for i, w in enumerate(words):
        c.text(X0 - 18, Y_BOT + (i + .5) * CH, it(w), fs=29, ha="right", color=INK if live in (None, i) else "#555")
    for nm, Wm, P, col, x in blocks:
        c.text(x + 1.5 * CWD, Y_TOP - 44, rf"$\mathbf{{W}}_{{{nm}}}$", fs=36, color=col)
        grid(c, x, Y_TOP, Wm, col)                                          # learned weight: its colour
        c.text(x + 1.5 * CWD, Y_BOT - 62, rf"$\mathbf{{{nm}}}$", fs=36, color=col)
        grid(c, x, Y_BOT, P, None, rows=filled, glowc=col)                   # data made by W: grey + glow
        if live is not None:
            frame_box(c, x, Y_BOT + live * CH, 3 * CWD, CH, INK, lw=4)
        if dims:
            c.text(x + 3 * CWD + 14, Y_TOP + 2 * CH, r"$4 \times 3$", fs=23, color=DIM, ha="left")
            c.text(x + 1.5 * CWD, Y_BOT + n * CH + 34, rf"${n} \times 3$", fs=23, color=DIM)
    if live is not None:
        frame_box(c, X0, Y_BOT + live * CH, 4 * CWD, CH, INK, lw=4)
    if dims:
        c.text(X0 + 2 * CWD, Y_BOT + n * CH + 34, rf"${n} \times 4$", fs=23, color=DIM)


def draw_q(c, f):
    live = f - 2 if 2 <= f <= 7 else None
    side(c, XT, TGT, [("Q", WQ_X, Q_X, QC, XW)], set(range(min(max(f - 1, 0), 6))), live, f == 8)


def draw_kv(c, f):
    live = f - 2 if 2 <= f <= 6 else None
    side(c, XS, SRC, [("K", WK_X, K_X, KC, XW), ("V", WV_X, V_X, VC, XW2)], set(range(min(max(f - 1, 0), 5))), live,
         f == 7)


if __name__ == "__main__":
    for stem, fn, w, nf in (("q", draw_q, XW + 3 * CWD + 150, 8), ("kv", draw_kv, XW2 + 3 * CWD + 150, 7)):
        for f in range(1, nf + 1):
            c = Canvas(w, HT)
            fn(c, f)
            c.fig.savefig(os.path.join(OUT, f"d2-s6-cross-x{stem}-{f}.png"), dpi=200, facecolor="white")
            plt.close(c.fig)
    print("ok")
