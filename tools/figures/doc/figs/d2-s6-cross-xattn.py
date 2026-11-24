"""S6 (D3), Henry's decision of 2026-11-24: cross-attention starts from TWO different X matrices, drawn as two figures on
two slides.  X_target (the German being written, 6 x 4) makes Q through W_Q; X_source (the English being read, 5 x 4)
makes K and V through W_K and W_V.  Numbers: d2_s6_xattn_nums (new toy numbers, three different non-identity projections).
Day 1 S2 matrix-multiplication look: X left, W above the product; the product's cells start plain WHITE and fill in one
ROW per click; the dims arrive on the last click.  Colours: Q, W_Q blue; K, W_K ochre; V, W_V teal; X neutral grey.
  q  (target side)  frames 1 inputs and W_Q, Q empty; 2..7 row 1..6 of Q; 8 dims      -> d2-s6-cross-xq-1..8.png
  kv (source side)  frames 1 inputs, W_K, W_V, K and V empty; 2..6 row 1..5 of K and V; 7 dims -> d2-s6-cross-xkv-1..7.png"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
from d2_s5_attn_common import Canvas, QC, KC, VC, INK, OUT, it, num, cell, frame_box, tint, SRC, TGT, CELL_EC
from d2_s6_xattn_nums import XS, XT, WQ_X, WK_X, WV_X, Q_X, K_X, V_X

CWD, CH = 84, 74
FN = 29
XG = tint("#9a9a9a", 0.25)                 # X matrices: neutral grey
HT = 1040
Y_TOP = 130                                # top of the W row
Y_BOT = Y_TOP + 4 * CH + 100               # top of the X / product rows
X0 = 320                                   # left edge of X (room for the words)
XW = X0 + 4 * CWD + 70                     # first W / product column block
XW2 = XW + 3 * CWD + 150                   # second one (V)
DIM = "#7a7a7a"


def grid(c, x, y, M, fc, rows=None):
    """Matrix M at (x, y); rows = set of rows filled (None: all); the other rows are plain white."""
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if rows is None or i in rows:
                cell(c, x + j * CWD, y + i * CH, CWD, CH, fc, ec=CELL_EC)
                c.text(x + (j + .5) * CWD, y + (i + .5) * CH, num(M[i, j], 0), fs=FN, z=7)
            else:
                cell(c, x + j * CWD, y + i * CH, CWD, CH, "white", ec="#c4c4c4")


def side(c, X, words, blocks, filled, live, dims):
    """X at the left, each (name, W, P, colour, x) block: W on top, product P below it."""
    n = X.shape[0]
    c.text(X0 + 2 * CWD, Y_BOT - 44, rf"$\mathbf{{X}}_{{\mathrm{{{ 'target' if n == 6 else 'source'}}}}}$", fs=36)
    grid(c, X0, Y_BOT, X, XG)
    for i, w in enumerate(words):
        c.text(X0 - 18, Y_BOT + (i + .5) * CH, it(w), fs=29, ha="right", color=INK if live in (None, i) else "#555")
    for nm, Wm, P, col, x in blocks:
        c.text(x + 1.5 * CWD, Y_TOP - 44, rf"$\mathbf{{W}}_{{{nm}}}$", fs=36, color=col)
        grid(c, x, Y_TOP, Wm, tint(col, 0.3))
        c.text(x + 1.5 * CWD, Y_BOT - 44, rf"$\mathbf{{{nm}}}$", fs=36, color=col)
        grid(c, x, Y_BOT, P, tint(col, 0.38), rows=filled)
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
