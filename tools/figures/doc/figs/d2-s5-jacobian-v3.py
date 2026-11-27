"""v3 (Henry, 2026-11-26): the original look (not C3), rebuilt to follow the slide's click-through, one frame per click.
Same network and numbers as d2-s5-jacobian.py (3 units, "the court overturned the ban").
   1  the full forward pass h_1 .. h_5, every step lit; no tables
   2  everything but the last link greyed out: the step "the" -> "ban" (h_4 -> h_5) lit
   3  input 1: h_{4,1} boxed (highlight only), its arrows dark; row 1 of the table fills
   4  input 2 as well (highlights add up); row 2 fills
   5  input 3 as well; row 3 fills: the whole table
   6  the table named: dh_5/dh_4 = J_5
   7  its size: 0.75 (largest singular value)
   8  the other single-step Jacobians, computed the same way, in one click: J_4, J_3, J_2 under h_3, h_2, h_1
      (every step lit again), each with its size
   9  walking back multiplies them, in a second row: dh_5/dh_3 = J_4 J_5, centred between its factors J_4 and J_5
  10  dh_5/dh_2 = J_3 J_4 J_5, between J_3 (above-left) and J_4 J_5 (to its right)
  11  dh_5/dh_1 = J_2 ... J_5, between J_2 and J_3 J_4 J_5: sizes 0.75, 0.54, 0.29, 0.18 along the row
Row vectors: J_t = dh_t/dh_{t-1} = W_hh diag(1 - h_t^2), row i = input h_{t-1,i}, column j = output h_{t,j}.
"size" = largest singular value. Colours: states grey (data), arrows and tables terracotta (W_hh).
Writes d2-s5-jacobian-v3-1..11.png, d2-s5-jacobian-v3.gif, d2-s5-jacobian-v3.png (= frame 11)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch
from d2_s5_attn_common import Anim, TERRA, INK, MUTED, DARK, W, it, num, cell, ghost, arr, tint

# ---- the network and its run (every number on the figure comes from here)
WORDS = ["the", "court", "overturned", "the", "ban"]
D = 3
W_HH = np.array([[0.5, -0.3, 0.2], [0.3, 0.6, -0.4], [-0.2, 0.4, 0.5]])
W_XH = np.array([[0.8, -0.4, 0.3], [-0.3, 0.7, 0.2], [0.4, 0.1, -0.6]])
X = np.array([[0.2, 0.1, 0.3], [0.9, -0.6, 0.2], [0.1, 0.3, -0.4], [0.2, 0.1, 0.3], [1.0, 0.1, -0.5]])
H = [np.zeros(D)]
for x in X:
    H.append(np.tanh(x @ W_XH + H[-1] @ W_HH))
H = np.array(H)                                        # H[t] = h_t, t = 0..5
J = {t: W_HH * (1 - H[t] ** 2)[None, :] for t in range(1, 6)}
PROD = {4: J[5]}                                       # PROD[k] = dh_5/dh_k
for k in (3, 2, 1):
    PROD[k] = J[k + 1] @ PROD[k + 1]
SIZE = {k: np.linalg.norm(P, 2) for k, P in PROD.items()}
NUDGE = 0.01
STEP = lambda h, x: np.tanh(x @ W_XH + h @ W_HH)      # noqa: E731
MOVE = [STEP(H[4] + NUDGE * np.eye(D)[i], X[4]) - H[5] for i in range(D)]
for i in range(D):                                     # the moves shown must give the table's rows
    assert np.allclose(np.round(MOVE[i] / NUDGE, 2), np.round(J[5][i], 2)), (MOVE[i] / NUDGE, J[5][i])


JS = {t: np.linalg.norm(J[t], 2) for t in range(2, 6)}
MOVES = [MOVE[i] for i in range(D)]

# ---- layout (the original look)
WC, HC = 2400, 1500
XS = [200, 645, 1090, 1535, 1980]                      # column of h_1..h_5
CW, CH = 150, 66                                       # state cells (vertical: unit 1 on top)
Y_WORD, Y_C1 = 95, 175
Y_LAB = Y_C1 + D * CH + 40
TW, TH = 120, 62
Y_T1 = 560                                             # row 1: single-step Jacobians
Y_P = {k: 1080 for k in (1, 2, 3)}                     # products: one row, each between its factors' columns


def tfill(v):
    return tint(TERRA, 0.08 + 0.85 * min(abs(v) / 0.5, 1.0))


def state(c, k, lit):
    x0 = XS[k - 1] - CW / 2
    c.text(XS[k - 1], Y_WORD, it(WORDS[k - 1]), fs=26, color=MUTED if lit else "#b5b5b5")
    for i in range(D):
        cell(c, x0, Y_C1 + i * CH, CW, CH, "#e2e2e2" if lit else "#f1f1f1", ec="#8a8a8a" if lit else "#cfcfcf",
             lw=2.2)
        c.text(XS[k - 1], Y_C1 + i * CH + CH / 2, num(H[k][i], 2), fs=24, color=INK if lit else "#b0b0b0")
    c.text(XS[k - 1], Y_LAB, rf"$h_{{{k}}}$", fs=30, color=INK if lit else "#b0b0b0")


def step_arrows(c, k, lit, hot=()):
    """The 9 connections of step h_{k-1} -> h_k. hot: inputs whose arrows are dark (the rest pale)."""
    xa, xb = XS[k - 2] + CW / 2 + 10, XS[k - 1] - CW / 2 - 12
    for i in range(D):
        for j in range(D):
            ya, yb = Y_C1 + i * CH + CH / 2, Y_C1 + j * CH + CH / 2
            if not lit:
                col, lw = "#e4e4e4", 2.4
            elif not hot:
                col, lw = TERRA, 3.6
            else:
                col, lw = (TERRA, 4.6) if i in hot else (tint(TERRA, 0.3), 2.6)
            arr(c, (xa, ya), (xb, yb), color=col, lw=lw, head=22)


def grid(c, M, col, y0, rows=D, heads=False, lab=None, chain=None, size=None, xc=None, inline=False):
    """A 3 x 3 table centred under column col (or at xc); rows filled, the rest ghosts; labels underneath
    (inline: name and chain on one line)."""
    xc = XS[col - 1] if xc is None else xc
    x0 = xc - D * TW / 2
    for i in range(D):
        for j in range(D):
            xx, yy = x0 + j * TW, y0 + i * TH
            if i >= rows:
                ghost(c, xx, yy, TW, TH)
                continue
            cell(c, xx, yy, TW, TH, tfill(M[i, j]), ec="#8a8a8a", lw=1.8)
            c.text(xx + TW / 2, yy + TH / 2, num(M[i, j], 2), fs=19, color=INK)
    if heads:                                          # read cell by cell: name rows (inputs) and columns (outputs)
        for j in range(D):
            c.text(x0 + j * TW + TW / 2, y0 - 30, rf"$h_{{5,{j + 1}}}$", fs=22, color=DARK)
        for i in range(D):
            c.text(x0 + D * TW + 14, y0 + i * TH + TH / 2, rf"$h_{{4,{i + 1}}}$", fs=22, color=DARK, ha="left")
    yl = y0 + D * TH + 50
    if inline:
        c.text(xc - 6, yl, lab, fs=27, color=INK, ha="right")
        c.text(xc + 6, yl, chain, fs=27, color=TERRA, ha="left")
        c.text(xc, yl + 54, W("size ") + num(size, 2), fs=24, color=MUTED)
        return
    if lab:
        c.text(xc, yl, lab, fs=27, color=INK)
    if chain:
        c.text(xc, yl + 56, chain, fs=27, color=TERRA)
    if size is not None:
        c.text(xc, yl + (112 if chain else 56), W("size ") + num(size, 2), fs=24, color=MUTED)


def nudges(c, ins):
    """Highlight the inputs taken so far (boxed); no nudge size, no 'moves by' (Henry, 2026-11-26: just highlight)."""
    x4 = XS[3]
    for i in ins:
        c.ax.add_patch(FancyBboxPatch((x4 - CW / 2 - 4, Y_C1 + i * CH - 4), CW + 8, CH + 8,
                                      boxstyle="round,pad=0,rounding_size=6", fc="none", ec=INK, lw=4.2, zorder=6))


PX = {k: (XS[k - 1] + XS[k]) / 2 for k in (1, 2, 3)}   # dh_5/dh_k between columns k and k+1:
                                                       # under J_{k+1} (column k) and dh_5/dh_{k+1} (column k+1)


def feeds(c, k):
    """Into dh_5/dh_k: an arrow down from J_{k+1} (row 1, column k) and one from dh_5/dh_{k+1}
    (J_5 in row 1 for k = 3, else the product to its right in row 2)."""
    top = Y_P[k] - 14
    a1 = (XS[k - 1], Y_T1 + D * TH + 140)              # below J_{k+1}'s name and size
    arr(c, a1, (PX[k] - 50, top), color=TERRA, lw=3.4, head=22)
    if k == 3:
        a2 = (XS[3], Y_T1 + D * TH + 196)              # below J_5's three label lines
        arr(c, a2, (PX[k] + 50, top), color=TERRA, lw=3.4, head=22)
    else:
        y = Y_P[k] + D * TH / 2
        arr(c, (PX[k + 1] - D * TW / 2 - 8, y), (PX[k] + D * TW / 2 + 8, y), color=TERRA, lw=3.4, head=22)


CHAIN = {4: r"$= J_5$", 3: r"$= J_4\, J_5$", 2: r"$= J_3\, J_4\, J_5$", 1: r"$= J_2 \cdots J_5$"}


def frame(n):
    def f(c):
        focus = 2 <= n <= 7                           # only the last link lit
        for k in range(1, 6):
            state(c, k, lit=(k >= 4) if focus else True)
        for k in range(2, 6):
            hot = tuple(range(n - 2)) if (3 <= n <= 5 and k == 5) else ()
            step_arrows(c, k, lit=(k == 5) if focus else True, hot=hot)
        if 3 <= n <= 5:
            nudges(c, list(range(n - 2)))
        if n >= 3:                                     # J_5 under h_4, rows filling with the nudges
            grid(c, J[5], 4, Y_T1, rows=min(n - 2, D), heads=True,
                 lab=r"$\partial h_5 / \partial h_4$" if n >= 6 else None,
                 chain=CHAIN[4] if n >= 6 else None, size=JS[5] if n >= 7 else None)
        if n >= 8:                                     # the other single steps, J_t under h_{t-1}
            for t in (4, 3, 2):
                grid(c, J[t], t - 1, Y_T1, lab=rf"$J_{{{t}}}$", size=JS[t])
        if n >= 9:                                     # products walking back, second row
            for k in range(3, 3 - (n - 8), -1):
                feeds(c, k)
                grid(c, PROD[k], k, Y_P[k], lab=rf"$\partial h_5 / \partial h_{{{k}}}$", chain=CHAIN[k],
                     size=SIZE[k], xc=PX[k])
    return f


if __name__ == "__main__":
    a = Anim("d2-s5-jacobian-v3", WC, HC)
    for n, ms in zip(range(1, 12), (2200, 2200, 2600, 2200, 2200, 2000, 2000, 2600, 2400, 2400, 4200)):
        a.add(frame(n), ms)
    a.write_gif()
    a.static(frame(11))
    print("J sizes", {t: round(v, 2) for t, v in JS.items()}, "products", {k: round(v, 2) for k, v in SIZE.items()})
