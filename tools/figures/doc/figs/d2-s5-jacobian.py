"""S5: what a Jacobian is, on a 2-unit RNN run over "the court overturned the ban" (one canvas, 5 frames).

The network: d_h = 2, h_t = tanh(x_t W_xh + h_{t-1} W_hh), h_0 = 0, W_hh = the top-left 2 x 2 block of the S5
step figure's W_hh.  Row vectors, so the Jacobian of one step is J_t = dh_t/dh_{t-1} = W_hh diag(1 - h_t^2):
row i = which entry of h_{t-1} is nudged, column j = which entry of h_t moves.  Walking back multiplies them:
dh_5/dh_k = J_{k+1} ... J_5.  "size" = the largest singular value (the most a product can stretch a nudge).
   1  the chain h_1..h_5 (values); step h_4 -> h_5 lit.  Nudge h_{4,1} by +0.01: h_5 moves by (+0.0031, -0.0023);
      row 1 of the table fills (0.31, -0.23)
   2  nudge h_{4,2}: row 2 fills; the full table is J_5 = dh_5/dh_4, size 0.51
   3  one step further back: dh_5/dh_3 = J_4 J_5 under h_3, size 0.30
   4  dh_5/dh_2 = J_3 J_4 J_5, size 0.16
   5  dh_5/dh_1 = J_2 ... J_5, size 0.05
Colours: states grey (data), the step's arrows and the tables terracotta (W_hh, the recurrence); a cell's tint
grows with the size of its number.  All numbers computed here.
Writes d2-s5-jacobian-1..5.png, d2-s5-jacobian.gif, d2-s5-jacobian.png (= frame 5)."""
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

# ---- layout
WC, HC = 2400, 1000
XS = [200, 645, 1090, 1535, 1980]                      # column of h_1..h_5
CW, CH = 150, 66                                       # state cells (vertical: unit 1 on top)
Y_WORD, Y_C1 = 95, 175                                 # word; top of unit-1 cell
Y_LAB = Y_C1 + D * CH + 40                             # h_k label
TW, TH = 120, 62                                       # table cells
Y_T = 540                                              # top of the tables
Y_L1, Y_L2, Y_SZ = Y_T + D * TH + 50, Y_T + D * TH + 108, Y_T + D * TH + 170
GH_EC = "#d4d4d4"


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


def step_arrows(c, k, lit, hot=None):
    """The four connections of step h_{k-1} -> h_k.  hot: index of the nudged input (its two arrows dark)."""
    xa, xb = XS[k - 2] + CW / 2 + 10, XS[k - 1] - CW / 2 - 12
    for i in range(D):
        for j in range(D):
            ya, yb = Y_C1 + i * CH + CH / 2, Y_C1 + j * CH + CH / 2
            if not lit:
                col, lw = "#e4e4e4", 2.4
            elif hot is None:
                col, lw = TERRA, 3.6
            else:
                col, lw = (TERRA, 4.6) if i == hot else (tint(TERRA, 0.3), 2.6)
            arr(c, (xa, ya), (xb, yb), color=col, lw=lw, head=22)


def table(c, k, rows=3, labels=True):
    """dh_5/dh_k under column k; rows: how many rows are filled (the rest ghosts)."""
    P = PROD[k]
    x0 = XS[k - 1] - D * TW / 2
    for i in range(D):
        for j in range(D):
            xx, yy = x0 + j * TW, Y_T + i * TH
            if i >= rows:
                ghost(c, xx, yy, TW, TH)
                continue
            cell(c, xx, yy, TW, TH, tfill(P[i, j]), ec="#8a8a8a", lw=1.8)
            c.text(xx + TW / 2, yy + TH / 2, num(P[i, j], 2), fs=19, color=INK)
    if k == 4:                                         # the one table read cell by cell: name rows and columns
        for j in range(D):
            c.text(x0 + j * TW + TW / 2, Y_T - 30, rf"$h_{{5,{j + 1}}}$", fs=22, color=DARK)
        for i in range(D):
            c.text(x0 + D * TW + 14, Y_T + i * TH + TH / 2, rf"$h_{{4,{i + 1}}}$", fs=22, color=DARK, ha="left")
    if not labels:
        return
    chain = {4: r"$= J_5$", 3: r"$= J_4\, J_5$", 2: r"$= J_3\, J_4\, J_5$", 1: r"$= J_2 \cdots J_5$"}[k]
    c.text(XS[k - 1], Y_L1, rf"$\partial h_5 / \partial h_{{{k}}}$", fs=27, color=INK)
    c.text(XS[k - 1], Y_L2, chain, fs=27, color=TERRA)
    c.text(XS[k - 1], Y_SZ, W("size ") + num(SIZE[k], 2), fs=24, color=MUTED)


def walk(c, k):
    """Arrow from the table under h_{k+1} to the one under h_k: one more Jacobian, J_{k+1}."""
    xa = XS[k] - D * TW / 2 - 14
    xb = XS[k - 1] + D * TW / 2 + 14
    y = Y_T + D * TH / 2
    arr(c, (xa, y), (xb, y), color=TERRA, lw=4.2, head=26)
    c.text((xa + xb) / 2, y - 34, rf"$\times J_{{{k + 1}}}$", fs=24, color=TERRA)


def nudge(c, i):
    """Nudge h_{4,i} by +0.01 and show how h_5 moves."""
    x4, x5 = XS[3], XS[4]
    yi = Y_C1 + i * CH + CH / 2
    c.ax.add_patch(FancyBboxPatch((x4 - CW / 2 - 4, Y_C1 + i * CH - 4), CW + 8, CH + 8,
                                  boxstyle="round,pad=0,rounding_size=6", fc="none", ec=INK, lw=4.2, zorder=6))
    c.text(x4 - CW / 2 - 18, yi, r"$+0.01$", fs=26, color=INK, ha="right",
           bbox=dict(fc="white", ec="none", pad=2))
    for j in range(D):
        yj = Y_C1 + j * CH + CH / 2
        v = MOVE[i][j]
        s = f"{v:+.4f}".replace("-", "{-}")
        c.text(x5 + CW / 2 + 18, yj, rf"${s}$", fs=26, color=INK, ha="left")
    c.text(x4 - CW / 2 - 18, Y_C1 - 34, W("nudge"), fs=22, color=MUTED, ha="right")
    c.text(x5 + CW / 2 + 18, Y_C1 - 34, W("moves by"), fs=22, color=MUTED, ha="left")


def formal(c):
    """Frame 1: the step's Jacobian in one equation, with the numbers behind its first row."""
    x = XS[3] - 200
    c.text(700, Y_T + 70, r"$J_t = \dfrac{\partial h_t}{\partial h_{t-1}} = W_{hh}\,\mathrm{diag}(1 - h_t^2)$",
           fs=30, color=TERRA)


def frame(n):
    """n = 1..5 as in the docstring."""
    def f(c):
        back = {1: 4, 2: 4, 3: 3, 4: 2, 5: 1}[n]          # earliest state reached
        for k in range(1, 6):
            state(c, k, lit=k >= back)
        for k in range(2, 6):
            step_arrows(c, k, lit=k > back, hot=0 if (n == 2 and k == 5) else None)
        if n == 2:
            nudge(c, 0)
        if n == 1:
            formal(c)
        table(c, 4, rows=D, labels=True)
        for k in range(3, back - 1, -1):
            walk(c, k)
            table(c, k)
    return f


if __name__ == "__main__":
    a = Anim("d2-s5-jacobian", WC, HC)
    for n, ms in zip(range(1, 6), (3000, 3200, 2200, 2200, 4200)):
        a.add(frame(n), ms)
    a.write_gif()
    a.static(frame(5))
    pass
    print("h", np.round(H, 2).tolist())
    for k in (4, 3, 2, 1):
        print("P", k, np.round(PROD[k], 2).tolist())
    print("J5", np.round(J[5], 2).tolist(), "moves", [np.round(m, 3).tolist() for m in MOVE])
    print("sizes", {k: round(v, 2) for k, v in SIZE.items()}, "J sizes",
          {t: round(np.linalg.norm(J[t], 2), 2) for t in range(2, 6)})
