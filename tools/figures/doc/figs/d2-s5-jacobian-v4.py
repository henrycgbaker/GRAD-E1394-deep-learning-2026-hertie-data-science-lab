"""v4 (Henry, 2026-11-26): v3 redrawn for the slide, where it now runs across the full width.
"make the jacobian larger, also place the Jacobians themselves directly under their associated weights and scaled so
they are consistent across steps in alignment, then add the dh_n/dh_n that J_5 has to the other jacobians".
Same network, numbers and frame sequence as v3 (one frame per click):
   1  the full forward pass h_1 .. h_5, every step lit; no tables
   2  everything but the last link greyed out: the step "the" -> "ban" (h_4 -> h_5) lit
   3  input 1 only: h_{4,1} boxed and its outgoing weights dark; row 1 of the table fills, boxed
   4  input 2 only (input 1 back to normal); row 2 fills, boxed; row 1 stays filled but pale; row 3 still empty
   5  input 3 only; row 3 fills, boxed; rows 1-2 pale: the whole table
   6  the table named: dh_5/dh_4 = J_5 (all rows at full colour)
   7  its size: 0.75 (largest singular value)
   8  the other single-step Jacobians in one click, every step lit again: J_4, J_3, J_2, each under its own link
      (h_3 -> h_4, h_2 -> h_3, h_1 -> h_2), each named dh_t/dh_{t-1} = J_t, with its size
   9  walking back multiplies them, in a second row: dh_5/dh_3 = J_4 J_5, between its factors J_4 and J_5
  10  dh_5/dh_2 = J_3 J_4 J_5, between J_3 (above-left) and J_4 J_5 (to its right)
  11  dh_5/dh_1 = J_2 ... J_5, between J_2 and J_3 J_4 J_5: sizes 0.75, 0.54, 0.29, 0.18 along the row
Every table is one size (cells, font) and the four J's sit on one row, each centred under its link.
Canvas laid out for the slide (about 1050 px wide there): a table number comes out at about 14 px high.
Writes d2-s5-jacobian-v4-1..11.png (full canvas), d2-s5-jacobian-v4-top-1..8.png (the same frames cut above the
products band: the chain and the J row on the same pixels), d2-s5-jacobian-v4.gif, d2-s5-jacobian-v4.png (= frame 11)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
from d2_s5_attn_common import Anim, OUT, TERRA, INK, MUTED, DARK, W, it, num, cell, ghost, arr, tint, blend_white

# ---- the network and its run (every number on the figure comes from here; as v3)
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
JS = {t: np.linalg.norm(J[t], 2) for t in range(2, 6)}

# ---- layout: positions 0, 2, 4, 6, 8 = h_1 .. h_5; 1, 3, 5, 7 = the links (J_2 .. J_5 under them);
#      products dh_5/dh_k at 2k, between their factors
WC, HC = 2200, 952
U, X0 = 250, 95
XS = [X0 + 2 * U * i for i in range(5)]               # column of h_1..h_5
LX = {t: X0 + (2 * t - 3) * U for t in range(2, 6)}   # link h_{t-1} -> h_t, and J_t under it
PX = {k: X0 + 2 * k * U for k in (1, 2, 3)}           # dh_5/dh_k
CW, CH = 140, 50                                       # state cells (vertical: unit 1 on top)
Y_WORD, Y_C1 = 30, 60
Y_LAB = Y_C1 + D * CH + 30
TW, TH = 140, 60                                       # every table: one cell size, one font
FS_NUM = 22
Y_T = 302                                              # the J row
Y_P = 658                                              # the products row
TOP = 590                                              # the cut for the -top frames: above the products band
LAB_DY, SIZE_DY = 34, 84                               # label lines under a table


def tfill(v):
    return tint(TERRA, 0.08 + 0.85 * min(abs(v) / 0.5, 1.0))


def state(c, k, lit, hot=None):
    x0 = XS[k - 1] - CW / 2
    c.text(XS[k - 1], Y_WORD, it(WORDS[k - 1]), fs=24, color=MUTED if lit else "#b5b5b5")
    for i in range(D):
        cell(c, x0, Y_C1 + i * CH, CW, CH, "#e2e2e2" if lit else "#f1f1f1", ec="#8a8a8a" if lit else "#cfcfcf",
             lw=2.2)
        c.text(XS[k - 1], Y_C1 + i * CH + CH / 2, num(H[k][i], 2), fs=21, color=INK if lit else "#b0b0b0")
    if hot is not None:                                # the input being differentiated: boxed
        c.ax.add_patch(FancyBboxPatch((x0 - 4, Y_C1 + hot * CH - 4), CW + 8, CH + 8,
                                      boxstyle="round,pad=0,rounding_size=6", fc="none", ec=INK, lw=4.2, zorder=6))
    c.text(XS[k - 1], Y_LAB, rf"$\mathbf{{h}}_{{{k}}}$", fs=28, color=INK if lit else "#b0b0b0")


def step_arrows(c, k, lit, hot=None):
    """The 9 connections (W_hh) of step h_{k-1} -> h_k. hot: the input whose outgoing weights are dark."""
    xa, xb = XS[k - 2] + CW / 2 + 10, XS[k - 1] - CW / 2 - 12
    for i in range(D):
        for j in range(D):
            ya, yb = Y_C1 + i * CH + CH / 2, Y_C1 + j * CH + CH / 2
            if not lit:
                col, lw = "#e4e4e4", 2.4
            elif hot is None:
                col, lw = TERRA, 3.4
            else:
                col, lw = (TERRA, 4.6) if i == hot else (tint(TERRA, 0.25), 2.4)
            arr(c, (xa, ya), (xb, yb), color=col, lw=lw, head=20, z=3 if (hot is not None and i == hot) else 2)


def label2(c, xc, y, left, right, fs=23):
    """'left right' on one line, centred on xc: left in ink, right (the = J part) in terracotta."""
    r = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    ta = c.ax.text(0, y, left, fontsize=fs, color=INK, ha="left", va="center", zorder=7)
    tb = c.ax.text(0, y, right, fontsize=fs, color=TERRA, ha="left", va="center", zorder=7)
    wa = inv.transform(ta.get_window_extent(r))[:, 0]
    wb = inv.transform(tb.get_window_extent(r))[:, 0]
    gap = 0
    tot = (wa[1] - wa[0]) + gap + (wb[1] - wb[0])
    ta.set_x(xc - tot / 2)
    tb.set_x(xc - tot / 2 + (wa[1] - wa[0]) + gap)


def table(c, M, xc, y0, rows=D, pale=(), boxed=None, heads=False, lab=None, chain=None, size=None):
    """A 3 x 3 table centred on xc: rows < rows filled (those in pale washed out), the rest dashed placeholders;
    boxed: the row being filled; label 'lab chain' on one line underneath, its size under that."""
    x0 = xc - D * TW / 2
    for i in range(D):
        for j in range(D):
            xx, yy = x0 + j * TW, y0 + i * TH
            if i >= rows:
                ghost(c, xx, yy, TW, TH)
                continue
            fc = tfill(M[i, j])
            if i in pale:
                fc = blend_white(fc, 0.6)
            cell(c, xx, yy, TW, TH, fc, ec="#b0b0b0" if i in pale else "#8a8a8a", lw=1.8)
            c.text(xx + TW / 2, yy + TH / 2, num(M[i, j], 2), fs=FS_NUM, color="#8a8a8a" if i in pale else INK)
    if boxed is not None:
        c.ax.add_patch(Rectangle((x0 - 3, y0 + boxed * TH - 3), D * TW + 6, TH + 6, fc="none", ec=INK, lw=4.2,
                                 zorder=6))
    if heads:                                          # read cell by cell: rows = inputs, columns = outputs
        for j in range(D):
            c.text(x0 + j * TW + TW / 2, y0 - 24, rf"$h_{{5,{j + 1}}}$", fs=19, color=DARK)
        for i in range(D):
            c.text(x0 + D * TW + 12, y0 + i * TH + TH / 2, rf"$h_{{4,{i + 1}}}$", fs=19, color=DARK, ha="left")
    yb = y0 + D * TH
    if lab:
        label2(c, xc, yb + LAB_DY, lab, chain)
    if size is not None:
        c.text(xc, yb + SIZE_DY, W("size ") + num(size, 2), fs=21, color=MUTED)


def jlab(t):
    return rf"$\partial \mathbf{{h}}_{{{t}}} / \partial \mathbf{{h}}_{{{t - 1}}}$", rf"$= \mathbf{{J}}_{{{t}}}$"


CHAIN = {3: r"$= \mathbf{J}_4\, \mathbf{J}_5$", 2: r"$= \mathbf{J}_3\, \mathbf{J}_4\, \mathbf{J}_5$",
         1: r"$= \mathbf{J}_2 \cdots \mathbf{J}_5$"}


def feeds(c, k):
    """Into dh_5/dh_k: an arrow down from J_{k+1} (above-left) and one from dh_5/dh_{k+1}
    (J_5 above-right for k = 3, else the product to its right in the same row)."""
    y1, y2 = Y_T + D * TH + SIZE_DY + 32, Y_P - 10
    arr(c, (LX[k + 1] + 70, y1), (PX[k] - 80, y2), color=TERRA, lw=3.4, head=22)
    if k == 3:
        arr(c, (LX[5] - 70, y1), (PX[k] + 80, y2), color=TERRA, lw=3.4, head=22)
    else:
        y = Y_P + D * TH / 2
        arr(c, (PX[k + 1] - D * TW / 2 - 6, y), (PX[k] + D * TW / 2 + 6, y), color=TERRA, lw=3.4, head=22)


def frame(n):
    def f(c):
        focus = 2 <= n <= 7                           # only the last link lit
        hot = n - 3 if 3 <= n <= 5 else None          # the one input of h_4 being differentiated
        for k in range(1, 6):
            state(c, k, lit=(k >= 4) if focus else True, hot=hot if k == 4 else None)
        for k in range(2, 6):
            step_arrows(c, k, lit=(k == 5) if focus else True, hot=hot if k == 5 else None)
        if n >= 3:                                     # J_5 under the link h_4 -> h_5, rows filling one by one
            rows = min(n - 2, D)
            table(c, J[5], LX[5], Y_T, rows=rows, pale=range(hot) if hot is not None else (), boxed=hot,
                  heads=True, lab=jlab(5)[0] if n >= 6 else None, chain=jlab(5)[1], size=JS[5] if n >= 7 else None)
        if n >= 8:                                     # the other single steps, each under its own link
            for t in (4, 3, 2):
                table(c, J[t], LX[t], Y_T, lab=jlab(t)[0], chain=jlab(t)[1], size=JS[t])
        if n >= 9:                                     # products walking back, second row
            for k in range(3, 3 - (n - 8), -1):
                feeds(c, k)
                table(c, PROD[k], PX[k], Y_P, lab=rf"$\partial \mathbf{{h}}_5 / \partial \mathbf{{h}}_{{{k}}}$",
                      chain=CHAIN[k], size=SIZE[k])
    return f


if __name__ == "__main__":
    a = Anim("d2-s5-jacobian-v4", WC, HC)
    for n, ms in zip(range(1, 12), (2200, 2200, 2600, 2600, 2600, 2000, 2000, 2600, 2400, 2400, 4200)):
        a.add(frame(n), ms)
    a.write_gif()
    a.static(frame(11))
    for n, p in enumerate(a.stills[:8], 1):           # frames 1-8 without the products band, same pixels above it
        im = Image.open(p)
        im.crop((0, 0, im.width, round(im.height * TOP / HC))).save(os.path.join(OUT, f"d2-s5-jacobian-v4-top-{n}.png"))
    print("J sizes", {t: round(v, 2) for t, v in JS.items()}, "products", {k: round(v, 2) for k, v in SIZE.items()})
