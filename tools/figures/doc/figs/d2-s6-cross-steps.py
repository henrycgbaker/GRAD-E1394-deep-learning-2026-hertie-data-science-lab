"""S6 (D3), after Henry's comments of 2026-11-23: cross-attention step by step, one click per German word (no step
skipped), redrawn from d2-s5-attention-per-step (unchanged) with
  * (2026-11-24) new toy numbers with three non-identity projections, from d2_s6_xattn_nums (K = X_source W_K, V = X_source W_V, q = row of X_target W_Q);
  * keys and values as two separate matrices: K^T along the top (one column per English word), V top right (one row
    per English word). Both come from the English source, through different matrices: here K = X_source (W_K = I, so
    the weights are exactly those of the S5 figure) and V = X_source W_V;
  * no tag across the top, no "keys, values: ..." / "query: writing ..." captions, no step strip under the figure;
    names only (q, K^T, V, A, Z), the words, and the numbers.
Frames: 1..6 the step writing das, Gericht, hob, das, Verbot, auf (its row deposited in the heatmap below);
7 the finished heatmap, hob and auf both on overturned.
Writes d2-s6-cross-steps-1..7.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from d2_common import ACT
from d2_s6_xattn_nums import K_X, V_X, A_X, C_X, Q_X
from d2_s5_attn_common import (Canvas, QC, KC, VC, AC, INK, OUTG, OUT, W, it, num, ghost, cell, frame_box, matrix,
                               softmax, wfill, wtext, tint, SRC, TGT, ENC, DEC)

K_C = K_X
V_C = V_X
A = A_X
C = C_X
assert A[2].argmax() == 2 and A[5].argmax() == 2

WD, HT = 2500, 1215
CX = [760 + 210 * j for j in range(5)]
CW, CH = 204, 66
VW, VH = 116, 52
QW = 116
CWC = 130
QX = 240
XC = CX[-1] + CW / 2 + 90
Y_WORD, Y_K = 60, 100
Y_BASE = 560
Y_HM = 655
BAR_W, BAR_SCALE = 130, 300
FN = 21


def draw(c, t, final=False):
    for x, w in zip(CX, SRC):
        c.text(x, Y_WORD, it(w), fs=25, color=KC)
    for j, x in enumerate(CX):
        matrix(c, x - VW / 2, Y_K, K_C[j][:, None], VW, VH, color=KC, t=0.3, nd=1, fs=FN)
    c.text(CX[0] - VW / 2 - 24, Y_K + 1.5 * VH, r"$\mathbf{K}^{\top}$", fs=30, color=KC, ha="right")
    # V, top right: one row per English word
    yv = Y_K - 40
    matrix(c, XC, yv, V_C, CWC, VH * 0.86, color=VC, t=0.3, nd=1, fs=FN)
    for j, w in enumerate(SRC):
        c.text(XC + 3 * CWC + 16, yv + (j + .5) * VH * 0.86, it(w), fs=21, color=VC, ha="left")
    c.text(XC - 24, yv + 2.5 * VH * 0.86, r"$\mathbf{V}$", fs=30, color=VC, ha="right")
    # the live step
    c.ax.plot([CX[0] - 110, CX[-1] + 110], [Y_BASE, Y_BASE], color="#bbbbbb", lw=1.6, zorder=2)
    if t >= 1 and not final:
        i = t - 1
        matrix(c, QX, Y_BASE - VH, Q_X[i][None, :], QW, VH, color=QC, t=0.38, nd=1, fs=FN)
        c.text(QX + 1.5 * QW, Y_BASE - VH - 36, rf"$\mathbf{{q}}_{{\mathit{{{TGT[i]}}}}}$", fs=28, color=QC)
        for j, x in enumerate(CX):
            h = A[i, j] * BAR_SCALE
            cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, tint(AC, 0.75), ec="none", z=3)
            c.text(x, Y_BASE - h - 24, num(A[i, j], 2), fs=FN, color=AC, z=7)
        c.text((CX[0] + CX[-1]) / 2, Y_BASE + 36, r"$\mathrm{softmax}(\mathbf{q}\,\mathbf{K}^{\top} / \sqrt{3})$", fs=24, color=ACT)
        matrix(c, XC, Y_BASE - VH, C[i][None, :], CWC, VH, fills=lambda a, b: OUTG, nd=2, fs=FN)
        c.text(XC + 1.5 * CWC, Y_BASE - VH - 36, rf"$\mathbf{{z}}_{{\mathit{{{TGT[i]}}}}}$", fs=28)
    else:
        for x in CX:
            ghost(c, x - BAR_W / 2, Y_BASE - 30, BAR_W, 30)
    for i in range(6):
        y = Y_HM + i * CH
        c.text(QX - 20, y + CH / 2, it(TGT[i]), fs=24, ha="right", color=QC if i < t else "#c8c8c8")
        if i < t:
            matrix(c, QX, y, Q_X[i][None, :], QW, CH, color=QC, t=0.3, nd=1, fs=FN)
            for j, x in enumerate(CX):
                cell(c, x - CW / 2, y, CW, CH, wfill(A[i, j], 0.6), ec="white", lw=3)
                c.text(x, y + CH / 2, num(A[i, j], 2), fs=FN + 1, color=wtext(A[i, j], 0.6), z=7)
            matrix(c, XC, y, C[i][None, :], CWC, CH, fills=lambda a, b: OUTG, nd=2, fs=FN)
        else:
            for k in range(3):
                ghost(c, QX + k * QW, y, QW, CH)
                ghost(c, XC + k * CWC, y, CWC, CH)
            for x in CX:
                ghost(c, x - CW / 2, y, CW, CH)
    if 1 <= t and not final:
        frame_box(c, CX[0] - CW / 2, Y_HM + (t - 1) * CH, CX[-1] - CX[0] + CW, CH, INK, lw=4)
    if final:
        for i in (2, 5):
            frame_box(c, CX[2] - CW / 2, Y_HM + i * CH, CW, CH, INK, lw=4.5)
    yb = Y_HM + 6 * CH + 42
    c.text(QX + 1.5 * QW, yb, r"$\mathbf{Q}$", fs=28, color=QC)
    c.text((CX[0] + CX[-1]) / 2, yb, r"$\mathbf{A}$", fs=28, color=AC)
    c.text(XC + 1.5 * CWC, yb, r"$\mathbf{Z}$", fs=28)


if __name__ == "__main__":
    for t in range(1, 8):
        c = Canvas(WD, HT)
        draw(c, min(t, 6), final=t == 7)
        c.fig.savefig(os.path.join(OUT, f"d2-s6-cross-steps-{t}.png"), dpi=200, facecolor="white")
        plt.close(c.fig)
    print(A.round(2))
