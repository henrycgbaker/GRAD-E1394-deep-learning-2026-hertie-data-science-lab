"""S5: the same CROSS-attention at every decoder step (shown after self-attention; a tag across the top says so).  While writing "das Gericht hob das Verbot auf", the query
query (from the German written so far) changes at each step, so the weights over the five English words and the output
z change too.  Labels in the S6 grammar: queries "the German so far", keys and values "the English source", outputs Z
(the numbers are the decoder / encoder states DEC / ENC as before; no s_t' / h_j notation on the figure).
Each step's weights are deposited as a new row below; the last frame IS the attention heatmap (rows = output
words, columns = source words, rows sum to 1), with "hob" and "auf" both pointing at "overturned".
Same grammar as d2-s5-attention-one-query (step 3 here is that figure): query BLUE on the left, keys OCHRE along
the top, weights PLUM, contexts grey on the right.  Numbers: ENC / DEC in d2_s5_attn_common (computed, d_k = 3).
Writes d2-s5-attention-per-step-1..8.png, d2-s5-attention-per-step.gif, d2-s5-attention-per-step.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from d2_s5_attn_common import (Anim, QC, KC, AC, INK, MUTED, DARK, OUTG, W, it, num, ghost, cell, frame_box, matrix,
                               progress, softmax, wfill, wtext, tint, SRC, TGT, ENC, DEC)

A = softmax(DEC @ ENC.T / np.sqrt(3))
C = A @ ENC
assert A[2].argmax() == 2 and A[5].argmax() == 2

WD, HT = 2200, 1200
CX = [760 + 210 * j for j in range(5)]
CW, CH = 204, 66                        # heatmap cell
VW, VH = 116, 52                        # vector entry (keys)
QW = 116                                # query entry
CWC = 130                               # context entry (2 decimals)
QX = 240                                # query cells (live row and heatmap rows)
XC = CX[-1] + CW / 2 + 50               # context cells
Y_TAG, Y_WORD, Y_K = 34, 92, 132
Y_BASE = 566                            # baseline of the live bars
Y_HM = 624                              # top of the heatmap
BAR_W, BAR_SCALE = 130, 300
FN = 22                                 # numbers in cells
STEPS = TGT


def draw(c, t, final=False, static=False):
    """t: steps done so far (0..6); the live row shows step t (1-based), None for the final heatmap."""
    c.text(20, Y_TAG, r"$\mathbf{cross\text{-}attention}$" + W(":  the German being written looks at the English source"),
           fs=23, color=DARK, ha="left")
    for x, w in zip(CX, SRC):
        c.text(x, Y_WORD, it(w), fs=25)
    for j, x in enumerate(CX):
        matrix(c, x - VW / 2, Y_K, ENC[j][:, None], VW, VH, color=KC, t=0.3, nd=1, fs=FN)
    c.text(QX + 1.5 * QW, Y_K + 0.6 * VH, W("keys, values:"), fs=26, color=KC)
    c.text(QX + 1.5 * QW, Y_K + 1.5 * VH, W("the English source"), fs=23, color=DARK)
    c.text(QX + 1.5 * QW, Y_K + 2.35 * VH, W("fixed for every step"), fs=21, color=MUTED)
    # live row: step t
    c.ax.plot([CX[0] - 110, CX[-1] + 110], [Y_BASE, Y_BASE], color="#bbbbbb", lw=1.6, zorder=2)
    if t >= 1 and not final:
        i = t - 1
        matrix(c, QX, Y_BASE - VH, DEC[i][None, :], QW, VH, color=QC, t=0.38, nd=1, fs=FN)
        c.text(QX + 1.5 * QW, Y_BASE - VH - 34, W("query"), fs=26, color=QC)
        c.text(QX + 1.5 * QW, Y_BASE - VH - 86, W("writing") + " " + it(TGT[i]), fs=23, color=DARK)
        for j, x in enumerate(CX):
            h = A[i, j] * BAR_SCALE
            cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, tint(AC, 0.75), ec="none", z=3)
            c.text(x, Y_BASE - h - 24, num(A[i, j], 2), fs=FN, color=AC, z=7)
        matrix(c, XC, Y_BASE - VH, C[i][None, :], CWC, VH, fills=lambda a, b: OUTG, nd=2, fs=FN)
        c.text(XC + 1.5 * CWC, Y_BASE - VH - 34, rf"$z_{{\mathit{{{TGT[i]}}}}}$", fs=26)
    else:
        for j, x in enumerate(CX):
            ghost(c, x - BAR_W / 2, Y_BASE - 30, BAR_W, 30)
    if final:
        c.text((CX[0] + CX[-1]) / 2, Y_BASE - 130, W("the attention heatmap: one row per output word"), fs=26,
               color=DARK)
        c.text((CX[0] + CX[-1]) / 2, Y_BASE - 74, W("each row sums to 1"), fs=23, color=MUTED)
    # heatmap rows deposited so far (with their queries on the left and contexts on the right)
    for i in range(6):
        y = Y_HM + i * CH
        c.text(QX - 20, y + CH / 2, it(TGT[i]), fs=24, ha="right", color=INK if i < t else "#c8c8c8")
        if i < t:
            matrix(c, QX, y, DEC[i][None, :], QW, CH, color=QC, t=0.3, nd=1, fs=FN)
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
        y = Y_HM + (t - 1) * CH
        frame_box(c, CX[0] - CW / 2, y, CX[-1] - CX[0] + CW, CH, INK, lw=4)
    if final:
        for i in (2, 5):
            frame_box(c, CX[2] - CW / 2, Y_HM + i * CH, CW, CH, INK, lw=4.5)
    yb = Y_HM + 6 * CH + 40
    c.text(QX + 1.5 * QW, yb, W("queries: the German so far"), fs=23, color=QC)
    c.text((CX[0] + CX[-1]) / 2, yb, W("weights") + r" $\mathbf{A}$" + W(", rows sum to 1"), fs=24, color=AC)
    c.text(XC + 1.5 * CWC, yb, W("outputs") + r" $\mathbf{Z}$", fs=24)
    if not static:
        progress(c, STEPS + ["heatmap"], 6 if final else t - 1, HT - 92, w=296, fs=21)


if __name__ == "__main__":
    an = Anim("d2-s5-attention-per-step", WD, HT)
    for t in range(1, 7):
        an.add(lambda c, t=t: draw(c, t), 2000 if t != 3 else 2600)
    an.add(lambda c: draw(c, 6, final=True), 4200)
    an.write_gif()
    an.static(lambda c: draw(c, 6, final=True, static=True))
    an.sheet(cols=2, width=1050)
    print(A.round(2))
