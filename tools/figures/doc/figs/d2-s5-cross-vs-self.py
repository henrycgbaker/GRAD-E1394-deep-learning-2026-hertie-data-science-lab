"""S5: cross-attention and self-attention are the SAME picture with different sources plugged in.
Each panel: a left source -> W_Q -> Q (one row per query), a top source -> W_K -> K^T (one column per key) and
-> W_V -> V (one row per key), the weights A where query rows meet key columns (plum tints, rows sum to 1), and the
output O on the right (one row per query).
  cross-attention: queries from the decoder states (das Gericht hob das Verbot auf), keys and values from the
                   encoder states (the court overturned the ban): two different sequences.  A = the weights of
                   d2-s5-attention-per-step (computed from the same ENC / DEC numbers).
  self-attention:  queries, keys and values all from the SAME sequence X (the court overturned the ban), through
                   W_Q, W_K.  This panel has its own toy X (d = 5: is-article, is-noun, is-verb, and a 2-d position
                   code cos/sin(0.6 p)) and projections (d_k = 4), chosen so the weights show a readable pattern:
                   each "the" -> its noun, court -> overturned, overturned -> court and ban, ban -> overturned.
                   (Not the vectors of d2-s5-self-attention-it, which stay as they are.)
  causal (teaser): the same self-attention with the upper triangle masked: each token sees itself and earlier ones.
Frames: 1 cross -> 2 the same layout, sources replaced by X -> 3 self-attention -> 4 + causal teaser.
Writes d2-s5-cross-vs-self-1..4.png, d2-s5-cross-vs-self.gif, d2-s5-cross-vs-self.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from d2_s5_attn_common import (Anim, QC, KC, VC, AC, INK, MUTED, DARK, OUTG, W, it, ghost, cell, frame_box, arr,
                               softmax, wfill, tint, SRC, TGT, ENC, DEC)

A_CROSS = softmax(DEC @ ENC.T / np.sqrt(3))
# self-attention toy for "the court overturned the ban": x = (article, noun, verb, cos 0.6p, sin 0.6p)
POS = np.round([[np.cos(0.6 * p), np.sin(0.6 * p)] for p in range(5)], 1)
X_SA = np.hstack([np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0]]), POS])
WQ_SA = np.array([[3, 0, 0, 0],          # an article looks for a noun
                  [0, 5, 0, 0],          # a noun looks for a verb
                  [6, 0, 0, 0],          # a verb looks for nouns
                  [0, 0, 1.7, 1.1],      # position code turned one step ahead: "the next word"
                  [0, 0, -1.1, 1.7]])
WK_SA = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])   # d_k = 4
S_SELF = (X_SA @ WQ_SA) @ (X_SA @ WK_SA).T / np.sqrt(4)
A_SELF = softmax(S_SELF)
mask = np.triu(np.ones((5, 5), bool), 1)
A_CAUSAL = softmax(np.where(mask, -np.inf, S_SELF))

WD, HT = 2660, 1060
AW, AH, U = 70, 56, 30            # weight cell width / height, one entry of a projected vector
PANEL_W = 1030


def src_box(c, x, y, w, h, label, hl=False, color="#9a9a9a"):
    c.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=16", fc="#f6f6f6",
                                  ec=INK if hl else color, lw=4.5 if hl else 2.2, zorder=1))
    c.text(x + w / 2, y - 26, label, fs=23, color=INK if hl else DARK)


def panel(c, ox, kind, fill=True, hl_src=False, scale=1.0):
    """kind: 'cross' | 'self'.  fill=False draws the same layout with A and O still empty."""
    cross = kind == "cross"
    rows = TGT if cross else SRC
    cols = SRC
    n, m = len(rows), len(cols)
    A = A_CROSS if cross else A_SELF
    title = W("cross-attention") if cross else W("self-attention")
    c.text(ox + PANEL_W / 2, 40, title, fs=30)
    QX = ox + 330
    AX = QX + 3 * U + 18
    OX = AX + m * AW + 70
    BY = 520                                   # top of the query band
    KY = BY - 18 - 3 * U
    VY = BY - 18 - m * U
    # top source: words over the key columns
    lab_top = (W("encoder states") + r" $h_j$") if cross else (r"$X$" + W(": the sentence"))
    src_box(c, AX - 14, 120, m * AW + 28, 196, lab_top, hl=hl_src)
    for j, w in enumerate(cols):
        c.ax.text(AX + (j + 0.5) * AW - 6, 306, it(w), fontsize=19.5, rotation=47, ha="left", va="bottom",
                  rotation_mode="anchor", color=INK, zorder=6)
    # left source: words beside the query rows
    lab_left = (W("decoder states") + r" $s$") if cross else r"$X$"
    src_box(c, ox + 4, BY - 10, 222, n * AH + 20, "", hl=hl_src)
    c.text(ox + 6, BY - 36, lab_left, fs=22, color=INK if hl_src else DARK, ha="left")
    for i, w in enumerate(rows):
        c.text(ox + 214, BY + (i + 0.5) * AH, it(w), fs=20.5, ha="right")
    # projections
    arr(c, (ox + 232, BY + n * AH / 2), (QX - 8, BY + n * AH / 2), color="#808080", lw=3.4)
    c.text((ox + 232 + QX) / 2, BY + n * AH / 2 + 34, r"$W_Q$", fs=23, color=QC)
    arr(c, (AX + 1.5 * AW, 322), (AX + 1.5 * AW, KY - 6), color="#808080", lw=3.4)
    c.text(AX + 1.5 * AW + 14, (322 + KY) / 2, r"$W_K$", fs=22, color=KC, ha="left")
    arr(c, (AX + m * AW + 20, 190), (OX + 1.5 * U, VY - 8), color="#808080", lw=3.4, rad=-0.35)
    c.text(OX + 1.5 * U + 10, 250, r"$W_V$", fs=22, color=VC, ha="left")
    # Q, K^T, V blocks (schematic: tinted cells, no numbers)
    for i in range(n):
        for k in range(3):
            cell(c, QX + k * U, BY + i * AH, U, AH, tint(QC, 0.42))
    for k in range(3):
        for j in range(m):
            cell(c, AX + j * AW, KY + k * U, AW, U, tint(KC, 0.42))
    for j in range(m):
        for k in range(3):
            cell(c, OX + k * U, VY + j * U, U, U, tint(VC, 0.42))
    c.text(QX + 1.5 * U, BY + n * AH + 34, r"$\mathbf{Q}$", fs=24, color=QC)
    c.text(AX - 14, KY + 1.5 * U, r"$\mathbf{K}^{\top}$", fs=24, color=KC, ha="right")
    c.text(OX + 3 * U + 16, VY + m * U / 2, r"$\mathbf{V}$", fs=24, color=VC, ha="left")
    # A and O
    for i in range(n):
        for j in range(m):
            if fill:
                cell(c, AX + j * AW, BY + i * AH, AW, AH, wfill(A[i, j], 0.6), ec="white", lw=2)
            else:
                ghost(c, AX + j * AW, BY + i * AH, AW, AH)
        for k in range(3):
            if fill:
                cell(c, OX + k * U, BY + i * AH, U, AH, OUTG)
            else:
                ghost(c, OX + k * U, BY + i * AH, U, AH)
    c.text(AX + m * AW / 2, BY + n * AH + 34, W("weights") + r" $\mathbf{A}$", fs=24, color=AC)
    c.text(AX + m * AW / 2, BY + n * AH + 74, W("rows sum to 1"), fs=20, color=MUTED)
    c.text(OX + 1.5 * U, BY + n * AH + 34, r"$\mathbf{O}$", fs=24)
    # what plays which role, in words
    who = (W("queries: decoder · keys, values: encoder") if cross else W("queries, keys, values: all from") + r" $X$")
    c.text(ox + PANEL_W / 2, HT - 46, who, fs=21, color=DARK)


def causal(c, ox):
    n = 5
    cw = 54
    AX, BY = ox + 175, 520
    c.text(ox + 220, 40, W("causal self-attention"), fs=26)
    for j, w in enumerate(SRC):
        c.ax.text(AX + (j + 0.5) * cw, 500, it(w), fontsize=19, rotation=55, ha="left", va="bottom",
                  rotation_mode="anchor", color=INK, zorder=6)
    for i, w in enumerate(SRC):
        c.text(AX - 14, BY + (i + 0.5) * AH, it(w), fs=20, ha="right")
        for j in range(n):
            if mask[i, j]:
                c.ax.add_patch(Rectangle((AX + j * cw, BY + i * AH), cw, AH, fc="#f3f3f3", ec="white", lw=2,
                                         hatch="///", zorder=2))
                c.ax.add_patch(Rectangle((AX + j * cw, BY + i * AH), cw, AH, fc="none", ec="#d8d8d8", lw=0.8,
                                         zorder=2))
            else:
                cell(c, AX + j * cw, BY + i * AH, cw, AH, wfill(A_CAUSAL[i, j], 0.6), ec="white", lw=2)
    c.text(AX + n * cw / 2, BY + n * AH + 34, W("weights") + r" $\mathbf{A}$", fs=22, color=AC)
    c.text(AX + n * cw / 2, BY + n * AH + 76, W("upper triangle masked"), fs=20, color=MUTED)
    c.text(ox + 220, HT - 46, W("no looking ahead"), fs=21, color=DARK)


X_CROSS, X_SELF, X_CAUSAL = 0, 1040, 2120


def divider(c, x):
    c.ax.plot([x, x], [90, HT - 100], color="#dddddd", lw=2, zorder=1)


def f1(c):
    panel(c, X_CROSS, "cross")


def f2(c):
    panel(c, X_CROSS, "cross", hl_src=True)
    divider(c, X_SELF - 5)
    panel(c, X_SELF, "self", fill=False, hl_src=True)


def f3(c):
    panel(c, X_CROSS, "cross")
    divider(c, X_SELF - 5)
    panel(c, X_SELF, "self")


def f4(c):
    f3(c)
    divider(c, X_CAUSAL - 30)
    causal(c, X_CAUSAL)


if __name__ == "__main__":
    an = Anim("d2-s5-cross-vs-self", WD, HT)
    an.add(f1, 2800)
    an.blend_to(f2)
    an.add(f2, 2600)
    an.blend_to(f3)
    an.add(f3, 2800)
    an.blend_to(f4)
    an.add(f4, 4200)
    an.write_gif()
    an.static(f4)
    an.sheet(cols=2, width=1300)
    print("cross\n", A_CROSS.round(2), "\nself\n", A_SELF.round(2), "\ncausal\n", A_CAUSAL.round(2))
