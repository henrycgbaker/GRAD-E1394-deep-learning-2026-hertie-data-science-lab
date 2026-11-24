"""S6 (D1), after Henry's comments of 2026-11-23: the three variants of attention as three separate figures, each built
in three clicks, in the grammar of d2-s6-attention-variants (whose panels these redraw):
  1 who asks: the query source, W_Q and Q          2 who is looked at: the key/value source, W_K and K, W_V and V
  3 the weights A and the output Z
No titles, no "for reading / writing / translating", no shape notes inside the pictures (all slide text now).
  self    X = "the court overturned the ban" asks and is looked at; A = d2_s6_attn_common.A5
  causal  the same English sentence (was the German being written), scores + M: A = d2_s6_attn_common.AC5
  cross   X_target = the German being written asks; X_source = the English source is looked at, through W_K and W_V
          (two different matrices: K and V differ although both come from X_source); A as d2-s5-attention-per-step
Writes d2-s6-variant-{self,causal,cross}-{1,2,3}.png (one canvas per variant, all three the same size)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from d2_s5_attn_common import (Canvas, QC, KC, VC, AC, INK, MUTED, OUTG, W, it, cell, arr, wfill, tint, SRC,
                               TGT, ENC, DEC)
from d2_s6_attn_common import A5, AC5, SENT5, softmax
import numpy as np

from d2_s6_xattn_nums import A_X  # noqa: E402  (2026-11-24: the cross-attention toy numbers)
A_CROSS = A_X
FUT5 = np.triu(np.ones((5, 5), bool), 1)
PW, HT = 1180, 1040
AW, AH, U = 72, 58, 26
DQ = 4                                          # d_k = d_v = 4 (schematic cells)
BY = 560
MASKC = "#efefef"
GHC = "#e2e2e2"
SPEC = {
    "self": dict(rows=SENT5, cols=SENT5, A=A5, mask=None, top=r"$X$", left=r"$X$"),
    "causal": dict(rows=SENT5, cols=SENT5, A=AC5, mask=FUT5, top=r"$X$", left=r"$X$"),
    "cross": dict(rows=TGT, cols=SRC, A=A_CROSS, mask=None, top=r"$X_{\mathrm{source}}$",
                  left=r"$X_{\mathrm{target}}$"),
}


def src_box(c, x, y, w, h, color):
    c.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=16", fc="#f6f6f6", ec=color,
                                  lw=2.6, zorder=1))


def ghost(c, x, y, w, h):
    c.ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="#d6d6d6", lw=1.2, ls=(0, (3, 3)), zorder=2))


def panel(kind, stage):
    sp = SPEC[kind]
    c = Canvas(PW, HT)
    rows, cols, A, mask = sp["rows"], sp["cols"], sp["A"], sp["mask"]
    n, m = len(rows), len(cols)
    LX = 272
    QX = LX + 92
    AX = QX + DQ * U + 30
    ZX = AX + m * AW + 74
    KY = BY - 18 - DQ * U
    VY = BY - 18 - m * U
    kv = stage >= 2
    out = stage >= 3
    g = "#9a9a9a"
    # the source looked at (keys and values)
    src_box(c, AX - 12, 125, m * AW + 24, 225, g if kv else GHC)
    c.text(AX + m * AW / 2, 92, sp["top"], fs=28, color=INK if kv else "#c4c4c4")
    for j, w in enumerate(cols):
        c.ax.text(AX + (j + 0.5) * AW - 8, 334, it(w), fontsize=23, rotation=52, ha="left", va="bottom",
                  rotation_mode="anchor", color=INK if kv else "#c4c4c4", zorder=6)
    # the source that asks (queries)
    src_box(c, 10, BY - 10, LX - 10, n * AH + 20, g)
    c.text(16, BY - 40, sp["left"], fs=28, color=INK, ha="left")
    for i, w in enumerate(rows):
        c.text(LX - 12, BY + (i + 0.5) * AH, it(w), fs=24, ha="right")
    arr(c, (LX + 6, BY + n * AH / 2), (QX - 8, BY + n * AH / 2), color=QC, lw=3.6)
    c.text((LX + QX) / 2, BY + n * AH / 2 + 38, r"$W_Q$", fs=26, color=QC)
    for i in range(n):
        for k in range(DQ):
            cell(c, QX + k * U, BY + i * AH, U, AH, tint(QC, 0.42))
    c.text(QX + DQ * U / 2, BY + n * AH + 36, r"$\mathbf{Q}$", fs=28, color=QC)
    # keys and values
    if kv:
        arr(c, (AX + 1.5 * AW, 352), (AX + 1.5 * AW, KY - 6), color=KC, lw=3.6)
        c.text(AX + 1.5 * AW + 14, (352 + KY) / 2 + 4, r"$W_K$", fs=26, color=KC, ha="left")
        arr(c, (AX + m * AW + 14, 200), (ZX + DQ * U / 2, VY - 8), color=VC, lw=3.6, rad=-0.35)
        c.text(ZX + DQ * U / 2 + 34, 250, r"$W_V$", fs=26, color=VC, ha="left")
    for k in range(DQ):
        for j in range(m):
            (cell(c, AX + j * AW, KY + k * U, AW, U, tint(KC, 0.42)) if kv else ghost(c, AX + j * AW, KY + k * U, AW, U))
    for j in range(m):
        for k in range(DQ):
            (cell(c, ZX + k * U, VY + j * U, U, U, tint(VC, 0.42)) if kv else ghost(c, ZX + k * U, VY + j * U, U, U))
    c.text(AX - 14, KY + DQ * U / 2, r"$\mathbf{K}^{\top}$", fs=28, color=KC if kv else "#c4c4c4", ha="right")
    c.text(ZX + DQ * U + 14, VY + m * U / 2, r"$\mathbf{V}$", fs=28, color=VC if kv else "#c4c4c4", ha="left")
    # weights and output
    for i in range(n):
        for j in range(m):
            x, y = AX + j * AW, BY + i * AH
            if not out:
                ghost(c, x, y, AW, AH)
            elif mask is not None and mask[i, j]:
                c.ax.add_patch(Rectangle((x, y), AW, AH, fc=MASKC, ec="white", lw=2, zorder=2))
                c.text(x + AW / 2, y + AH / 2, r"$0$", fs=20, color="#b0b0b0", z=5)
            else:
                cell(c, x, y, AW, AH, wfill(A[i, j], 0.6), ec="white", lw=2)
        for k in range(DQ):
            (cell(c, ZX + k * U, BY + i * AH, U, AH, OUTG) if out else ghost(c, ZX + k * U, BY + i * AH, U, AH))
    c.text(AX + m * AW / 2, BY + n * AH + 36, r"$\mathbf{A}$", fs=28, color=AC if out else "#c4c4c4")
    c.text(ZX + DQ * U / 2, BY + n * AH + 36, r"$\mathbf{Z}$", fs=28, color=INK if out else "#c4c4c4")
    c.fig.savefig(os.path.join(HERE, f"d2-s6-variant-{kind}-{stage}.png"), dpi=200, facecolor="white")
    plt.close(c.fig)


if __name__ == "__main__":
    for kind in SPEC:
        for st in (1, 2, 3):
            panel(kind, st)
    print("variants: 3 x 3 frames")
