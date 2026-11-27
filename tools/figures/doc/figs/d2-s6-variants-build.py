"""S6 (D1), after Henry's comments of 2026-11-23: the three variants of attention as three separate figures, each built
in three clicks, in the grammar of d2-s6-attention-variants (whose panels these redraw):
  1 who asks: the query source, W_Q and Q          2 who is looked at: the key/value source, W_K and K, W_V and V
  3 the weights A and the output Z
No titles, no "for reading / writing / translating", no shape notes inside the pictures (all slide text now).
  self    X = "the court overturned the ban" asks and is looked at; A = d2_s6_attn_common.A5
  causal  the same English sentence (was the German being written), scores + M: A = d2_s6_attn_common.AC5
  cross   X_target = the German being written asks; X_source = the English source is looked at, through W_K and W_V
          (two different matrices: K and V differ although both come from X_source); A as d2-s5-attention-per-step
(2026-11-27, Henry: cross labels X_decoder / X_encoder instead of X_target / X_source.)
Writes d2-s6-variant-{self,causal,cross}-{1,2,3}.png (one canvas per variant, all three the same size).
2026-11-25 C3 restyle (c3_style.py): square cells; Q, K, V grey with glows in the colour of W_Q, W_K, W_V; A grey
(prob shading) with a plum glow; data shading illustrative (no values shown)."""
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
from c3_style import block, glow

from d2_s6_xattn_nums import A_X  # noqa: E402  (2026-11-24: the cross-attention toy numbers)
A_CROSS = A_X
FUT5 = np.triu(np.ones((5, 5), bool), 1)
PW, HT = 1180, 1000
AW, AH, U = 72, 58, 26
DQ = 4                                          # d_k = d_v = 4 (schematic cells)
BY = 560
MASKC = "#8f739b"   # (Henry, 2026-11-27: "make the mask clearer: full purple overlay with the 0s as white")
GHC = "#e2e2e2"
DATAG = OUTG                                   # 2026-11-25: data (Q, K, V, Z) grey; schematic cells, no values
SPEC = {
    "self": dict(rows=SENT5, cols=SENT5, A=A5, mask=None, top=r"$X$", left=r"$X$"),
    "causal": dict(rows=SENT5, cols=SENT5, A=AC5, mask=FUT5, top=r"$X$", left=r"$X$"),
    "cross": dict(rows=TGT, cols=SRC, A=A_CROSS, mask=None, top=r"$X_{\mathrm{encoder}}$",
                  left=r"$X_{\mathrm{decoder}}$"),
}


def src_box(c, x, y, w, h, color):
    c.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=16", fc="#f6f6f6", ec=color,
                                  lw=2.6, zorder=1))


def ghost(c, x, y, w, h):
    c.ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="#d6d6d6", lw=1.2, ls=(0, (3, 3)), zorder=2))


S3 = 40                                        # C3 (2026-11-25): one square cell size for every block


def panel(kind, stage):
    """C3 look: square cells, grey data with light (illustrative) shading; Q, K, V glow in the colour of W_Q, W_K,
    W_V; A prob-grey with a plum glow; masked weights (causal) pale with a 0; placeholders dashed."""
    sp = SPEC[kind]
    c = Canvas(PW, HT)
    rows, cols, A, mask = sp["rows"], sp["cols"], sp["A"], sp["mask"]
    n, m = len(rows), len(cols)
    S = S3
    rng = np.random.default_rng({"self": 1, "causal": 1, "cross": 2}[kind])
    QV, KV_, VV, ZV = (rng.uniform(-1, 1, sh) for sh in ((n, DQ), (DQ, m), (m, DQ), (n, DQ)))
    LX = 272
    QX = LX + 110
    AX = QX + DQ * S + 70
    ZX = AX + m * S + 100
    BY = 656
    KY = BY - 66 - DQ * S
    VY = BY - 66 - m * S
    BW = 5 * 72 + 24                              # the source box keeps its width (words need the room)
    BX = AX + m * S / 2 - BW / 2
    kv = stage >= 2
    out = stage >= 3
    g = "#9a9a9a"
    lt = "#c4c4c4"
    # the source looked at (keys and values)
    src_box(c, BX, 105, BW, 225, g if kv else GHC)
    c.text(AX + m * S / 2, 44, sp["top"], fs=28, color=INK if kv else lt)
    for j, w in enumerate(cols):
        c.ax.text(BX + 12 + (j + 0.5) * 72 - 8, 314, it(w), fontsize=23, rotation=52, ha="left", va="bottom",
                  rotation_mode="anchor", color=INK if kv else lt, zorder=6)
    # the source that asks (queries)
    src_box(c, 10, BY - 10, LX - 10, n * S + 20, g)
    c.text(16, BY - 66, sp["left"], fs=28, color=INK, ha="left")
    for i, w in enumerate(rows):
        c.text(LX - 12, BY + (i + 0.5) * S, it(w), fs=24, ha="right")
    arr(c, (LX + 6, BY + n * S / 2), (QX - 26, BY + n * S / 2), color=QC, lw=3.6)
    c.text((LX + QX - 20) / 2, BY + n * S / 2 - 40, r"$W_Q$", fs=26, color=QC)
    glow(c, QX, BY, DQ * S, n * S, QC)
    block(c, QX, BY, QV, S=S)
    c.text(QX + DQ * S / 2, BY + n * S + 50, r"$\mathbf{Q}$", fs=28, color=QC)
    # keys and values
    if kv:
        arr(c, (AX + m * S / 2, 334), (AX + m * S / 2, KY - 24), color=KC, lw=3.6)
        c.text(AX + m * S / 2 + 14, (334 + KY - 24) / 2 + 2, r"$W_K$", fs=26, color=KC, ha="left")
        arr(c, (BX + BW + 6, 180), (ZX + DQ * S / 2, VY - 26), color=VC, lw=3.6, rad=-0.4)
        c.text(ZX + DQ * S / 2 + 40, 230, r"$W_V$", fs=26, color=VC, ha="left")
        glow(c, AX, KY, m * S, DQ * S, KC)
        glow(c, ZX, VY, DQ * S, m * S, VC)
    block(c, AX, KY, KV_, S=S, show=kv)
    block(c, ZX, VY, VV, S=S, show=kv)
    c.text(AX - 26, KY + DQ * S / 2, r"$\mathbf{K}^{\top}$", fs=28, color=KC if kv else lt, ha="right")
    c.text(ZX + DQ * S + 26, VY + m * S / 2, r"$\mathbf{V}$", fs=28, color=VC if kv else lt, ha="left")
    # weights and output
    if out:
        glow(c, AX, BY, m * S, n * S, AC)
    block(c, AX, BY, np.where(mask, 0.0, A) if mask is not None else A, S=S, prob=True, show=out)
    if out and mask is not None:
        for i in range(n):
            for j in range(m):
                if mask[i, j]:
                    c.ax.add_patch(Rectangle((AX + j * S, BY + i * S), S, S, fc=MASKC, ec="white", lw=1.6,
                                             zorder=3))
                    c.text(AX + (j + .5) * S, BY + (i + .5) * S, r"$0$", fs=22, color="white", z=5)
        c.ax.add_patch(Rectangle((AX, BY), m * S, n * S, fc="none", ec="#2a2a2a", lw=1.9, zorder=4,
                                 joinstyle="miter"))
    block(c, ZX, BY, ZV, S=S, show=out)
    c.text(AX + m * S / 2, BY + n * S + 50, r"$\mathbf{A}$", fs=28, color=AC if out else lt)
    c.text(ZX + DQ * S / 2, BY + n * S + 50, r"$\mathbf{Z}$", fs=28, color=INK if out else lt)
    c.fig.savefig(os.path.join(HERE, f"d2-s6-variant-{kind}-{stage}.png"), dpi=200, facecolor="white")
    plt.close(c.fig)


if __name__ == "__main__":
    for kind in SPEC:
        for st in (1, 2, 3):
            panel(kind, st)
    print("variants: 3 x 3 frames")
