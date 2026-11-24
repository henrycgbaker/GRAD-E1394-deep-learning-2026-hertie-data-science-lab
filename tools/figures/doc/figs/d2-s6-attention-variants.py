"""S6: one operation, three variants: self -> causal -> cross, drawn in ONE grammar on one canvas (replaces the
cross-first d2-s5-cross-vs-self for S6; that figure stays as it was).
Every panel: a top source -> W_K -> K^T (one column per key) and -> W_V -> V (one row per key); a left source -> W_Q
-> Q (one row per query); the weights A where query rows meet key columns (plum tints, rows sum to 1); the output Z
(one row per query).  Q, K, V are schematic (tinted cells, d_k = d_v = 2); the weight tints are computed:
  self    "the sentence X" = "the court overturned the ban", queries AND keys/values from X; A = d2_s6_attn_common.A5
          (the same small example as d2-s6-causal-mask-build); n x n, every cell may be used
  causal  "the German being written" = "das Gericht hob das Verbot auf", queries and keys/values from it, scores
          + M (-inf above the diagonal) -> lower-triangular A; tints from d2_s5_attn_common.DEC through the small
          integer projections WQ_DE, WK_DE below (picked so the pattern is not just the diagonal)
  cross   queries from the German being written, keys and values from the English source; A = softmax of DEC . ENC
          / sqrt(3), the weights of d2-s5-attention-per-step (n x m = 6 x 5)
Frames: 1 self; 2 + causal; 3 + cross; 4 all three with what differs called out under each panel
("who asks", "who is looked at", "who may be seen").
Writes d2-s6-attention-variants-1..4.png, .gif, .png (= frame 4) and d2-s6-attention-variants-table.png
(the same three rows in words, with a tiny weights-shape glyph per row)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from d2_s5_attn_common import (Anim, Canvas, QC, KC, VC, AC, INK, MUTED, DARK, OUTG, W, it, ghost, cell, arr,
                               softmax, wfill, tint, SRC, TGT, ENC, DEC, OUT)
from d2_s6_attn_common import A5, SENT5

WQ_DE = np.array([[1, 1], [1, -1], [1, 0]])
WK_DE = np.array([[-1, 1], [0, 1], [1, 0]])
FUT6 = np.triu(np.ones((6, 6), bool), 1)
A_CAUSAL = softmax(np.where(FUT6, -np.inf, (DEC @ WQ_DE) @ (DEC @ WK_DE).T / np.sqrt(2)))
from d2_s6_xattn_nums import A_X  # noqa: E402  (2026-11-24: the cross-attention toy numbers)
A_CROSS = A_X

WD, HT = 3300, 1440
PW = 1100                                   # panel width
AW, AH, U = 72, 58, 34                      # weight cell w / h, one entry of a projected vector
BY = 610                                    # top of the query band
X0 = {"self": 0, "causal": PW, "cross": 2 * PW}
MASKC = "#efefef"
SPEC = {
    "self": dict(title="self-attention", rows=SENT5, cols=SENT5, A=A5, mask=None,
                 top=W("the sentence") + r" $X$", left=r"$X$", same=True,
                 who=[r"$X$", r"$X$", W("everyone")], use=W("for reading")),
    "causal": dict(title="causal self-attention", rows=TGT, cols=TGT, A=A_CAUSAL, mask=FUT6,
                   top=W("the German being written") + r" $X$", left=r"$X$", same=True,
                   who=[r"$X$", r"$X$", W("itself and earlier")], use=W("for writing")),
    "cross": dict(title="cross-attention", rows=TGT, cols=SRC, A=A_CROSS, mask=None,
                  top=W("the English source"), left=W("the German being written"), same=False,
                  who=[W("the German"), W("the English"), W("all of the English")], use=W("for translating")),
}
ORDER = ["self", "causal", "cross"]


def src_box(c, x, y, w, h, color):
    c.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=16", fc="#f6f6f6", ec=color,
                                  lw=2.6, zorder=1))


def panel(c, kind):
    sp = SPEC[kind]
    ox = X0[kind]
    rows, cols, A, mask = sp["rows"], sp["cols"], sp["A"], sp["mask"]
    n, m = len(rows), len(cols)
    c.text(ox + PW / 2, 40, W(sp["title"]), fs=34)
    c.text(ox + PW / 2, 90, sp["use"], fs=26, color=AC if kind == "causal" else DARK)
    LX = ox + 272                               # right edge of the left source box
    QX = LX + 92
    AX = QX + 2 * U + 30
    ZX = AX + m * AW + 74
    KY = BY - 18 - 2 * U
    VY = BY - 18 - m * U
    # top source (keys and values come from here)
    top_col = "#9a9a9a"
    src_box(c, AX - 12, 175, m * AW + 24, 225, top_col)
    c.text(AX + m * AW / 2, 148, sp["top"], fs=25, color=INK)
    for j, w in enumerate(cols):
        c.ax.text(AX + (j + 0.5) * AW - 8, 384, it(w), fontsize=23, rotation=52, ha="left", va="bottom",
                  rotation_mode="anchor", color=INK, zorder=6)
    # left source (queries come from here)
    src_box(c, ox + 10, BY - 10, LX - ox - 10, n * AH + 20, top_col)
    if sp["same"]:
        c.text(ox + 16, BY - 40, sp["left"], fs=25, color=INK, ha="left")
    else:
        c.text(ox + 16, BY + n * AH + 44, W("the German"), fs=24, color=INK, ha="left")
        c.text(ox + 16, BY + n * AH + 84, W("being written"), fs=24, color=INK, ha="left")
    for i, w in enumerate(rows):
        c.text(LX - 12, BY + (i + 0.5) * AH, it(w), fs=24, ha="right")
    if sp["same"]:
        c.text(ox + 16, BY + n * AH + 44, W("the same") + r" $X$", fs=22, color=MUTED, ha="left")
    # projections
    arr(c, (LX + 6, BY + n * AH / 2), (QX - 8, BY + n * AH / 2), color="#808080", lw=3.4)
    c.text((LX + QX) / 2, BY + n * AH / 2 + 38, r"$W_Q$", fs=25, color=QC)
    arr(c, (AX + 1.5 * AW, 402), (AX + 1.5 * AW, KY - 6), color="#808080", lw=3.4)
    c.text(AX + 1.5 * AW + 14, (402 + KY) / 2 + 4, r"$W_K$", fs=25, color=KC, ha="left")
    arr(c, (AX + m * AW + 14, 250), (ZX + U, VY - 8), color="#808080", lw=3.4, rad=-0.35)
    c.text(ZX + U + 34, 300, r"$W_V$", fs=25, color=VC, ha="left")
    for i in range(n):
        for k in range(2):
            cell(c, QX + k * U, BY + i * AH, U, AH, tint(QC, 0.42))
    for k in range(2):
        for j in range(m):
            cell(c, AX + j * AW, KY + k * U, AW, U, tint(KC, 0.42))
    for j in range(m):
        for k in range(2):
            cell(c, ZX + k * U, VY + j * U, U, U, tint(VC, 0.42))
    c.text(QX + U, BY + n * AH + 36, r"$\mathbf{Q}$", fs=27, color=QC)
    c.text(AX - 14, KY + U, r"$\mathbf{K}^{\top}$", fs=27, color=KC, ha="right")
    c.text(ZX + 2 * U + 14, VY + m * U / 2, r"$\mathbf{V}$", fs=27, color=VC, ha="left")
    # weights and output
    for i in range(n):
        for j in range(m):
            if mask is not None and mask[i, j]:
                c.ax.add_patch(Rectangle((AX + j * AW, BY + i * AH), AW, AH, fc=MASKC, ec="white", lw=2, zorder=2))
                c.text(AX + (j + 0.5) * AW, BY + (i + 0.5) * AH, r"$0$", fs=20, color="#b0b0b0", z=5)
            else:
                cell(c, AX + j * AW, BY + i * AH, AW, AH, wfill(A[i, j], 0.6), ec="white", lw=2)
        for k in range(2):
            cell(c, ZX + k * U, BY + i * AH, U, AH, OUTG)
    c.text(AX + m * AW / 2, BY + n * AH + 36, W("weights") + r" $\mathbf{A}$", fs=26, color=AC)
    shape = rf"${n} \times {m}$" if kind == "cross" else rf"${n} \times {n}$"
    c.text(ZX + U, BY + n * AH + 36, r"$\mathbf{Z}$", fs=27)
    if mask is not None:
        c.text(AX + m * AW / 2, BY + n * AH + 80, shape + W(": scores") + r" $+\,M$" + W(", with") + r" $-\infty$",
               fs=22, color=MUTED)
        c.text(AX + m * AW / 2, BY + n * AH + 116, W("above the diagonal, so those weights are 0"), fs=22, color=MUTED)
    else:
        c.text(AX + m * AW / 2, BY + n * AH + 80, shape + W(", rows sum to 1"), fs=22, color=MUTED)


Y_CMP = 1220


def compare(c, kind, emph):
    """The three questions for one panel; emph: set of row indices that differ from self (in bold ink)."""
    ox = X0[kind]
    sp = SPEC[kind]
    heads = [W("who asks:"), W("who is looked at:"), W("who may be seen:")]
    for r, (h, v) in enumerate(zip(heads, sp["who"])):
        y = Y_CMP + r * 54
        c.text(ox + 470, y, h, fs=24, color=MUTED, ha="right")
        c.text(ox + 488, y, v, fs=25, color=AC if r in emph else INK, ha="left")
        if r in emph:
            c.ax.add_patch(FancyBboxPatch((ox + 482, y - 22), 560, 44, boxstyle="round,pad=0,rounding_size=10",
                                          fc=tint(AC, 0.12), ec="none", zorder=0))


def divider(c, x):
    c.ax.plot([x, x], [40, HT - 40], color="#dddddd", lw=2, zorder=1)


def frame(k):
    def f(c):
        for i, kind in enumerate(ORDER[:min(k, 3)]):
            if i:
                divider(c, X0[kind] - 4)
            panel(c, kind)
        if k >= 4:
            c.ax.plot([40, WD - 40], [Y_CMP - 60, Y_CMP - 60], color="#e4e4e4", lw=2, zorder=0)
            compare(c, "self", set())
            compare(c, "causal", {2})
            compare(c, "cross", {0, 1, 2})
    return f


def table():
    """The three variants in words, one row each, with the shape of their weights as a glyph."""
    c = Canvas(2700, 820)
    cols = [(60, W("variant")), (520, W("queries from")), (1020, W("keys, values from")),
            (1560, W("who may look at whom")), (2210, W("used for"))]
    rows = [("self", [W("the sentence") + r" $X$"], [r"$X$"], [W("everyone")], [W("reading")]),
            ("causal", [r"$X$"], [r"$X$"], [W("itself and earlier")], [W("writing")]),
            ("cross", [W("the German"), W("being written")], [W("the English"), W("source")],
             [W("all of the English")], [W("translating,"), W("conditioning")])]
    y0, rh = 130, 210
    for x, h in cols:
        c.text(x, 70, h, fs=28, color=MUTED, ha="left")
    c.ax.plot([40, 2660], [108, 108], color="#bbbbbb", lw=2.4)
    for r, (kind, *vals) in enumerate(rows):
        y = y0 + r * rh + rh / 2
        if r:
            c.ax.plot([40, 2660], [y0 + r * rh, y0 + r * rh], color="#e2e2e2", lw=1.6)
        nn, mm = (5, 5) if kind != "cross" else (6, 5)
        g = 26
        gx, gy = 300, y - nn * g / 2
        for i in range(nn):
            for j in range(mm):
                masked = kind == "causal" and j > i
                c.ax.add_patch(Rectangle((gx + j * g, gy + i * g), g, g, fc=MASKC if masked else tint(AC, 0.55),
                                         ec="white", lw=1.6, zorder=3))
        c.text(60, y, W(kind), fs=30, ha="left")
        for (x, _), lines in zip(cols[1:], vals):
            for k, ln in enumerate(lines):
                c.text(x, y + (k - (len(lines) - 1) / 2) * 56, ln, fs=27, ha="left",
                       color=AC if (x == 1560 and kind != "self") else INK)
    return c


if __name__ == "__main__":
    an = Anim("d2-s6-attention-variants", WD, HT)
    an.add(frame(1), 2800)
    an.add(frame(2), 3000)
    an.add(frame(3), 3000)
    an.add(frame(4), 5000)
    an.write_gif()
    an.static(frame(4))
    table().save("d2-s6-attention-variants-table", OUT)
    print("causal\n", A_CAUSAL.round(2), "\nself\n", A5.round(2))
