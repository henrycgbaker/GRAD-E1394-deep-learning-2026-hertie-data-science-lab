"""S6: why query, key and value?  On the SAME canvas and layout as d2-s5-self-attention-it (its rows, columns and
labels are drawn by that script's own helpers, so a slide can swap between the two with nothing moving).
Numbers: d2_s5_attn_common.X9 (token vectors, d = 4) and WQ, WK, WV.
  1  no projections: score = x_it . x_j for all nine words (0.06, 0.30, 0.03, 0.06, 0.30, 0.10, 1.09, 0.20, 0.13)
  2  the problem: "it" matches itself best (1.09), "ban" and "court" only 0.30; and with no W_V what is passed on
     is x itself: what makes a match is also what is handed over
  3  with learned projections: q_it . k_j (0.68, 2.86, 1.33, 0.68, 4.30, 0.18, 0.75, 0.18, 2.05): "ban" wins;
     "it" asks a question its own key does not answer (0.75)
  4  the three roles named: query = what I look for, key = what I can be found by, value = what I hand over
Bars are scaled to their own largest score (the two panels' numbers are on different scales; the order is what
matters).  Writes d2-s6-why-three-roles-1..4.png, .gif, .png (= frame 4)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyBboxPatch
from d2_s5_attn_common import (Anim, QC, KC, VC, AC, INK, MUTED, DARK, GREY, W, it, num, ghost, cell, frame_box,
                               tint, SENT, X9, WQ, WK, WV)

spec = importlib.util.spec_from_file_location("sa_it", os.path.join(HERE, "d2-s5-self-attention-it.py"))
sa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sa)

I = SENT.index("it")
RAW = X9 @ X9[I]
QK = (X9 @ WQ)[I] @ (X9 @ WK).T
assert RAW.argmax() == I and QK.argmax() == SENT.index("ban")
Q, K, V = X9 @ WQ, X9 @ WK, X9 @ WV
CX, VW, VH = sa.CX, sa.VW, sa.VH
Y_BASE, BAR_H, BAR_W = 1110, 330, 120
Y_BAND = sa.Y_BAND


def bars(c, vals, label, sub, color, hl=(), note=None):
    c.ax.plot([CX[0] - 100, CX[-1] + 100], [Y_BASE, Y_BASE], color="#bbbbbb", lw=2, zorder=2)
    top = vals.max()
    for k, x in enumerate(CX):
        h = vals[k] / top * BAR_H
        cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, tint(color, 0.75 if k in hl or not hl else 0.35), ec="none", z=3)
        c.text(x, Y_BASE - h - 26, num(vals[k], 2), fs=24, color=INK if k in hl else MUTED, z=7)
    sa.lab(c, Y_BASE - 120, label, sub, color)
    if note:
        for k, (txt, col) in note.items():
            c.text(CX[k], Y_BASE + 40, txt, fs=23, color=col)


def rows(c, xs_dim, show_qk, show_v, it_box=False):
    sa.words(c, True)
    sa.lab(c, sa.Y_X + 2 * VH, W("tokens") + r" $x_j$", r"$d = 4$", INK, dim=xs_dim)
    for k, x in enumerate(CX):
        sa.vcol(c, x, sa.Y_X, X9[k], None, dim=xs_dim, fmt=lambda v: num(v, 1))
    if it_box:
        frame_box(c, CX[I] - VW / 2, sa.Y_X, VW, 4 * VH, INK, lw=4)
    for y, M, col, nm, role, on in ((sa.Y_Q, Q, QC, r"$q_j = x_j W_Q$", "query", show_qk),
                                    (sa.Y_K, K, KC, r"$k_j = x_j W_K$", "key", show_qk),
                                    (sa.Y_V, V, VC, r"$v_j = x_j W_V$", "value", show_v)):
        if on:
            sa.lab(c, y + VH, nm, W(role), col)
            for k, x in enumerate(CX):
                sa.vcol(c, x, y, M[k], col, dim=(y == sa.Y_Q and k != I))
        else:
            for x in CX:
                for r in range(2):
                    ghost(c, x - VW / 2, y + r * VH, VW, VH)


def band(c, s, s2=None):
    c.text(sa.WD / 2, Y_BAND - (24 if s2 else 0), s, fs=27)
    if s2:
        c.text(sa.WD / 2, Y_BAND + 30, s2, fs=25, color=MUTED)


def f1(c):
    rows(c, False, False, False, it_box=True)
    bars(c, RAW, r"$x_{\mathit{it}} \cdot x_j$", W("no projections"), GREY)
    band(c, W("no projections: score each word by") + r" $x_{\mathit{it}} \cdot x_j$" +
         W(", the raw vectors"))


def f2(c):
    rows(c, False, False, False, it_box=True)
    bars(c, RAW, r"$x_{\mathit{it}} \cdot x_j$", W("no projections"), GREY, hl=(I, 1, 4),
         note={I: (W("itself"), INK), 4: (W("needed"), AC)})
    frame_box(c, CX[I] - BAR_W / 2 - 8, Y_BASE - BAR_H - 62, BAR_W + 16, BAR_H + 62, INK, lw=4)
    band(c, it("it") + W(" matches itself best (1.09); ") + it("ban") + W(" and ") + it("court") + W(" score only 0.30"),
         W("and with no") + r" $W_V$" + W(", what makes a match is also what is handed over"))


def f3(c):
    rows(c, True, True, False)
    frame_box(c, CX[I] - VW / 2, sa.Y_Q, VW, 2 * VH, INK, lw=4)
    bars(c, QK, r"$q_{\mathit{it}} \cdot k_j$", W("projected"), QC, hl=(4,),
         note={4: (W("best match"), AC), I: (W("itself"), MUTED)})
    band(c, W("with learned") + r" $W_Q, W_K$" + W(":") + " " + it("it") + W(" asks a question its own key does not answer"),
         it("ban") + W(" wins (4.30); the same token can look for one thing and be found by another"))


def f4(c):
    rows(c, True, True, True)
    frame_box(c, CX[I] - VW / 2, sa.Y_Q, VW, 2 * VH, INK, lw=4)
    bars(c, QK, r"$q_{\mathit{it}} \cdot k_j$", W("projected"), QC, hl=(4,))
    y = Y_BAND - 24
    parts = [(QC, r"$\mathbf{query}$" + W(": what I look for")), (KC, r"$\mathbf{key}$" + W(": what I am found by")),
             (VC, r"$\mathbf{value}$" + W(": what I hand over"))]
    for (col, txt), x in zip(parts, (sa.WD / 2 - 720, sa.WD / 2, sa.WD / 2 + 720)):
        c.ax.add_patch(FancyBboxPatch((x - 330, y - 28), 660, 56, boxstyle="round,pad=0,rounding_size=12",
                                      fc=tint(col, 0.16), ec="none", zorder=1))
        c.text(x, y, txt, fs=26, color=INK)
    c.text(sa.WD / 2, Y_BAND + 36, r"$W_Q, W_K, W_V$" + W(" are the only learned part of attention;") + r" $W_V$" +
           W(" decides what a word passes on"), fs=25, color=MUTED)


if __name__ == "__main__":
    an = Anim("d2-s6-why-three-roles", sa.WD, sa.HT)
    for f, ms in ((f1, 2800), (f2, 3600), (f3, 3600), (f4, 4600)):
        an.add(f, ms)
    an.write_gif()
    an.static(f4)
    print("raw", RAW.round(2), "\nqk", QK.round(2))
