"""S5: scaled dot-product attention as matrix products, cell by cell (in the style of s1-matmul-v4).
Attn(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V with n = 3 queries, m = 4 keys, d_k = 2, d_v = 2 (small integers,
so every score is an integer the class can check; d_k = 2 so Q (3 x 2) is not square and cannot be confused with
the n x m shapes).  Q, K picked by search so the rounded weights sum to 1 and every worked sum adds up at 2 decimals.  Laid out so that row i of Q, of the scores, of the weights A
and of the output O sit on the same line: the rows stay "one per query" all the way through; only what they are
written in changes (first one column per key, then one column per value feature).  K^T sits above the scores
(entry (i, j) = q_i . k_j is where row i meets column j), V sits above O (o_ic = row i of A . column c of V).
Colours: names Q blue, K ochre, V teal; A plum tints; every data cell (Q, K, V, scores, outputs) on the grey value
scale (2026-11-25: each matrix / its max |v|, g = 0.72 - 0.20 v; numbers ink).
2026-11-25 C3 restyle (c3_style.py): square cells (the scaled scores too), mid-dark grid, thin near-black frame,
light value shading; Q, K, V grey with a glow in the colour of W_Q, W_K, W_V (blue, ochre, teal); A grey on the
nonnegative scale with a plum glow; numbers kept (the figure is the arithmetic).
Writes stills d2-s5-attention-matmul-1..N.png, GIFs d2-s5-attention-matmul.gif (all), -scores.gif, -softmax.gif,
-output.gif (the three stages, like s1-matmul-v4's three GIFs) and the static d2-s5-attention-matmul.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from c3_style import glow, shade as c3shade, GRID as C3GRID, FRAME as C3FRAME
from d2_s5_attn_common import (Anim, QC, KC, VC, AC, INK, MUTED, DARK, OUTG, W, num, tup, ghost, cell, frame_box,
                               matrix, progress, softmax, wfill, wtext, arr, tint)

Q = np.array([[-1, -1], [-1, 1], [1, 2]], float)
K = np.array([[2, 0], [0, -1], [1, 1], [2, 1]], float)
V = np.array([[-1, 0], [0, 2], [1, 1], [1, 0]], float)   # chosen so the worked sums add up at 2 decimals
n, dk = Q.shape
m, dv = V.shape
S = Q @ K.T
ST = S / np.sqrt(dk)
EX = np.exp(ST)
A = softmax(ST)
O = A @ V
assert np.allclose((A.round(2) @ V).round(2), O.round(2))
assert np.allclose(A.round(2).sum(1), 1)
assert np.allclose((EX.round(2) / EX.round(2).sum(1, keepdims=True)).round(2), A.round(2))   # shown e's / shown sum

CS = 104                                  # cell size
BY = 540                                  # top of the query band (Q, scores, A, O share rows)
QX = 210
SX = QX + dk * CS + 80
TW = CS                                   # C3: square cells for the scaled scores too
TX = SX + 4 * CS + 230
AX = TX + 4 * TW + 240
OX = AX + 4 * CS + 205
KY = BY - 56 - dk * CS
VY = BY - 56 - m * CS
WD, HT = 2920, 1200
LAB_Y = BY + n * CS + 62
WORK_X, WORK_Y = (SX + 4 * CS + OX) / 2, 78        # worked sums: above the scores, right of K^T, left of V
SC_EX = (2, 3)                                      # the cell used as the scaling example
STEPS = ["Q, K, V", "scores QKᵀ", "scale", "softmax, row by row", "weights × V"]


def dgrey(v, vmax):
    """Data cells are grey (2026-11-25, softened): v / max|v| of its matrix, g = 0.72 - 0.20 v (0.52 .. 0.92)."""
    g = 0.72 - 0.20 * float(np.clip(v / (vmax or 1.0), -1, 1))
    return "#%02x%02x%02x" % ((round(g * 255),) * 3)


def dmatrix(c, x, y, M, cw, ch=None, nd=1, fs=17, shown=None, glowc=None, prob=False):
    """A C3 data block (grey, its own max |v|; prob: nonnegative scale), dashed placeholders where not shown yet,
    thin near-black frame, ink numbers; glowc: a halo in the colour of the W that made it (or plum for A)."""
    ch = ch or cw
    M = np.atleast_2d(M)
    R, C = M.shape
    vmax = float(np.abs(M).max()) or 1.0
    if glowc and (shown is None or len(shown)):
        glow(c, x, y, C * cw, R * ch, glowc)
    for i in range(R):
        for j in range(C):
            if shown is not None and (i, j) not in shown:
                c.ax.add_patch(Rectangle((x + j * cw, y + i * ch), cw, ch, fc="white", ec="#c9c9c9", lw=1.2,
                                         ls=(0, (3, 3)), zorder=2))
            else:
                fc = c3shade(M[i, j], prob=True) if prob else c3shade(float(np.clip(M[i, j] / vmax, -1, 1)))
                c.ax.add_patch(Rectangle((x + j * cw, y + i * ch), cw, ch, fc=fc, ec=C3GRID, lw=1.6, zorder=2))
    if shown is None or len(shown):
        c.ax.add_patch(Rectangle((x, y), C * cw, R * ch, fc="none", ec=C3FRAME, lw=1.9, zorder=4,
                                 joinstyle="miter"))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if shown is None or (i, j) in shown:
                c.text(x + (j + .5) * cw, y + (i + .5) * ch, num(M[i, j], nd), fs=fs, z=6)


def ints(M):
    return M.astype(int)


def below(c, x, w, name, shape, reading, col=INK):
    c.text(x + w / 2, LAB_Y, name, fs=29, color=col)
    c.text(x + w / 2, LAB_Y + 62, shape, fs=23, color=MUTED)
    c.text(x + w / 2, LAB_Y + 106, W(reading), fs=22, color=MUTED)


def draw(c, step, st):
    """st keys: s (set of filled score cells), t (scaled shown), a (rows of A filled), o (filled O cells),
    cur (('s'|'o', i, j) or ('row', i)), work (list of text lines), stripe (row index)."""
    s_fill, a_rows, o_fill = st.get("s", set()), st.get("a", set()), st.get("o", set())
    cur = st.get("cur")
    if st.get("stripe") is not None:
        i = st["stripe"]
        c.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (QX - 120, BY + i * CS - 8), OX + dv * CS + 200 - QX, CS + 16, fc="#f1eef3", ec="none", zorder=1))
    # Q
    dmatrix(c, QX, BY, ints(Q), CS, nd=0, fs=26, glowc=QC)
    for i in range(n):
        c.text(QX - 34, BY + (i + 0.5) * CS, rf"$\mathbf{{q}}_{i + 1}$", fs=27, color=QC, ha="right")
    below(c, QX, dk * CS, r"$\mathbf{Q}$", r"$n \times d_k = 3 \times 2$", "one row per query", QC)
    # K^T
    dmatrix(c, SX, KY, ints(K.T), CS, nd=0, fs=26, glowc=KC)
    for j in range(m):
        c.text(SX + (j + 0.5) * CS, KY - 42, rf"$\mathbf{{k}}_{j + 1}$", fs=27, color=KC)
    c.text(SX - 30, KY + 0.35 * CS, r"$\mathbf{K}^{\top}$", fs=31, color=KC, ha="right")
    c.text(SX - 30, KY + 1.05 * CS, r"$d_k \times m = 2 \times 4$", fs=24, color=MUTED, ha="right")
    c.text(SX - 30, KY + 1.6 * CS, W("one column per key"), fs=23, color=MUTED, ha="right")
    # V
    dmatrix(c, OX, VY, ints(V), CS, nd=0, fs=26, glowc=VC)
    for j in range(m):
        c.text(OX - 32, VY + (j + 0.5) * CS, rf"$\mathbf{{v}}_{j + 1}$", fs=27, color=VC, ha="right")
    c.text(OX + dv * CS + 40, VY + 2 * CS, r"$\mathbf{V}$", fs=31, color=VC, ha="left")
    c.text(OX - 135, VY + 2.45 * CS, r"$m \times d_v = 4 \times 2$", fs=24, color=MUTED, ha="right")
    c.text(OX - 135, VY + 3.0 * CS, W("one row per key"), fs=23, color=MUTED, ha="right")
    # scores
    dmatrix(c, SX, BY, ints(S), CS, nd=0, fs=26, shown=s_fill)
    below(c, SX, 4 * CS, r"$\mathbf{Q}\mathbf{K}^{\top}$", r"$n \times m = 3 \times 4$", "query vs key")
    # scaled
    dmatrix(c, TX, BY, ST, TW, CS, nd=2, fs=17,
           shown={(i, j) for i in range(n) for j in range(m)} if st.get("t") else set())
    below(c, TX, 4 * TW, r"$\mathbf{Q}\mathbf{K}^{\top} / \sqrt{d_k}$", r"$3 \times 4$", "rescaled")
    arr(c, (SX + 4 * CS + 25, BY + 1.5 * CS), (TX - 25, BY + 1.5 * CS), color="#808080")
    c.text((SX + 4 * CS + TX) / 2, BY + 1.5 * CS - 46, r"$\div \sqrt{2}$", fs=28, color=DARK)
    # weights A
    dmatrix(c, AX, BY, A, CS, nd=2, fs=19.5, shown={(i, j) for i in a_rows for j in range(m)}, glowc=AC,
            prob=True)                                   # A: prob grey, plum glow (1b)
    for i in a_rows:                                     # row sums
        c.text(AX + 4 * CS + 30, BY + (i + 0.5) * CS, r"$\Sigma = 1$", fs=23, color=AC, ha="left")
    below(c, AX, 4 * CS, W("weights") + r" $\mathbf{A}$", r"$n \times m = 3 \times 4$", "who looks at whom", AC)
    arr(c, (TX + 4 * TW + 25, BY + 1.5 * CS), (AX - 25, BY + 1.5 * CS), color="#808080")
    c.text((TX + 4 * TW + AX) / 2, BY + 1.5 * CS - 46, W("softmax"), fs=26, color=DARK)
    c.text((TX + 4 * TW + AX) / 2, BY + 1.5 * CS + 46, W("each row"), fs=23, color=MUTED)
    # output
    dmatrix(c, OX, BY, O, CS, nd=2, fs=19.5, shown=o_fill)
    for i in range(n):
        c.text(OX + dv * CS + 22, BY + (i + 0.5) * CS, rf"$\mathbf{{o}}_{i + 1}$", fs=27, ha="left")
    below(c, OX, dv * CS, r"$\mathbf{O} = \mathbf{A}\mathbf{V}$", r"$n \times d_v = 3 \times 2$",
          "one new vector per query")
    # highlights
    if cur and cur[0] == "s":
        _, i, j = cur
        frame_box(c, QX, BY + i * CS, dk * CS, CS, QC, lw=5.5)
        frame_box(c, SX + j * CS, KY, CS, dk * CS, KC, lw=5.5)
        frame_box(c, SX + j * CS, BY + i * CS, CS, CS, INK, lw=5)
    if cur and cur[0] == "t":
        frame_box(c, SX, BY, 4 * CS, 3 * CS, DARK, lw=4)
        frame_box(c, TX, BY, 4 * TW, 3 * CS, INK, lw=4.5)
    if cur and cur[0] == "row":
        i = cur[1]
        frame_box(c, TX, BY + i * CS, 4 * TW, CS, DARK, lw=5)
        frame_box(c, AX, BY + i * CS, 4 * CS, CS, AC, lw=5.5)
    if cur and cur[0] == "o":
        _, i, j = cur
        frame_box(c, AX, BY + i * CS, 4 * CS, CS, AC, lw=5.5)
        frame_box(c, OX + j * CS, VY, CS, 4 * CS, VC, lw=5.5)
        frame_box(c, OX + j * CS, BY + i * CS, CS, CS, INK, lw=5)
    # work area
    for k, line in enumerate(st.get("work", [])):
        c.text(WORK_X, WORK_Y + k * 62, line, fs=27, color=INK if k == 0 else DARK)
    if step is not None:
        progress(c, STEPS, step, HT - 100, w=500, fs=19)


def dot_lines(i, j):
    terms = " + ".join(f"({int(Q[i, k])})({int(K[j, k])})" for k in range(dk))
    return [rf"$s_{{{i + 1}{j + 1}}} = \mathbf{{q}}_{i + 1} \cdot \mathbf{{k}}_{j + 1}$",
            rf"$= {terms} = {int(S[i, j])}$"]


def row_lines(i):
    e = ", ".join(f"{v:.2f}" for v in EX[i])
    return [rf"$\mathrm{{row}}\ {i + 1}:\ \ e^{{(\cdot)}} = ({e})$",
            rf"$\div\ \Sigma = {EX[i].round(2).sum():.2f}\ \ \rightarrow\ \ {tup(A[i], 2)}$",
            rf"$\mathrm{{sums\ to}}\ 1:\ \mathrm{{a\ distribution\ over\ the\ 4\ keys}}$"]


def out_lines(i, j):
    terms = " + ".join(f"{A[i, k]:.2f}({int(V[k, j])})" for k in range(m))
    return [rf"$o_{{{i + 1}{j + 1}}} = \Sigma_j\, \alpha_{{{i + 1}j}}\, v_{{j{j + 1}}}$",
            rf"$= {terms} = {O[i, j]:.2f}$"]


if __name__ == "__main__":
    an = Anim("d2-s5-attention-matmul", WD, HT)
    cuts = {}
    allS = {(i, j) for i in range(n) for j in range(m)}
    an.add(lambda c: draw(c, 0, {"work": [r"$\mathrm{softmax}\left(\mathbf{Q}\mathbf{K}^{\top} / \sqrt{d_k}\right)"
                                          r"\mathbf{V}$", r"$n = 3\ \mathrm{queries},\ m = 4\ \mathrm{keys}$"]}),
           2600)
    cuts["scores"] = len(an.gif) - 1
    done = set()
    key_cells = {(0, 0), (0, 3), (1, 2), (2, 3)}
    for i in range(n):
        for j in range(m):
            done = done | {(i, j)}
            stt = {"s": set(done), "cur": ("s", i, j), "work": dot_lines(i, j)}
            an.add(lambda c, stt=stt: draw(c, 1, stt), 2600 if (i, j) == (0, 0) else 1300,
                   still=(i, j) in key_cells)
    cuts["softmax"] = len(an.gif)
    an.add(lambda c: draw(c, 2, {"s": allS, "t": True, "cur": ("t",),
                                 "work": [r"$\div \sqrt{d_k} = \div \sqrt{2}$",
                                          rf"$\mathrm{{e.g.}}\ \ {int(S[SC_EX])} / \sqrt{{2}} = {ST[SC_EX]:.2f}$"]}),
           2200)
    rows = set()
    for i in range(n):
        rows = rows | {i}
        stt = {"s": allS, "t": True, "a": set(rows), "cur": ("row", i), "work": row_lines(i)}
        an.add(lambda c, stt=stt: draw(c, 3, stt), 2600)
    cuts["output"] = len(an.gif)
    done = set()
    key_cells = {(0, 0), (0, 1), (2, 1)}
    for i in range(n):
        for j in range(dv):
            done = done | {(i, j)}
            stt = {"s": allS, "t": True, "a": {0, 1, 2}, "o": set(done), "cur": ("o", i, j), "work": out_lines(i, j)}
            an.add(lambda c, stt=stt: draw(c, 4, stt), 2400 if (i, j) == (0, 0) else 1500,
                   still=(i, j) in key_cells)
    final = {"s": allS, "t": True, "a": {0, 1, 2}, "o": set(allS) | {(i, j) for i in range(n) for j in range(dv)},
             "stripe": 0,
             "work": [r"$\mathbf{o}_1 = \Sigma_j\, \alpha_{1j}\, \mathbf{v}_j$",
                      W("a weighted average of the rows of") + r" $\mathbf{V}$",
                      W("row 1 is query 1 all the way through,"),
                      W("written over keys, then over value features")]}
    an.add(lambda c: draw(c, 4, final), 4200)
    an.write_gif()
    g, d = an.gif, an.durs
    an.write_gif("d2-s5-attention-matmul-scores.gif", g[:cuts["softmax"]], d[:cuts["softmax"]], 2400)
    an.write_gif("d2-s5-attention-matmul-softmax.gif", g[cuts["softmax"]:cuts["output"]], d[cuts["softmax"]:cuts["output"]], 3000)
    an.write_gif("d2-s5-attention-matmul-output.gif", g[cuts["output"]:], d[cuts["output"]:], 4200)
    an.static(lambda c: draw(c, None, {k: v for k, v in final.items() if k not in ("stripe", "work")}))
    an.sheet()
    print("S", S, "A", A.round(2), "O", O.round(2), "stills", len(an.stills), sep="\n")
