"""S5: self-attention worked through for one token, then for all at once.
Sentence "the court overturned the ban because it was unlawful"; query token "it".
Frames: 1 token vectors x_j (d = 4) -> 2 each projected three ways, q_j = x_j W_Q, k_j = x_j W_K, v_j = x_j W_V
(d_k = d_v = 2; the product for "it" worked out with the actual W's) -> 3 the query of "it" against every key
-> 4 divide by sqrt(2), softmax: weights (largest on "ban", some on "court") -> 5 each value times its weight ->
6 summed: the new, contextual vector z_it -> 7 the same for every token at once: the full 9 x 9 weight matrix
(row "it" is the row just computed), Z = A V, as in d2-s5-attention-matmul.
Same grammar as the rest of the family: one column per token (keys along the top = K^T), query BLUE on the left,
keys OCHRE, values TEAL, weights PLUM, outputs grey on the right.  Token vectors and W's are hand-picked
(d2_s5_attn_common.X9, WQ, WK, WV); everything shown is computed from them.
Writes d2-s5-self-attention-it-1..7.png, d2-s5-self-attention-it.gif, d2-s5-self-attention-it.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from d2_s5_attn_common import (Anim, QC, KC, VC, AC, INK, MUTED, DARK, OUTG, GREY, W, it, num, tup, ghost, cell,
                               frame_box, matrix, progress, softmax, wfill, wtext, tint, blend_white, DIMTXT,
                               SENT, X9, WQ, WK, WV)

Q, K, V = X9 @ WQ, X9 @ WK, X9 @ WV
DK = 2
SC = Q @ K.T
A = softmax(SC / np.sqrt(DK))
Z = A @ V
I = SENT.index("it")
s_it, a_it = SC[I], A[I]
AV = a_it[:, None] * V
z_it = AV.sum(0)
assert np.allclose(AV.round(2).sum(0), z_it.round(2))
assert a_it.argmax() == SENT.index("ban") and np.argsort(a_it)[-2] == SENT.index("court")

WD, HT = 2390, 1320
CX = [600 + 176 * j for j in range(9)]
VW, VH = 84, 40
SW, SH = 140, 50
LX = 330
QX = 340
XZ = 2250
Y_WORD, Y_X, Y_Q, Y_K, Y_V = 56, 96, 300, 400, 500
Y_SC, Y_BASE, Y_AV = 640, 970, 1010
Y_BAND, Y_PROG = 1180, 1235
BAR_W, BAR_SCALE = 110, 380
Y_A, AH = 628, 50                      # the full weight matrix (last frame)
STEPS = ["token vectors", "project", "scores", "weights", "weight the values", "sum", "every token"]


def g(v):
    """Up to two decimals, trailing zeros dropped (2.5, 0.35, 1.0)."""
    s = f"{v:.2f}".rstrip("0")
    s = s + "0" if s.endswith(".") else s
    return num(float(s), len(s.split(".")[1]))


def vcol(c, x, y, v, color, t=0.32, dim=False, fs=15, fmt=g, w=VW):
    for k, val in enumerate(v):
        fc = tint(color, t) if color else "#e4e4e4"
        if dim:
            fc = blend_white(fc, 0.6)
        cell(c, x - w / 2, y + k * VH, w, VH, fc, ec="#c8c8c8" if dim else "#8a8a8a")
        c.text(x, y + (k + 0.5) * VH, fmt(val), fs=fs, color=DIMTXT if dim else INK, z=7)


def lab(c, y, s, sub=None, color=INK, dim=False):
    col = DIMTXT if dim else color
    if sub:
        c.text(LX, y - 15, s, fs=22, color=col, ha="right")
        c.text(LX, y + 20, sub, fs=17, color=DIMTXT if dim else MUTED, ha="right")
    else:
        c.text(LX, y, s, fs=22, color=col, ha="right")


def mini_product(c, x0, y0, xv, Wm, out, col, name, oname):
    """x_it (1 x 4) times W (4 x 2) = out (1 x 2), drawn as cells with numbers."""
    S = 54
    matrix(c, x0, y0 + 1.5 * S, xv[None, :], S, color=None, fills=lambda i, j: "#e4e4e4", nd=None)
    for j, v in enumerate(xv):
        c.text(x0 + (j + 0.5) * S, y0 + 2 * S, g(v), fs=15)
    c.text(x0 + 2 * S, y0 + 1.5 * S - 26, r"$x_{\mathit{it}}$", fs=19)
    c.text(x0 + 4 * S + 24, y0 + 2 * S, r"$\times$", fs=24, color=DARK)
    xw = x0 + 4 * S + 48
    matrix(c, xw, y0, Wm, S, color=col, t=0.22, nd=None)
    for i in range(4):
        for j in range(2):
            c.text(xw + (j + 0.5) * S, y0 + (i + 0.5) * S, f"${Wm[i, j]:g}$", fs=15)
    c.text(xw + S, y0 - 24, name, fs=20, color=col)
    c.text(xw + 2 * S + 24, y0 + 2 * S, r"$=$", fs=24, color=DARK)
    xo = xw + 2 * S + 48
    matrix(c, xo, y0 + 1.5 * S, out[None, :], S, color=col, t=0.38, nd=None)
    for j, v in enumerate(out):
        c.text(xo + (j + 0.5) * S, y0 + 2 * S, g(v), fs=14)
    c.text(xo + S, y0 + 1.5 * S - 26, oname, fs=20, color=col)


def draw(c, step, show, j=None, static=False, full=False):
    """show: 0 tokens, 1 projections, 2 scores (up to j), 3 weights, 4 alpha v, 5 z, 6 all tokens."""
    allt = show == 6
    for k, (x, w) in enumerate(zip(CX, SENT)):
        hl = k == I and 2 <= show
        c.text(x, Y_WORD, it(w) if not hl else rf"$\mathbf{{\mathit{{{w}}}}}$", fs=20.5, color=QC if hl else INK)
    # token vectors
    xd = show >= 2
    lab(c, Y_X + 2 * VH, W("tokens") + r" $x_j$", r"$d = 4$", GREY if not xd else INK, dim=xd)
    for k, x in enumerate(CX):
        vcol(c, x, Y_X, X9[k], None, dim=xd, fmt=lambda v: num(v, 1))
    # projections
    if show >= 1:
        qd = show >= 2
        lab(c, Y_Q + VH, r"$q_j = x_j W_Q$", W("query"), QC, dim=qd)
        lab(c, Y_K + VH, r"$k_j = x_j W_K$", W("key"), KC, dim=show >= 6)
        lab(c, Y_V + VH, r"$v_j = x_j W_V$", W("value"), VC, dim=2 <= show <= 3)
        for k, x in enumerate(CX):
            vcol(c, x, Y_Q, Q[k], QC, dim=qd and not (k == I and show < 6))
            vcol(c, x, Y_K, K[k], KC)
            vcol(c, x, Y_V, V[k], VC, dim=2 <= show <= 3)
        if show == 2 or show == 3:
            frame_box(c, CX[I] - VW / 2, Y_Q, VW, 2 * VH, INK, lw=4)
    else:
        for y in (Y_Q, Y_K, Y_V):
            for x in CX:
                for k in range(2):
                    ghost(c, x - VW / 2, y + k * VH, VW, VH)
    if show == 1:                         # the projections of "it", worked out
        y0 = 700
        mini_product(c, 420, y0, X9[I], WQ, Q[I], QC, r"$W_Q$", r"$q_{\mathit{it}}$")
        mini_product(c, 1030, y0, X9[I], WK, K[I], KC, r"$W_K$", r"$k_{\mathit{it}}$")
        mini_product(c, 1640, y0, X9[I], WV, V[I], VC, r"$W_V$", r"$v_{\mathit{it}}$")
        frame_box(c, CX[I] - VW / 2, Y_X, VW, 4 * VH, INK, lw=4)
    if 2 <= show <= 5:
        qrow = Q[I]
        matrix(c, QX, Y_SC + SH / 2 - VH / 2, qrow[None, :], VW, VH, color=QC, t=0.38, nd=None)
        for k in range(2):
            c.text(QX + (k + 0.5) * VW, Y_SC + SH / 2, g(qrow[k]), fs=15)
        c.text(QX + VW, Y_SC - 30, r"$q_{\mathit{it}}$", fs=22, color=QC)
        nsc = (j + 1) if (show == 2 and j is not None and not full) else 9
        sd = show >= 4
        c.text(QX - 22, Y_SC + SH / 2, r"$q_{\mathit{it}} \cdot k_j$", fs=21, ha="right",
               color=DIMTXT if sd else INK)
        for k, x in enumerate(CX):
            if k < nsc:
                cell(c, x - SW / 2, Y_SC, SW, SH, blend_white("#ececec", 0.5) if sd else "#ececec",
                     ec="#c8c8c8" if sd else "#8a8a8a")
                c.text(x, Y_SC + SH / 2, num(s_it[k], 2), fs=17, color=DIMTXT if sd else INK, z=7)
            else:
                ghost(c, x - SW / 2, Y_SC, SW, SH)
        if show == 2 and j is not None:
            frame_box(c, CX[j] - VW / 2, Y_K, VW, 2 * VH, INK, lw=4)
            frame_box(c, CX[j] - SW / 2, Y_SC, SW, SH, INK, lw=4)
        # weights
        lab(c, Y_BASE - 60, W("weights") + r" $\alpha_j$", color=AC)
        c.ax.plot([CX[0] - 90, CX[-1] + 90], [Y_BASE, Y_BASE], color="#bbbbbb", lw=1.6, zorder=2)
        for k, x in enumerate(CX):
            if show >= 3:
                h = a_it[k] * BAR_SCALE
                cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, tint(AC, 0.75), ec="none", z=3)
                c.text(x, Y_BASE - h - 22, num(a_it[k], 2), fs=18, color=AC, z=7)
            else:
                ghost(c, x - BAR_W / 2, Y_BASE - 30, BAR_W, 30)
        # weighted values and z
        lab(c, Y_AV + VH, r"$\alpha_j\, v_j$")
        for k, x in enumerate(CX):
            if show >= 4:
                for r in range(2):
                    cell(c, x - VW / 2, Y_AV + r * VH, VW, VH, tint(VC, 0.08 + 0.8 * a_it[k]))
                    c.text(x, Y_AV + (r + 0.5) * VH, num(AV[k, r], 2), fs=14, z=7)
            else:
                for r in range(2):
                    ghost(c, x - VW / 2, Y_AV + r * VH, VW, VH)
        if show >= 5:
            c.text((CX[-1] + VW / 2 + XZ - VW / 2) / 2, Y_AV + VH, r"$\Sigma_j \rightarrow$", fs=21, color=DARK)
            for r in range(2):
                cell(c, XZ - VW / 2, Y_AV + r * VH, VW, VH, OUTG)
                c.text(XZ, Y_AV + (r + 0.5) * VH, num(z_it[r], 2), fs=15, z=7)
            frame_box(c, XZ - VW / 2, Y_AV, VW, 2 * VH, INK, lw=4)
            c.text(XZ, Y_AV - 30, r"$z_{\mathit{it}}$", fs=24)
        else:
            for r in range(2):
                ghost(c, XZ - VW / 2, Y_AV + r * VH, VW, VH)
        if show == 4:
            k = SENT.index("ban")
            frame_box(c, CX[k] - VW / 2, Y_AV, VW, 2 * VH, INK, lw=4)
    if allt:                              # every token at once: Q rows | A (9 x 9) | Z rows
        CW = 160
        for i in range(9):
            y = Y_A + i * AH
            c.text(QX - 22, y + AH / 2, it(SENT[i]), fs=19, ha="right", color=QC if i == I else INK)
            for k in range(2):
                cell(c, QX + k * VW, y, VW, AH, tint(QC, 0.32))
                c.text(QX + (k + 0.5) * VW, y + AH / 2, g(Q[i, k]), fs=14, z=7)
            for k, x in enumerate(CX):
                cell(c, x - CW / 2, y, CW, AH, wfill(A[i, k], 0.6), ec="white", lw=2.5)
                c.text(x, y + AH / 2, num(A[i, k], 2), fs=15, color=wtext(A[i, k], 0.6), z=7)
            for k in range(2):
                cell(c, XZ - VW + k * VW, y, VW, AH, OUTG)
                c.text(XZ - VW + (k + 0.5) * VW, y + AH / 2, num(Z[i, k], 2), fs=14, z=7)
        frame_box(c, CX[0] - CW / 2, Y_A + I * AH, CX[-1] - CX[0] + CW, AH, INK, lw=4)
        frame_box(c, XZ - VW, Y_A + I * AH, 2 * VW, AH, INK, lw=4)
        c.text(QX + VW, Y_A - 26, r"$\mathbf{Q}$", fs=23, color=QC)
        c.text(XZ, Y_A - 26, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$", fs=23)
    band = {
        0: W("each token starts as a vector") + r" $x_j$" + W(", here") + r" $d = 4$",
        1: W("three learned projections; for") + " " + it("it") + r": $q_{\mathit{it}} = x_{\mathit{it}} W_Q = "
           + tup(Q[I], 2).replace(".50", ".5").replace(".80", ".8") + "$",
        3: rf"$\div \sqrt{{d_k}} = \div \sqrt{{2}}$, " + W("softmax:") + " " + it("ban") + rf" $ {a_it[4]:.2f}$, "
           + it("court") + rf" ${a_it[1]:.2f}$",
        4: rf"$\alpha_{{\mathit{{ban}}}}\, v_{{\mathit{{ban}}}} = {a_it[4]:.2f} \times {tup(V[4], 2)} = "
           rf"{tup(AV[4], 2)}$",
        5: rf"$z_{{\mathit{{it}}}} = \Sigma_j\, \alpha_j v_j = {tup(z_it, 2)}$" + W(":  the new") + " " + it("it")
           + W(", mostly") + " " + it("ban"),
        6: W("every token at once:") + r" $\mathbf{A} = \mathrm{softmax}(\mathbf{Q}\mathbf{K}^{\top}/\sqrt{d_k})$"
           + r",  $9 \times 9$;  $\mathbf{Z} = \mathbf{A}\mathbf{V}$",
    }
    if show == 2:
        jj = j if j is not None else SENT.index("ban")
        band[2] = (rf"$q_{{\mathit{{it}}}} \cdot k_{{\mathit{{{SENT[jj]}}}}} = ({g(Q[I, 0])[1:-1]})({g(K[jj, 0])[1:-1]})"
                   rf" + ({g(Q[I, 1])[1:-1]})({g(K[jj, 1])[1:-1]}) = {s_it[jj]:.2f}$")
    if not static:
        c.text(WD / 2, Y_BAND, band[show], fs=23)
        progress(c, STEPS, step, Y_PROG, w=290)


if __name__ == "__main__":
    an = Anim("d2-s5-self-attention-it", WD, HT)
    an.add(lambda c: draw(c, 0, 0), 2200)
    an.add(lambda c: draw(c, 1, 1), 3600)
    for j in range(9):
        an.add(lambda c, j=j: draw(c, 2, 2, j=j), 1800 if j == 4 else 700, still=False)
    an.add(lambda c: draw(c, 2, 2, j=4, full=True), 2400)
    an.add(lambda c: draw(c, 3, 3), 2600)
    an.add(lambda c: draw(c, 4, 4), 2400)
    an.add(lambda c: draw(c, 5, 5), 3000)
    an.blend_to(lambda c: draw(c, 6, 6))
    an.add(lambda c: draw(c, 6, 6), 4400)
    an.write_gif()
    an.static(lambda c: draw(c, None, 6, static=True))
    an.sheet()
    print("q_it", Q[I], "scores", s_it.round(2), "weights", a_it.round(2), "z_it", z_it.round(2))
