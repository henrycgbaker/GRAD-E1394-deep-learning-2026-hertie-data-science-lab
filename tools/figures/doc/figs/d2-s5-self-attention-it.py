"""S5: self-attention, the LEAD example of the attention session (no encoder or decoder needed).
Sentence "the court overturned the ban because it was unlawful"; the word under study is "it".
Frames (stills):
  1  the sentence, "it" highlighted, the question: which words does "it" need?
  2  intuition, no numbers: relevance weights as bar heights over the words (largest on "ban", some on "court")
  3  intuition, no numbers: the new vector for "it" as a weighted blend of the words, in those proportions
  4  each token as a vector x_j (d = 4)
  5  three learned projections q_j = x_j W_Q, k_j = x_j W_K, v_j = x_j W_V (d_k = d_v = 2), worked out for "it"
  6  the query of "it" against every key (the GIF sweeps key by key)
  7  divide by sqrt(2), softmax: the weights (the same bars as frame 2, now with numbers)
  8  each value times its weight
  9  summed: the new, contextual vector z_it
 10  every token at once: the full 9 x 9 weight matrix (row "it" is the row just computed), Z = A V
Same grammar as the rest of the attention family: one column per token (keys along the top = K^T), query BLUE,
keys OCHRE, values TEAL, weights PLUM, outputs grey.  Token vectors and W's are hand-picked
(d2_s5_attn_common.X9, WQ, WK, WV); everything shown is computed from them, and the intuition bars of frames 2-3
are the same weights as frame 7.
Writes d2-s5-self-attention-it-1..10.png, d2-s5-self-attention-it.gif, d2-s5-self-attention-it.png.
Also d2-s5-self-attention-it-5a.png (frame 5 without the W-product strip, same canvas: q, k, v rows only) and
d2-s5-self-attention-it-heatmap.png (the 9 x 9 weights A alone, large, both axes labelled, row "it" outlined)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from d2_s5_attn_common import (Anim, Canvas, OUT, QC, KC, VC, AC, INK, MUTED, DARK, OUTG, GREY, W, it, num, tup,
                               ghost, cell, frame_box, matrix, progress, softmax, wfill, wtext, tint, blend_white, DIMTXT,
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

WD, HT = 2330, 1400
CX = [455 + 190 * j for j in range(9)]
VW, VH = 116, 46
SW, SH = 140, 54
LX = 330                               # row labels end here
XZ = 2190                              # z column
FN = 22                                # numbers in cells
Y_WORD, Y_X, Y_Q, Y_K, Y_V = 58, 98, 318, 432, 546
Y_SC, Y_BASE, Y_AV = 680, 1030, 1062
Y_BAND, Y_PROG = 1250, 1318
BAR_W, BAR_SCALE = 120, 470
Y_A, AH, CWM = 676, 56, 164            # the full weight matrix (last frame)
ZW = 110                               # its output cells
# the intuition frames
Y_IBASE, I_SCALE = 560, 620            # relevance bars hang on this baseline
Y_BLEND, BLEND_H = 780, 86             # the blend strip
STEPS = ["the idea", "vectors", "scores", "weights", "blend", "all at once"]


def g(v):
    """Up to two decimals, trailing zeros dropped (2.5, 0.35, 1.0)."""
    s = f"{v:.2f}".rstrip("0")
    s = s + "0" if s.endswith(".") else s
    return num(float(s), len(s.split(".")[1]))


def vcol(c, x, y, v, color, t=0.32, dim=False, fs=FN, fmt=g, w=VW):
    for k, val in enumerate(v):
        fc = tint(color, t) if color else "#e4e4e4"
        if dim:
            fc = blend_white(fc, 0.6)
        cell(c, x - w / 2, y + k * VH, w, VH, fc, ec="#c8c8c8" if dim else "#8a8a8a")
        c.text(x, y + (k + 0.5) * VH, fmt(val), fs=fs, color=DIMTXT if dim else INK, z=7)


def lab(c, y, s, sub=None, color=INK, dim=False):
    col = DIMTXT if dim else color
    if sub:
        c.text(LX, y - 19, s, fs=25, color=col, ha="right")
        c.text(LX, y + 25, sub, fs=21, color=DIMTXT if dim else MUTED, ha="right")
    else:
        c.text(LX, y, s, fs=25, color=col, ha="right")


def projections(c, y0):
    """x_it (1 x 4) times [W_Q | W_K | W_V] (4 x 6) = [q_it | k_it | v_it] (1 x 6): the three projections as one
    product, each block in its colour."""
    cw, ch = 100, 58
    WALL = np.hstack([WQ, WK, WV])
    OUTS = np.concatenate([Q[I], K[I], V[I]])
    cols = [QC, QC, KC, KC, VC, VC]
    x0 = (WD - (4 + 6 + 6) * cw - 2 * 70) / 2
    yx = y0 + 1.5 * ch
    for j, v in enumerate(X9[I]):
        cell(c, x0 + j * cw, yx, cw, ch, "#e4e4e4")
        c.text(x0 + (j + 0.5) * cw, yx + ch / 2, g(v), fs=FN, z=7)
    c.text(x0 + 2 * cw, yx - 30, r"$x_{\mathit{it}}$", fs=25)
    xw = x0 + 4 * cw + 70
    c.text(xw - 35, yx + ch / 2, r"$\times$", fs=28, color=DARK)
    for i in range(4):
        for j in range(6):
            cell(c, xw + j * cw + (j // 2) * 6, y0 + i * ch, cw, ch, tint(cols[j], 0.22))
            c.text(xw + (j + 0.5) * cw + (j // 2) * 6, y0 + (i + 0.5) * ch, f"${WALL[i, j]:g}$", fs=FN, z=7)
    xo = xw + 6 * cw + 12 + 70
    c.text(xo - 35, yx + ch / 2, r"$=$", fs=28, color=DARK)
    for j in range(6):
        cell(c, xo + j * cw + (j // 2) * 6, yx, cw, ch, tint(cols[j], 0.4))
        c.text(xo + (j + 0.5) * cw + (j // 2) * 6, yx + ch / 2, g(OUTS[j]), fs=FN, z=7)
    for k, (wn, on, col) in enumerate([(r"$W_Q$", r"$q_{\mathit{it}}$", QC), (r"$W_K$", r"$k_{\mathit{it}}$", KC),
                                       (r"$W_V$", r"$v_{\mathit{it}}$", VC)]):
        c.text(xw + (2 * k + 1) * cw + k * 6, y0 - 30, wn, fs=25, color=col)
        c.text(xo + (2 * k + 1) * cw + k * 6, yx - 30, on, fs=25, color=col)
    c.text(WD / 2, y0 + 4 * ch + 50, W("one product does all three: each") + r" $W$ " + W("is") + r" $4 \times 2$",
           fs=24, color=MUTED)


def words(c, hl):
    for k, (x, w) in enumerate(zip(CX, SENT)):
        on = k == I and hl
        if on:
            c.ax.add_patch(__import__("matplotlib.patches", fromlist=["FancyBboxPatch"]).FancyBboxPatch(
                (x - 34, Y_WORD - 24), 68, 48, boxstyle="round,pad=0,rounding_size=10", fc=tint(QC, 0.18),
                ec="none", zorder=1))
        c.text(x, Y_WORD, it(w) if not on else rf"$\mathbf{{\mathit{{{w}}}}}$", fs=23, color=QC if on else INK)


def draw_idea(c, stage, static=False):
    """stage 0: the question; 1: + relevance bars; 2: + the blend.  No numbers, no shapes."""
    words(c, True)
    if stage == 0:
        c.text(WD / 2, 470, W("which words does") + " " + rf"$\mathbf{{\mathit{{it}}}}$" + " " + W("need?"),
               fs=40, color=INK)
        c.text(WD / 2, 560, W("to know what") + " " + it("it") + " " + W("refers to, it has to look at the others"),
               fs=27, color=MUTED)
    if stage >= 1:
        c.ax.plot([CX[0] - 100, CX[-1] + 100], [Y_IBASE, Y_IBASE], color="#bbbbbb", lw=2, zorder=2)
        for k, x in enumerate(CX):
            h = a_it[k] * I_SCALE
            cell(c, x - BAR_W / 2, Y_IBASE - h, BAR_W, h, tint(AC, 0.75), ec="none", z=3)
        lab(c, Y_IBASE - 70, W("relevance"), W("to") + " " + it("it"), AC)
        c.text(CX[SENT.index("ban")], Y_IBASE - a_it[4] * I_SCALE - 32, W("most"), fs=24, color=AC)
        c.text(CX[SENT.index("court")], Y_IBASE - a_it[1] * I_SCALE - 32, W("some"), fs=24, color=AC)
    if stage >= 2:
        x0, x1 = CX[0] - CWM / 2, CX[-1] + CWM / 2
        xs = x0 + np.concatenate([[0], np.cumsum(a_it)]) * (x1 - x0)
        for k in range(9):
            cell(c, xs[k], Y_BLEND, xs[k + 1] - xs[k], BLEND_H, wfill(a_it[k], 0.6), ec="white", lw=3, z=3)
            c.ax.plot([CX[k], (xs[k] + xs[k + 1]) / 2], [Y_IBASE + 8, Y_BLEND - 6], color="#c9c0cd", lw=2.2,
                      zorder=2, solid_capstyle="round")
            if a_it[k] >= 0.15:
                c.text((xs[k] + xs[k + 1]) / 2, Y_BLEND + BLEND_H / 2, it(SENT[k]), fs=24,
                       color=wtext(a_it[k], 0.6), z=7)
        lab(c, Y_BLEND + BLEND_H / 2, W("new") + " " + rf"$\mathbf{{\mathit{{it}}}}$", W("a blend"), QC)
        c.text(WD / 2, Y_BLEND + BLEND_H + 60, W("in the same proportions: mostly") + " " + it("ban") + W(", some")
               + " " + it("court") + W(", a little of the rest"), fs=26, color=MUTED)
    band = {0: W("self-attention: every word looks at every other word"),
            1: W("relevance weights: how much") + " " + it("it") + " " + W("needs each word"),
            2: W("the new") + " " + it("it") + W(": a weighted blend, now it carries") + " " + it("ban")}
    if not static:
        c.text(WD / 2, Y_BAND, band[stage], fs=27)
        progress(c, STEPS, 0, Y_PROG, w=360, fs=21)


def draw(c, step, show, j=None, static=False, full=False, strip=True):
    """show: 0 tokens, 1 projections, 2 scores (up to j), 3 weights, 4 alpha v, 5 z, 6 all tokens."""
    allt = show == 6
    words(c, show >= 2)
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
    if show == 1 and strip:               # the projections of "it", worked out
        projections(c, 730)
        frame_box(c, CX[I] - VW / 2, Y_X, VW, 4 * VH, INK, lw=4)
    if 2 <= show <= 5:
        nsc = (j + 1) if (show == 2 and j is not None and not full) else 9
        sd = show >= 4
        lab(c, Y_SC + SH / 2, r"$q_{\mathit{it}} \cdot k_j$", dim=sd)
        for k, x in enumerate(CX):
            if k < nsc:
                cell(c, x - SW / 2, Y_SC, SW, SH, blend_white("#ececec", 0.5) if sd else "#ececec",
                     ec="#c8c8c8" if sd else "#8a8a8a")
                c.text(x, Y_SC + SH / 2, num(s_it[k], 2), fs=FN, color=DIMTXT if sd else INK, z=7)
            else:
                ghost(c, x - SW / 2, Y_SC, SW, SH)
        if show == 2 and j is not None:
            frame_box(c, CX[j] - VW / 2, Y_K, VW, 2 * VH, INK, lw=4)
            frame_box(c, CX[j] - SW / 2, Y_SC, SW, SH, INK, lw=4)
        # weights
        lab(c, Y_BASE - 70, W("weights") + r" $\alpha_j$", color=AC)
        c.ax.plot([CX[0] - 90, CX[-1] + 90], [Y_BASE, Y_BASE], color="#bbbbbb", lw=1.6, zorder=2)
        for k, x in enumerate(CX):
            if show >= 3:
                h = a_it[k] * BAR_SCALE
                cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, tint(AC, 0.75), ec="none", z=3)
                c.text(x, Y_BASE - h - 24, num(a_it[k], 2), fs=FN, color=AC, z=7)
            else:
                ghost(c, x - BAR_W / 2, Y_BASE - 30, BAR_W, 30)
        # weighted values and z
        lab(c, Y_AV + VH, r"$\alpha_j\, v_j$")
        for k, x in enumerate(CX):
            if show >= 4:
                for r in range(2):
                    cell(c, x - VW / 2, Y_AV + r * VH, VW, VH, tint(VC, 0.08 + 0.8 * a_it[k]))
                    c.text(x, Y_AV + (r + 0.5) * VH, num(AV[k, r], 2), fs=FN, z=7)
            else:
                for r in range(2):
                    ghost(c, x - VW / 2, Y_AV + r * VH, VW, VH)
        if show >= 5:
            c.text((CX[-1] + VW / 2 + XZ - VW / 2) / 2, Y_AV + VH, r"$\Sigma_j$", fs=26, color=DARK)
            for r in range(2):
                cell(c, XZ - VW / 2, Y_AV + r * VH, VW, VH, OUTG)
                c.text(XZ, Y_AV + (r + 0.5) * VH, num(z_it[r], 2), fs=FN, z=7)
            frame_box(c, XZ - VW / 2, Y_AV, VW, 2 * VH, INK, lw=4)
            c.text(XZ, Y_AV - 32, r"$z_{\mathit{it}}$", fs=27)
        else:
            for r in range(2):
                ghost(c, XZ - VW / 2, Y_AV + r * VH, VW, VH)
        if show == 4:
            k = SENT.index("ban")
            frame_box(c, CX[k] - VW / 2, Y_AV, VW, 2 * VH, INK, lw=4)
    if allt:                              # every token at once: A (9 x 9) | Z rows (queries are the q row above)
        for i in range(9):
            y = Y_A + i * AH
            c.text(CX[0] - CWM / 2 - 16, y + AH / 2, it(SENT[i]), fs=22, ha="right", color=QC if i == I else INK)
            for k, x in enumerate(CX):
                cell(c, x - CWM / 2, y, CWM, AH, wfill(A[i, k], 0.6), ec="white", lw=2.5)
                c.text(x, y + AH / 2, num(A[i, k], 2), fs=FN, color=wtext(A[i, k], 0.6), z=7)
            for k in range(2):
                cell(c, XZ - ZW + k * ZW, y, ZW, AH, OUTG)
                c.text(XZ - ZW + (k + 0.5) * ZW, y + AH / 2, num(Z[i, k], 2), fs=FN, z=7)
        frame_box(c, CX[0] - CWM / 2, Y_A + I * AH, CX[-1] - CX[0] + CWM, AH, INK, lw=4)
        frame_box(c, XZ - ZW, Y_A + I * AH, 2 * ZW, AH, INK, lw=4)
        c.text(XZ, Y_A - 26, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$", fs=25)
    band = {
        0: W("each token starts as a vector") + r" $x_j$" + W(", here") + r" $d = 4$",
        1: W("three learned projections; for") + " " + it("it") + r": $q_{\mathit{it}} = x_{\mathit{it}} W_Q = "
           + tup(Q[I], 2).replace(".50", ".5").replace(".80", ".8") + "$",
        3: rf"$\div \sqrt{{d_k}} = \div \sqrt{{2}}$, " + W("softmax:") + " " + it("ban") + rf" $ {a_it[4]:.2f}$, "
           + it("court") + rf" ${a_it[1]:.2f}$" + W(": the bars from the start, now computed"),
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
        c.text(WD / 2, Y_BAND, band[show], fs=27)
        progress(c, STEPS, step, Y_PROG, w=360, fs=21)


def heatmap():
    """A alone, large: rows = queries, columns = keys, both labelled; row "it" outlined (for "Reading the weights")."""
    S_, x0, y0 = 120, 400, 300
    c = Canvas(1700, 1560)
    for i in range(9):
        c.text(x0 - 18, y0 + (i + 0.5) * S_, it(SENT[i]), fs=30, ha="right", color=QC if i == I else INK)
        c.ax.text(x0 + (i + 0.5) * S_ - 12, y0 - 16, it(SENT[i]), fontsize=30, rotation=50, ha="left",
                  va="bottom", rotation_mode="anchor", color=KC, zorder=6)
        for k in range(9):
            cell(c, x0 + k * S_, y0 + i * S_, S_, S_, wfill(A[i, k], 0.6), ec="white", lw=3)
            c.text(x0 + (k + 0.5) * S_, y0 + (i + 0.5) * S_, num(A[i, k], 2), fs=25, color=wtext(A[i, k], 0.6),
                   z=7)
    frame_box(c, x0, y0 + I * S_, 9 * S_, S_, INK, lw=5)
    c.text(x0 - 18, y0 - 60, W("query"), fs=27, color=QC, ha="right")
    c.text(x0 + 4.5 * S_, y0 + 9 * S_ + 60, W("each row: how much one word draws on every word"), fs=28,
           color=MUTED)
    c.text(x0 + 4.5 * S_, y0 + 9 * S_ + 112, W("every row sums to 1"), fs=28, color=MUTED)
    c.text(x0 + 9 * S_ + 20, y0 - 60, W("key"), fs=27, color=KC, ha="left")
    return c


if __name__ == "__main__":
    an = Anim("d2-s5-self-attention-it", WD, HT)
    an.add(lambda c: draw_idea(c, 0), 2600)
    an.add(lambda c: draw_idea(c, 1), 2800)
    an.add(lambda c: draw_idea(c, 2), 3400)
    an.add(lambda c: draw(c, 1, 0), 2200)
    an.add(lambda c: draw(c, 1, 1), 3600)
    for j in range(9):
        an.add(lambda c, j=j: draw(c, 2, 2, j=j), 1800 if j == 4 else 700, still=False)
    an.add(lambda c: draw(c, 2, 2, j=4, full=True), 2400)
    an.add(lambda c: draw(c, 3, 3), 2600)
    an.add(lambda c: draw(c, 4, 4), 2400)
    an.add(lambda c: draw(c, 4, 5), 3000)
    an.blend_to(lambda c: draw(c, 5, 6))
    an.add(lambda c: draw(c, 5, 6), 4400)
    an.write_gif()
    an.static(lambda c: draw(c, None, 6, static=True))
    c5a = an.canvas()                     # frame 5 without the W-product strip (for the "1 · Score" slide)
    draw(c5a, 1, 1, strip=False)
    c5a.fig.savefig(os.path.join(OUT, "d2-s5-self-attention-it-5a.png"), dpi=250, facecolor="white")
    heatmap().save("d2-s5-self-attention-it-heatmap", OUT)
    an.sheet(cols=2, width=1050)
    print("stills", len(an.stills), "q_it", Q[I], "scores", s_it.round(2), "weights", a_it.round(2), "z_it",
          z_it.round(2))
