"""S5: attention for ONE query, step by step with real numbers (scaled dot-product attention).
The decoder is about to write the 3rd German word "hob"; its state q = s_2 is the query (d_k = 3).
The five encoder states of "the court overturned the ban" are the keys AND the values (k_j = v_j = h_j, no
projections yet).  Frames: query and keys -> q . k_j for j = 1..5 (element products, then the sum) -> divide by
sqrt(d_k) -> e^(.) -> divide by the sum: weights alpha_j (sum to 1) -> the values -> each value times its
weight -> summed into the context c_3.
Grammar shared with the whole attention family: query BLUE on the left, keys OCHRE along the top (one column per
source word = K^T), weights PLUM, values TEAL, output grey on the right.
Numbers: d2_s5_attn_common.ENC / DEC (shared with d2-s5-attention-per-step, where this is step 3).
Writes d2-s5-attention-one-query-1..12.png, d2-s5-attention-one-query.gif, d2-s5-attention-one-query.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from d2_s5_attn_common import (Anim, tup, SRC, ENC, DEC, QC, KC, VC, AC, INK, MUTED, DARK, OUTG, W, it, num, pnum, cell, ghost,
                               frame_box, matrix, progress, softmax, tint, blend_white, DIMTXT)

DK = 3
q = DEC[2]
K = V = ENC
s = K @ q                       # raw scores q . k_j
st = s / np.sqrt(DK)            # scaled
ex = np.exp(st)
a = ex / ex.sum()
AV = a[:, None] * V             # alpha_j v_j
cvec = AV.sum(0)
EXSUM = ex.round(2).sum()   # the sum of the numbers shown
assert a.argmax() == 2 and a.min() > 0.03

WD, HT = 2260, 1400
CX = [830 + 250 * j for j in range(5)]
VW, VH = 110, 50                 # one vector entry
SW, SH = 150, 54                # one scalar cell
Y_WORD, Y_K, Y_SC, Y_SS, Y_EX, Y_BASE, Y_V, Y_AV = 62, 104, 300, 378, 456, 770, 812, 1000
BAR_W, BAR_SCALE = 120, 380
LX = 380                        # row labels end here
QX, QW = 400, 92                       # query cells start here
XC = 2120                       # context column
Y_BAND, Y_PROG = 1228, 1300
STEPS = ["query and keys", "scores", "scale", "softmax", "weight the values", "sum"]


def vcol(c, x, y, v, color, t=0.32, nd=1, dim=False, shown=True, fs=17):
    if not shown:
        for k in range(len(v)):
            ghost(c, x - VW / 2, y + k * VH, VW, VH)
        return
    matrix(c, x - VW / 2, y, np.array(v)[:, None], VW, VH, color=color, t=t, nd=nd, dim=dim, fs=fs)


def scal(c, x, y, v, nd=2, shown=True, dim=False, color=None, t=0.0, fs=18):
    if not shown:
        ghost(c, x - SW / 2, y, SW, SH)
        return
    fc = tint(color, t) if color else "#efefef"
    if dim:
        fc = blend_white(fc, 0.55)
    cell(c, x - SW / 2, y, SW, SH, fc, ec="#c4c4c4" if dim else "#8a8a8a")
    c.text(x, y + SH / 2, num(v, nd), fs=fs, color=DIMTXT if dim else INK, z=7)


def label(c, y, s, sub=None, color=INK, dim=False):
    col = DIMTXT if dim else color
    if sub:
        c.text(LX, y - 16, s, fs=23, color=col, ha="right")
        c.text(LX, y + 20, sub, fs=19, color=DIMTXT if dim else MUTED, ha="right")
    else:
        c.text(LX, y, s, fs=23, color=col, ha="right")


def draw(c, step, j=None, show=0):
    """show: how far the computation has got (0 setup, 1 scores up to j, 2 scaled, 3 exp, 4 weights,
    5 values, 6 weighted values, 7 context)."""
    act = {  # which rows are 'live' (others drawn dimmed once done)
        0: {"k", "q"}, 1: {"k", "q", "sc"}, 2: {"sc", "ss"}, 3: {"ss", "ex"}, 4: {"ex", "w"},
        5: {"w", "v"}, 6: {"w", "v", "av"}, 7: {"av", "c", "w"}}[show]
    # words
    for x, w in zip(CX, SRC):
        c.text(x, Y_WORD, it(w), fs=26, color=INK if show < 5 or w == "overturned" else INK)
    # keys
    kd = "k" not in act
    label(c, Y_K + 1.5 * VH, W("keys") + r" $k_j$", r"$=$ " + W("encoder states") + r" $h_j$", KC, dim=kd)
    for jj, x in enumerate(CX):
        vcol(c, x, Y_K, K[jj], KC, dim=kd)
    # query
    qd = "q" not in act
    matrix(c, QX, Y_SC + SH / 2 - VH / 2, q[None, :], QW, VH, color=QC, t=0.38, dim=qd, fs=16)
    c.text(QX + 1.5 * QW, Y_SC - 30, r"$q = s_2$", fs=23, color=DIMTXT if qd else QC)
    c.text(QX + 1.5 * QW, Y_SC - 72, W("decoder, before") + " " + it("hob"), fs=16,
           color=DIMTXT if qd else MUTED)
    # rows of scalars
    label(c, Y_SC + SH / 2, r"$q \cdot k_j$", dim="sc" not in act and show >= 1)
    nsc = (j + 1 if show == 1 else 5) if show >= 1 else 0
    for jj, x in enumerate(CX):
        scal(c, x, Y_SC, s[jj], shown=jj < nsc, dim="sc" not in act)
    label(c, Y_SS + SH / 2, r"$\div \sqrt{d_k}$", dim="ss" not in act and show >= 2)
    for jj, x in enumerate(CX):
        scal(c, x, Y_SS, st[jj], shown=show >= 2, dim="ss" not in act)
    label(c, Y_EX + SH / 2, r"$e^{(\cdot)}$", dim="ex" not in act and show >= 3)
    for jj, x in enumerate(CX):
        scal(c, x, Y_EX, ex[jj], shown=show >= 3, dim="ex" not in act)
    if show >= 3:
        c.text(1960, Y_EX + SH / 2, rf"$\Sigma = {EXSUM:.2f}$", fs=21, color=DIMTXT if "ex" not in act else DARK,
               ha="left")
    # weights
    wd = "w" not in act and show >= 4
    label(c, Y_BASE - 70, W("weights") + r" $\alpha_j$", color=AC, dim=wd)
    c.ax.plot([CX[0] - 110, CX[-1] + 110], [Y_BASE, Y_BASE], color="#bbbbbb", lw=1.6, zorder=2)
    for jj, x in enumerate(CX):
        if show >= 4:
            h = a[jj] * BAR_SCALE
            fc = tint(AC, 0.75) if not wd else tint(AC, 0.3)
            cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, fc, ec="none", z=3)
            c.text(x, Y_BASE - h - 24, num(a[jj], 2), fs=20, color=DIMTXT if wd else AC, z=7)
        else:
            ghost(c, x - BAR_W / 2, Y_BASE - 36, BAR_W, 36)
    if show >= 4:
        c.text(1960, Y_BASE - 40, r"$\Sigma_j\, \alpha_j = 1$", fs=21, color=DIMTXT if wd else AC, ha="left")
    # values
    vd = "v" not in act and show >= 5
    label(c, Y_V + 1.5 * VH, W("values") + r" $v_j$", r"$=$ " + W("encoder states") + r" $h_j$", VC, dim=vd)
    for jj, x in enumerate(CX):
        vcol(c, x, Y_V, V[jj], VC, shown=show >= 5, dim=vd)
    # weighted values
    avd = "av" not in act and show >= 6
    label(c, Y_AV + 1.5 * VH, r"$\alpha_j\, v_j$", dim=avd)
    for jj, x in enumerate(CX):
        if show >= 6:
            matrix(c, x - VW / 2, Y_AV, AV[jj][:, None], VW, VH, fills=lambda i, k, jj=jj: tint(VC, 0.1 + 0.8 * a[jj]),
                   nd=2, dim=avd, fs=15.5, txtcol=INK)
        else:
            vcol(c, x, Y_AV, V[jj], VC, shown=False)
    # context
    if show >= 7:
        c.text((CX[-1] + VW / 2 + XC - VW / 2) / 2, Y_AV + 1.5 * VH - 4, r"$\Sigma_j \rightarrow$", fs=26, color=DARK)
        matrix(c, XC - VW / 2, Y_AV, cvec[:, None], VW, VH, color="#999999", fills=lambda i, k: OUTG, nd=2, fs=15.5)
        frame_box(c, XC - VW / 2, Y_AV, VW, 3 * VH, color=INK, lw=4)
        c.text(XC, Y_AV - 34, r"$c_3$", fs=26)
        c.text(XC, Y_AV + 3 * VH + 30, W("context for") + " " + it("hob"), fs=16, color=MUTED)
    else:
        for k in range(3):
            ghost(c, XC - VW / 2, Y_AV + k * VH, VW, VH)
    # highlights for the current sub-step
    if show == 1:
        frame_box(c, QX, Y_SC + SH / 2 - VH / 2, 3 * QW, VH, color=INK, lw=4)
        frame_box(c, CX[j] - VW / 2, Y_K, VW, 3 * VH, color=INK, lw=4)
        frame_box(c, CX[j] - SW / 2, Y_SC, SW, SH, color=INK, lw=4)
    if show in (2, 3):
        frame_box(c, CX[2] - SW / 2, (Y_SS if show == 2 else Y_EX), SW, SH, color=INK, lw=4)
    if show == 4:
        h = a[2] * BAR_SCALE
        frame_box(c, CX[2] - BAR_W / 2, Y_BASE - h, BAR_W, h, color=INK, lw=4)
    if show == 6:
        frame_box(c, CX[2] - VW / 2, Y_AV, VW, 3 * VH, color=INK, lw=4)
    # arithmetic band
    band = {
        0: r"$d_k = 3$" + W(":  every query and key has 3 numbers"),
        2: rf"$\sqrt{{3}} = 1.73$:   ${s[2]:.2f} \,/\, 1.73 = {st[2]:.2f}$",
        3: rf"$e^{{{st[2]:.2f}}} = {ex[2]:.2f}$" + W(":  every score now positive"),
        4: rf"$\alpha_j = e^{{\tilde s_j}} / \Sigma$:   $\alpha_3 = {ex[2]:.2f} \,/\, {ex.sum():.2f} = {a[2]:.2f}$",
        5: W("same encoder states, now read as content"),
        6: rf"$\alpha_3\, v_3 = {a[2]:.2f} \times {tup(V[2], 1)} = "
           rf"{tup(AV[2], 2)}$",
        7: rf"$c_3 = \Sigma_j\, \alpha_j v_j = {tup(cvec, 2)}$" +
           W(":  mostly") + " " + it("overturned"),
    }
    if show == 1:
        band[1] = fix_band(q * K[j], j)
    c.text(WD / 2, Y_BAND, band[show], fs=24, color=INK)
    if step is not None:
        progress(c, STEPS, step, Y_PROG)


def fix_band(prods, j):
    """q . k_j written out: element products, then the sum (signs tidy)."""
    terms = " + ".join(f"({num(q[k])[1:-1]})({num(K[j][k])[1:-1]})" for k in range(3))
    sums = num(prods[0], 2)[1:-1]
    for p in prods[1:]:
        sums += (" - " + num(-p, 2)[1:-1]) if p < 0 else (" + " + num(p, 2)[1:-1])
    return rf"$q \cdot k_{j + 1} = {terms} = {sums} = {s[j]:.2f}$"


if __name__ == "__main__":
    A = Anim("d2-s5-attention-one-query", WD, HT)
    A.add(lambda c: draw(c, 0, show=0), 2200)
    for j in range(5):
        A.add(lambda c, j=j: draw(c, 1, j=j, show=1), 2000 if j == 0 else 1500)
    A.add(lambda c: draw(c, 2, show=2), 2000)
    A.add(lambda c: draw(c, 3, show=3), 2000)
    A.add(lambda c: draw(c, 3, show=4), 2200)
    A.add(lambda c: draw(c, 4, show=5), 1800)
    A.add(lambda c: draw(c, 4, show=6), 2200)
    A.add(lambda c: draw(c, 5, show=7), 4000)
    A.write_gif()
    A.static(lambda c: draw(c, None, show=7))
    A.sheet()
    print("weights", a.round(3), "context", cvec.round(3), "sum of shown alpha v", AV.round(2).sum(0))
