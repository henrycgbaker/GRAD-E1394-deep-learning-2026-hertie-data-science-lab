"""S5: CROSS-attention for ONE query, step by step with real numbers (scaled dot-product attention).
Shown after self-attention (d2-s5-self-attention-it): the same computation, but the writer (decoder) looks at the
reader's (encoder) states, so a tag across the top says so.  The decoder is about to write the 3rd German word "hob"; its state q = s_2 is the query (d_k = 3).
The five encoder states of "the court overturned the ban" are the keys AND the values (k_j = v_j = h_j, no
projections yet).  Frames: query and keys -> q . k_j for j = 1..5 (element products, then the sum) -> divide by
sqrt(d_k) -> e^(.) -> divide by the sum: weights alpha_j (sum to 1) -> the values -> each value times its
weight -> summed into the context c_3.
Grammar shared with the whole attention family: query on the left, keys along the top (one column per
source word = K^T), weights PLUM, values below, output on the right; since 2026-11-25 every data cell (q, keys, values,
scores, products, context) is on the grey value scale (0 mid grey, negatives lighter, positives darker).
Numbers: d2_s5_attn_common.ENC / DEC (shared with d2-s5-attention-per-step, where this is step 3).
2026-11-25 C3 restyle (c3_style.py): square cells, mid-dark grid, thin near-black frame round every vector / scalar,
light value shading (data greyscale; e^(.) on the nonnegative scale). No glows: keys and values here are the encoder
states h_j themselves (no W_K, W_V yet). The weight bars stay plum (a bar chart).
Writes d2-s5-attention-one-query-1..12.png, d2-s5-attention-one-query.gif, d2-s5-attention-one-query.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from c3_style import shade as c3shade, GRID as C3GRID, FRAME as C3FRAME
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

WD, HT = 2400, 2030
CX = [880 + 250 * j for j in range(5)]
VW = VH = 100                    # one vector entry (C3: square)
SW = SH = 100                   # one scalar cell (C3: square)
Y_TAG, Y_WORD = 36, 98
Y_K, Y_SC, Y_SS, Y_EX, Y_BASE, Y_V, Y_AV = 140, 490, 620, 750, 1170, 1210, 1550
BAR_W, BAR_SCALE = 130, 520
LX = 310                        # labels of the score rows end here (left of the query)
LX2 = 880 - 140 / 2 - 40        # labels of the other rows end here (left of the first column)
QX, QW = 330, 100               # query cells start here
XC = 2245                       # context column
XS = 1985                       # the sums (Sigma) to the right of the rows
FN = 18                         # numbers in cells
Y_BAND, Y_PROG = 1920, 1972
STEPS = ["query and keys", "scores", "scale", "softmax", "weigh values", "sum"]


def dgrey(v, vmax):
    """Data cells (C3): grey by v / max|v| of its matrix (c3_style.shade)."""
    return _hex(c3shade(float(np.clip(v / (vmax or 1.0), -1, 1))))


def pgrey(p, pmax):
    """Nonnegative data (here e^(.)), C3 prob scale: p / max."""
    return _hex(c3shade(float(np.clip(p / (pmax or 1.0), 0, 1)), prob=True))


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(round(255 * t) for t in rgb)


def c3frame(c, x, y, w, h, dim=False):
    c.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#cfcfcf" if dim else C3FRAME, lw=1.9, zorder=4,
                             joinstyle="miter"))


def dmat(c, x, y, M, cw, ch, vmax, nd=1, fs=17, dim=False):
    """A data matrix (or slice; vmax = max |v| of the whole matrix) on the soft grey scale, ink numbers."""
    M = np.atleast_2d(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            fc = dgrey(M[i, j], vmax)
            cell(c, x + j * cw, y + i * ch, cw, ch, blend_white(fc, 0.55) if dim else fc,
                 ec="#d8d8d8" if dim else C3GRID)
            c.text(x + (j + .5) * cw, y + (i + .5) * ch, num(M[i, j], nd), fs=fs, color=DIMTXT if dim else INK, z=6)
    c3frame(c, x, y, M.shape[1] * cw, M.shape[0] * ch, dim)


MKV = float(np.abs(ENC).max())  # max |v| of the keys / values (one matrix, ENC)


def vcol(c, x, y, v, color, t=0.32, nd=1, dim=False, shown=True, fs=FN, vmax=None):
    if not shown:
        for k in range(len(v)):
            ghost(c, x - VW / 2, y + k * VH, VW, VH)
        return
    dmat(c, x - VW / 2, y, np.array(v)[:, None], VW, VH, vmax or MKV, nd=nd, dim=dim, fs=fs)


def scal(c, x, y, v, nd=2, shown=True, dim=False, color=None, t=0.0, fs=FN, vmax=1.0, pos=False):
    if not shown:
        ghost(c, x - SW / 2, y, SW, SH)
        return
    fc = tint(color, t) if color else (pgrey(v, vmax) if pos else dgrey(v, vmax))   # scores: data, soft grey
    if dim:
        fc = blend_white(fc, 0.55)
    tc = INK
    cell(c, x - SW / 2, y, SW, SH, fc, ec="none")
    c3frame(c, x - SW / 2, y, SW, SH, dim)
    c.text(x, y + SH / 2, num(v, nd), fs=fs, color=DIMTXT if dim else tc, z=7)


def label(c, y, s, sub=None, color=INK, dim=False, x=None):
    LX = x or globals()["LX"]
    col = DIMTXT if dim else color
    if sub:
        c.text(LX, y - 19, s, fs=26, color=col, ha="right")
        c.text(LX, y + 25, sub, fs=21, color=DIMTXT if dim else MUTED, ha="right")
    else:
        c.text(LX, y, s, fs=26, color=col, ha="right")


def draw(c, step, j=None, show=0):
    """show: how far the computation has got (0 setup, 1 scores up to j, 2 scaled, 3 exp, 4 weights,
    5 values, 6 weighted values, 7 context)."""
    act = {  # which rows are 'live' (others drawn dimmed once done)
        0: {"k", "q"}, 1: {"k", "q", "sc"}, 2: {"sc", "ss"}, 3: {"ss", "ex"}, 4: {"ex", "w"},
        5: {"w", "v"}, 6: {"w", "v", "av"}, 7: {"av", "c", "w"}}[show]
    # the role of this figure: cross-attention, after self-attention
    c.text(20, Y_TAG, r"$\mathbf{cross\text{-}attention}$" + W(":  the writer (decoder) looks at the states of the"
                                                                  " reader (encoder)") + r" $h_j$",
           fs=23, color=DARK, ha="left")
    # words
    for x, w in zip(CX, SRC):
        c.text(x, Y_WORD, it(w), fs=27)
    # keys
    kd = "k" not in act
    label(c, Y_K + 1.5 * VH, W("keys") + r" $k_j = h_j$", dim=kd, color=KC, x=LX2)
    for jj, x in enumerate(CX):
        vcol(c, x, Y_K, K[jj], KC, dim=kd)
    # query
    qd = "q" not in act
    dmat(c, QX, Y_SC + SH / 2 - VH / 2, q[None, :], QW, VH, float(np.abs(q).max()), dim=qd, fs=FN)
    c.text(QX + 1.5 * QW, Y_SC - 30, r"$q = s_2$", fs=26, color=DIMTXT if qd else QC)
    c.text(QX + 1.5 * QW, Y_SC - 76, W("decoder, before") + " " + it("hob"), fs=21,
           color=DIMTXT if qd else MUTED)
    # rows of scalars
    label(c, Y_SC + SH / 2, r"$q \cdot k_j$", dim="sc" not in act and show >= 1)
    nsc = (j + 1 if show == 1 else 5) if show >= 1 else 0
    for jj, x in enumerate(CX):
        scal(c, x, Y_SC, s[jj], shown=jj < nsc, dim="sc" not in act, vmax=float(np.abs(s).max()))
    label(c, Y_SS + SH / 2, r"$\div \sqrt{d_k}$", dim="ss" not in act and show >= 2)
    for jj, x in enumerate(CX):
        scal(c, x, Y_SS, st[jj], shown=show >= 2, dim="ss" not in act, vmax=float(np.abs(st).max()))
    label(c, Y_EX + SH / 2, r"$e^{(\cdot)}$", dim="ex" not in act and show >= 3)
    for jj, x in enumerate(CX):
        scal(c, x, Y_EX, ex[jj], shown=show >= 3, dim="ex" not in act, vmax=float(ex.max()), pos=True)
    if show >= 3:
        c.text(XS, Y_EX + SH / 2, rf"$\Sigma = {EXSUM:.2f}$", fs=24, color=DIMTXT if "ex" not in act else DARK,
               ha="left")
    # weights
    wd = "w" not in act and show >= 4
    label(c, Y_BASE - 150, W("weights") + r" $\alpha_j$", color=AC, dim=wd, x=LX2)
    c.ax.plot([CX[0] - 110, CX[-1] + 110], [Y_BASE, Y_BASE], color="#bbbbbb", lw=1.6, zorder=2)
    for jj, x in enumerate(CX):
        if show >= 4:
            h = a[jj] * BAR_SCALE
            fc = tint(AC, 0.75) if not wd else tint(AC, 0.3)
            cell(c, x - BAR_W / 2, Y_BASE - h, BAR_W, h, fc, ec="none", z=3)
            c.text(x, Y_BASE - h - 26, num(a[jj], 2), fs=FN, color=DIMTXT if wd else AC, z=7)
        else:
            ghost(c, x - BAR_W / 2, Y_BASE - 36, BAR_W, 36)
    if show >= 4:
        c.text(XS, Y_BASE - 40, r"$\Sigma_j\, \alpha_j = 1$", fs=24, color=DIMTXT if wd else AC, ha="left")
    # values
    vd = "v" not in act and show >= 5
    label(c, Y_V + 1.5 * VH, W("values") + r" $v_j = h_j$", dim=vd, color=VC, x=LX2)
    for jj, x in enumerate(CX):
        vcol(c, x, Y_V, V[jj], VC, shown=show >= 5, dim=vd)
    # weighted values
    avd = "av" not in act and show >= 6
    label(c, Y_AV + 1.5 * VH, r"$\alpha_j\, v_j$", dim=avd, x=LX2)
    for jj, x in enumerate(CX):
        if show >= 6:
            dmat(c, x - VW / 2, Y_AV, AV[jj][:, None], VW, VH, float(np.abs(AV).max()), nd=2, dim=avd, fs=FN)
        else:
            vcol(c, x, Y_AV, V[jj], VC, shown=False)
    # context
    if show >= 7:
        c.text((CX[-1] + VW / 2 + XC - VW / 2) / 2, Y_AV + 1.5 * VH - 4, r"$\Sigma_j \rightarrow$", fs=28, color=DARK)
        dmat(c, XC - VW / 2, Y_AV, cvec[:, None], VW, VH, float(np.abs(cvec).max()), nd=2, fs=FN)
        frame_box(c, XC - VW / 2, Y_AV, VW, 3 * VH, color=INK, lw=4)
        c.text(XC, Y_AV - 36, r"$c_3$", fs=28)
        c.text(XC, Y_AV + 3 * VH + 34, W("context for") + " " + it("hob"), fs=21, color=MUTED)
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
    c.text(WD / 2, Y_BAND, band[show], fs=27, color=INK)
    if step is not None:
        progress(c, STEPS, step, Y_PROG, w=375, fs=20)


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
    A.sheet(cols=2, width=1050)
    print("weights", a.round(3), "context", cvec.round(3), "sum of shown alpha v", AV.round(2).sum(0))
