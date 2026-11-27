"""d2-s7-block-net: option C of audit item 4 - the pre-norm transformer block as networks beside matrices, in the
pattern of Day 1 S2 part D (a network diagram laid beside its matrix product, one operation per click).

One canvas for every frame. Top strip: the block on its side (residual stream X -> Z -> X', two branches that read a
normalised copy and add back), the part in focus in full colour, the rest faded. Below it, the zoom on that part:
the network on the left, the same step as matrices on the right, with the row being followed outlined in both.

Toy numbers, all computed (n = 3 tokens "court overturned ban", d = 4, 4d = 16):
  X      = rows of the S6 toy embedding E_TOY (no position added, to keep the numbers short)
  LN     = layer norm with gamma = 1, beta = 0 (the learned scale and shift left out)
  attention: one head, d_k = 4; W^Q, W^K, W^V, W^O fixed-seed normal (sd 0.5) rounded to 1 decimal;
             A = softmax(Q K^T / 2), MHA = A V W^O
  FFN    = GELU(z W1) W2, W1 / W2 exactly those of d2-s7-mlp-per-token (seed 11), biases left out
Every printed matrix is rounded to 1 decimal and the next one is computed from the rounded values.
The 16 hidden units: 8 drawn (the first six, a break, the last two), in the network and the matrices.

Frames:
  -1  the whole block at a glance: X, attention (every row reads every row), Z, FFN (one network per row), X'
  -2  attention: the network across tokens beside A x V (row 'court' followed)
  -3  add: X + MHA(LN(X)) = Z, on the stream
  -4  FFN, first layer: LN(Z) x W1, then GELU (row 'court' through the network's first layer)
  -5  FFN, second layer: GELU(.) x W2
  -6  add: Z + FFN(LN(Z)) = X'
  -post  the whole block, post-norm (2017): norms on the stream after each add (its own numbers)
Colours (Day 2 rules): attention plum (A plum, V teal), FFN blue, GELU red, residual stream dark ink thick,
norms grey, data grey. No titles or sentences in the figure: the slide carries the words."""
import sys
from math import erf, sqrt
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from d2_s6_common import (Canvas, INK, MUTED, DARK, DATA, ACT, C_ATT, C_MLP, C_V, C_RES, LW_RES, LIGHT, tint, W,
                          arr, line, plus, rbox, cells, outline, snap, softmax, rows1, r2, E_TOY)

# ------------------------------------------------------------------ numbers
TOK = ["court", "overturned", "ban"]
X = E_TOY[[1, 2, 3]] + 0.0
ROW = 0                                                  # the row followed: 'court'


def r1(M):
    return r2(M, 1)


def ln(M):
    M = np.asarray(M, float)
    return r1((M - M.mean(1, keepdims=True)) / np.sqrt(M.var(1, keepdims=True) + 1e-5))


rng = np.random.default_rng(3)
WQ, WK, WV, WO = (np.round(rng.normal(0, .5, (4, 4)), 1) + 0.0 for _ in range(4))
rng = np.random.default_rng(11)                          # the FFN weights of d2-s7-mlp-per-token
W1 = np.round(rng.normal(0, .5, (4, 16)), 1) + 0.0
W2 = np.round(rng.normal(0, .5, (16, 4)), 1) + 0.0
gelu = np.vectorize(lambda z: 0.5 * z * (1 + erf(z / sqrt(2))))


def attention(Xin):
    Q, K, V = Xin @ WQ, Xin @ WK, r1(Xin @ WV)
    A = rows1(softmax(Q @ K.T / 2.0), dec=1)
    AV = r1(A @ V)
    return A, V, AV, r1(AV @ WO)


def ffn(Zin):
    H = gelu(Zin @ W1)
    return H, r1(H @ W2)


N1 = ln(X)
A, V, AV, MHA = attention(N1)
Z = r1(X + MHA)
N2 = ln(Z)
H, F = ffn(N2)
XP = r1(Z + F)
# post-norm (2017): Z = LN(X + MHA(X)), X' = LN(Z + FFN(Z))
_, _, _, MHA_P = attention(X)
Z_P = ln(X + MHA_P)
_, F_P = ffn(Z_P)
XP_P = ln(Z_P + F_P)

# ------------------------------------------------------------------ canvas and the strip
CW, CH = 2400, 1020
YS, YB = 196, 80                                         # strip: stream and branch heights
XG_X, XG_Z, XG_P = 70, 1150, 2330                        # the X, Z, X' glyphs
T1, N1X, ATX, P1 = 195, 318, 650, 945                    # tap, norm, attention, add (branch 1)
T2, N2X, FFX, P2 = 1235, 1350, 1675, 1985                # branch 2
PN1, PN2 = 1048, 2088                                    # post-norm: norms on the stream
GREYN = "#8a8a8a"
FS_NUM = 20                                              # numbers in the cells
FS_NOTE = 22                                             # the grey notes under the zoom


def fade(col, on):
    return col if on else tint(col, .3)


def glyph(c, x, y, s=15, on=True):
    cells(c, x - 2 * s, y - 1.5 * s, (3, 4), s, DATA if on else "#efefef", ec="#9a9a9a" if on else "#d2d2d2",
          lw=1.1, z=6)


def strip(c, focus, post=False):
    """focus: a set of 'norm1', 'att', 'add1', 'norm2', 'ffn', 'add2', or 'all'."""
    on = (lambda k: True) if focus == "all" else (lambda k: k in focus)
    stream_on = focus == "all" or bool({"add1", "add2"} & set(focus))
    sc = C_RES if stream_on else tint(C_RES, .45)
    line(c, (XG_X + 45, YS), (XG_P - 85, YS), color=sc, lw=LW_RES, z=2)
    arr(c, (XG_P - 95, YS), (XG_P - 50, YS), color=sc, lw=LW_RES, head=34, z=2)
    for x, lab, k in ((XG_X, r"$X$", "x"), (XG_Z, r"$Z$", "z"), (XG_P, r"$X'$", "p")):
        g_on = focus == "all" or (k == "x" and bool({"norm1", "att", "add1"} & set(focus))) or \
            (k == "z" and bool({"add1", "norm2", "ffn", "add2"} & set(focus))) or (k == "p" and "add2" in focus)
        glyph(c, x, YS, on=g_on)
        c.text(x, YS - 54, lab, fs=27, color=INK if g_on else "#b5b5b5")
        c.text(x, YS + 52, r"$n \times d$", fs=21, color=MUTED if g_on else "#c5c5c5")
    c.text((T1 + P1) / 2 - 20, YS + 44, W("residual stream"), fs=22, color=MUTED if stream_on else "#c5c5c5")
    for (t, nx, bx, p, pn, base, title, sub, kn, kb, ka, bw) in (
            (T1, N1X, ATX, P1, PN1, C_ATT, W("self-attention"), W("across tokens"), "norm1", "att", "add1", 340),
            (T2, N2X, FFX, P2, PN2, C_MLP, W("FFN, per token"), r"$d \to 4d \to d$", "norm2", "ffn",
             "add2", 400)):
        b_on = on(kb)
        c.ax.plot([t], [YS], "o", ms=12, color=sc, zorder=5)
        gl = "#6a6a6a" if (on(kn) or b_on) else "#cfcfcf"
        line(c, (t, YS), (t, YB), color=gl, lw=3.4, z=1)
        if post:
            arr(c, (t, YB), (bx - bw / 2, YB), color=gl, lw=3.4, head=22)
        else:
            arr(c, (t, YB), (nx - 60, YB), color=gl, lw=3.4, head=22)
            n_on = on(kn)
            rbox(c, nx, YB, 120, 60, W("norm"), ec=GREYN if n_on else "#d6d6d6", fc="white", lw=3,
                 fs=22, color=INK if n_on else "#b8b8b8", z=4)
            arr(c, (nx + 60, YB), (bx - bw / 2, YB), color=gl, lw=3.4, head=22)
        rbox(c, bx, YB, bw, 112, None, ec=fade(base, b_on), fc=tint(base, .12 if b_on else .04), lw=4 if b_on else 3,
             z=3)
        c.text(bx, YB - 24, title, fs=26, color=INK if b_on else "#b5b5b5", z=7)
        c.text(bx, YB + 26, sub, fs=21, color=MUTED if b_on else "#c8c8c8", z=7)
        a_on = on(ka)
        ol = "#6a6a6a" if (b_on or a_on) else "#cfcfcf"
        line(c, (bx + bw / 2, YB), (p, YB), color=ol, lw=3.4, z=1)
        arr(c, (p, YB), (p, YS - 28), color=ol, lw=3.4, head=22)
        c.text(p + 14, YB + 44, r"$n \times d$", fs=20, color=MUTED if (b_on or a_on) else "#c8c8c8", ha="left")
        plus(c, p, YS, r=26, color=INK if a_on else "#b8b8b8", lw=3.4 if a_on else 2.6)
        if post:
            rbox(c, pn, YS, 112, 56, W("norm"), ec=GREYN, fc="white", lw=3, fs=20, z=6)
    c.ax.plot([30, CW - 30], [300, 300], color="#e6e6e6", lw=1.6, zorder=0)


# ------------------------------------------------------------------ matrix helpers
SHOW = [0, 1, 2, 3, 4, 5, 14, 15]
BRK = 34
XL = 1000                                                # the token labels of the zoom's matrices end here


def grey(v, vmax=1.6):
    return tint("#4a4a4a", .06 + .45 * min(1, abs(v) / vmax))


def wt(base, vmax=1.2):
    return lambda v: tint(base, .12 + .75 * min(1, abs(v) / vmax))


def mat(c, x0, y0, M, S, fc, name=None, shape=None, hl=None, Sy=None, name_col=INK, frame=None, numbers=True):
    """A matrix (numbers to 1 decimal); hl = the row outlined; frame = a thin coloured outline."""
    Sy = Sy or S
    r, k = M.shape
    if numbers:
        cells(c, x0, y0, M, S, fc, dec=1, fs=FS_NUM, ec="#8a8a8a", Sy=Sy)
    else:
        cells(c, x0, y0, M, S, fc, ec="#8a8a8a", Sy=Sy, numbers=False)
    if frame:
        c.ax.add_patch(Rectangle((x0, y0), k * S, r * Sy, fc="none", ec=frame, lw=3, zorder=6))
    if hl is not None:
        outline(c, x0, y0 + hl * Sy, 1, 1, k * S, color=INK, lw=4.2, z=8, Sy=Sy)
    if name:
        c.text(x0 + k * S / 2, y0 - 40, name, fs=27, color=name_col)
    if shape:
        c.text(x0 + k * S / 2, y0 + r * Sy + 36, shape, fs=22, color=MUTED)
    return x0 + k * S


def wide(c, x0, y0, M, w, h, fc, hl=None, frame=None):
    """n x 16 (or 4 x 16) drawn as SHOW columns with a break; tints only."""
    rows = M.shape[0]
    for i in range(rows):
        for jj, j in enumerate(SHOW):
            x = x0 + jj * w + (BRK if jj >= 6 else 0)
            c.ax.add_patch(Rectangle((x, y0 + i * h), w, h, fc=fc(M[i, j]), ec="white", lw=1.1, zorder=2))
    c.text(x0 + 6 * w + BRK / 2, y0 + rows * h / 2, r"$\cdots$", fs=22, color="#6a6a6a", z=9)
    tot = 8 * w + BRK
    for a, b in ((x0, x0 + 6 * w), (x0 + 6 * w + BRK, x0 + tot)):
        if frame:
            c.ax.add_patch(Rectangle((a, y0), b - a, rows * h, fc="none", ec=frame, lw=2.6, zorder=6))
        if hl is not None:
            c.ax.add_patch(Rectangle((a, y0 + hl * h), b - a, h, fc="none", ec=INK, lw=4.2, zorder=8))
    return x0 + tot


def tall(c, x0, y0, M, w, fc, frame=None):
    """16 x 4 drawn as SHOW rows with a break."""
    for ii, i in enumerate(SHOW):
        y = y0 + ii * w + (BRK if ii >= 6 else 0)
        for j in range(M.shape[1]):
            c.ax.add_patch(Rectangle((x0 + j * w, y), w, w, fc=fc(M[i, j]), ec="white", lw=1, zorder=2))
    c.text(x0 + M.shape[1] * w / 2, y0 + 6 * w + BRK / 2, r"$\vdots$", fs=20, color="#6a6a6a", z=9)
    if frame:
        for a, b in ((y0, y0 + 6 * w), (y0 + 6 * w + BRK, y0 + 8 * w + BRK)):
            c.ax.add_patch(Rectangle((x0, a), M.shape[1] * w, b - a, fc="none", ec=frame, lw=2.6, zorder=6))
    return y0 + 8 * w + BRK


def op(c, x, y, s):
    c.text(x, y, s, fs=32, color=DARK)


def tok(t):
    return rf"$\mathit{{{t}}}$"


def toklabels(c, x, y0, h, hl=None, fs=22):
    for i, t in enumerate(TOK):
        c.text(x, y0 + (i + .5) * h, tok(t), fs=fs, ha="right", color=INK if hl is None or i == hl else "#9a9a9a")


def note(c, x, s):
    c.text(x, 975, s, fs=FS_NOTE, color=MUTED)


# ------------------------------------------------------------------ network helpers
def rowstrip(c, x, y, v, s=26, fc=None, on=True):
    """One token's row as a 1 x len(v) strip of tinted cells, centred on (x, y)."""
    k = len(v)
    for j, val in enumerate(v):
        f = (fc or grey)(val) if on else "#f3f3f3"
        c.ax.add_patch(Rectangle((x - k * s / 2 + j * s, y - s / 2), s, s, fc=f, ec="#8a8a8a" if on else "#d8d8d8",
                                 lw=1.2, zorder=4))


def att_tint(v):
    return tint(C_ATT, .15 + .5 * min(1, abs(v) / 1.5))


def att_net(c, xi, xo, ys, A, hl=None, s=26, wmax=16, vals_in=None, vals_out=None):
    """Attention as a network across tokens: every output row wired to every input row, width = weight."""
    xa, xb = xi + 2 * s + 6, xo - 2 * s - 6
    for i in range(3):
        for j in range(3):
            on = hl is None or i == hl
            col = C_ATT if on else "#e6dfe9"
            lw = (1.5 + wmax * A[i, j]) if on else (1 + 5 * A[i, j])
            c.ax.plot([xa, xb], [ys[j], ys[i]], color=col, lw=lw, zorder=2 if on else 1, solid_capstyle="round")
    for i in range(3):
        rowstrip(c, xi, ys[i], vals_in[i] if vals_in is not None else X[i], s=s)
        rowstrip(c, xo, ys[i], vals_out[i] if vals_out is not None else AV[i], s=s, fc=att_tint,
                 on=hl is None or i == hl)
    return xa, xb


def ffn_net(c, x0, x1, x2, yc, h_in, h_hid, layer=None, r=30, rh=20):
    """The FFN as a network d -> 4d -> d (8 of 16 hidden drawn). layer = 1 or 2 highlights that layer's edges."""
    yin = [yc + (i - 1.5) * h_in for i in range(4)]
    yh = [yc + (jj - 3.5) * h_hid + (h_hid * .5 if jj >= 6 else -h_hid * .1) for jj in range(8)]
    for L, (xa, ya, xb, yb_, Wm) in enumerate(((x0, yin, x1, yh, W1), (x1, yh, x2, yin, W2)), 1):
        for a in range(len(ya)):
            for b in range(len(yb_)):
                w = Wm[a, SHOW[b]] if L == 1 else Wm[SHOW[a], b]
                on = layer is None or layer == L
                col = tint(C_MLP, .25 + .75 * min(1, abs(w) / 1.2)) if on else "#e5eaf0"
                lw = (1.0 + 3.4 * min(1, abs(w) / 1.2)) if on else 1.2
                ra, rb = (r, rh) if L == 1 else (rh, r)
                p, q = np.array([xa, ya[a]]), np.array([xb, yb_[b]])
                d = (q - p) / np.linalg.norm(q - p)
                pa, qb = p + d * ra, q - d * rb
                c.ax.plot([pa[0], qb[0]], [pa[1], qb[1]], color=col, lw=lw, zorder=2 if on else 1,
                          solid_capstyle="round")
    for y in yin:
        c.ax.add_patch(Circle((x0, y), r, fc="white", ec=INK if layer in (None, 1) else "#a0a0a0", lw=2.8, zorder=4))
        c.ax.add_patch(Circle((x2, y), r, fc="white", ec=INK if layer in (None, 2) else "#a0a0a0", lw=2.8, zorder=4))
    for y in yh:
        c.ax.add_patch(Circle((x1, y), rh, fc="white", ec=INK, lw=2.4, zorder=4))
        t = np.linspace(-.7, .7, 30) * rh
        c.ax.plot(x1 + t, y - .55 * np.where(t > 0, t, t * .08) + .2 * rh, color=ACT, lw=2.2, zorder=5)
    c.text(x1, (yh[5] + yh[6]) / 2, r"$\vdots$", fs=20, color="#6a6a6a")
    return yin, yh


def lane_ffn(c, x, y, v_in, v_hid, v_out, s=17, gap=46):
    """One row through the FFN, as three strips: d -> 4d (8 of 16 drawn) -> d, blue arrows."""
    w_in, w_h = 4 * s, 8 * s
    xa = x
    rowstrip(c, xa + w_in / 2, y, v_in, s=s)
    xb = xa + w_in + gap
    arr(c, (xa + w_in + 6, y), (xb - 6, y), color=C_MLP, lw=3, head=16)
    rowstrip(c, xb + w_h / 2, y, v_hid, s=s)
    xc = xb + w_h + gap
    arr(c, (xb + w_h + 6, y), (xc - 6, y), color=C_MLP, lw=3, head=16)
    rowstrip(c, xc + w_in / 2, y, v_out, s=s, fc=lambda v: tint(C_MLP, .12 + .5 * min(1, abs(v) / 1.2)))
    return xa, xc + w_in


# ------------------------------------------------------------------ frames
def overview(c, post=False):
    strip(c, "all", post)
    Xs, Zs, Ps = (X, Z_P, XP_P) if post else (X, Z, XP)
    S = 68
    y0 = 540
    yc = y0 + 1.5 * S
    ys = [y0 + (i + .5) * S for i in range(3)]
    toklabels(c, 238, y0, S)
    xe = mat(c, 250, y0, Xs, S, lambda i, j, v: grey(v), name=r"$X$", shape=r"$n \times d$", numbers=False)
    # attention: every row reads every row
    arr(c, (xe + 12, yc), (xe + 62, yc), color="#6a6a6a", lw=3, head=20)
    xa, xb = att_net(c, xe + 120, xe + 500, ys, A, s=20, wmax=11)
    c.text(xe + 310, y0 - 100, W("attention"), fs=27, color=C_ATT)
    c.text(xe + 310, y0 - 56, W("every row reads every row"), fs=22, color=MUTED)
    xz = xe + 620
    arr(c, (xe + 548, yc), (xz - 12, yc), color="#6a6a6a", lw=3, head=20)
    xe = mat(c, xz, y0, Zs, S, lambda i, j, v: grey(v), name=r"$Z$", shape=r"$n \times d$", numbers=False)
    # FFN: each row through the same small network
    arr(c, (xe + 12, yc), (xe + 62, yc), color="#6a6a6a", lw=3, head=20)
    for i in range(3):
        xl, xr = lane_ffn(c, xe + 78, ys[i], ln(Zs)[i], ffn(ln(Zs))[0][i, SHOW], ffn(ln(Zs))[1][i])
    c.text((xe + 78 + xr) / 2, y0 - 100, W("FFN"), fs=27, color=C_MLP)
    c.text((xe + 78 + xr) / 2, y0 - 56, W("each row alone, same weights"), fs=22, color=MUTED)
    xp = xr + 70
    arr(c, (xr + 10, yc), (xp - 12, yc), color="#6a6a6a", lw=3, head=20)
    mat(c, xp, y0, Ps, S, lambda i, j, v: grey(v), name=r"$X'$", shape=r"$n \times d$", numbers=False)
    note(c, CW / 2, r"$n \times d$" + W(" in, ") + r"$n \times d$" + W(" out  (here ") + r"$n = 3$" +
         W(" tokens, ") + r"$d = 4$" + W(")"))


def att_frame(c):
    strip(c, {"norm1", "att"})
    ys = [500, 660, 820]
    xi, xo = 300, 700
    c.text(xi, 405, r"$\mathrm{LN}(X)$", fs=26)
    c.text(xo, 405, W("output rows"), fs=24, color=C_ATT)
    toklabels(c, xi - 2 * 26 - 16, ys[0] - 80, 160, hl=None)
    xa, xb = att_net(c, xi, xo, ys, A, hl=ROW, s=26, vals_in=N1, vals_out=AV)
    for j in range(3):                                   # the weights, by the input end of each highlighted edge
        f = .2
        x = xa + f * (xb - xa)
        y = ys[j] + f * (ys[ROW] - ys[j])
        c.text(x, y, f"${A[ROW, j]:.1f}$", fs=21, color=C_ATT, z=9, bbox=dict(fc="white", ec="none", pad=1.5))
    note(c, 500, W("each output row mixes every row"))
    S, Sy = 100, 90
    y0 = 545
    yc = y0 + 1.5 * Sy
    toklabels(c, XL, y0, Sy, hl=ROW)
    xa_ = XL + 12
    xe = mat(c, xa_, y0, A, S, lambda i, j, v: tint(C_ATT, .1 + .6 * v), name=r"$A$", shape=r"$n \times n$",
             hl=ROW, frame=C_ATT, Sy=Sy, name_col=C_ATT)
    c.text(xa_ + 1.5 * S, y0 - 92, r"$\mathrm{softmax}(QK^{\top}\!/\sqrt{d_k})$", fs=21, color=MUTED)
    op(c, xe + 50, yc, r"$\times$")
    xv = xe + 100
    xe = mat(c, xv, y0, V, S, lambda i, j, v: tint(C_V, .1 + .45 * min(1, abs(v) / 1.5)), name=r"$V$",
             shape=r"$n \times d$", frame=C_V, name_col=C_V, Sy=Sy)
    c.text(xv + 2 * S, y0 - 92, r"$\mathrm{LN}(X)\,W^V$", fs=21, color=MUTED)
    op(c, xe + 50, yc, r"$=$")
    xo_ = xe + 100
    mat(c, xo_, y0, AV, S, lambda i, j, v: att_tint(v), name=r"$AV$", shape=r"$n \times d$", hl=ROW, Sy=Sy)
    note(c, 1690, W("one head shown; ") + r"$h$" + W(" heads side by side, then ") + r"$\times\, W^O$")


def add_frame(c, which):
    if which == 1:
        strip(c, {"add1"})
        a, b, out, base = X, MHA, Z, C_ATT
        na, nb, no = r"$X$", r"$\mathrm{MHA}(\mathrm{LN}(X))$", r"$Z$"
    else:
        strip(c, {"add2"})
        a, b, out, base = Z, F, XP, C_MLP
        na, nb, no = r"$Z$", r"$\mathrm{FFN}(\mathrm{LN}(Z))$", r"$X'$"
    bt = lambda v: tint(base, .12 + .5 * min(1, abs(v) / 1.2))
    ys = [500, 660, 820]
    for i, y in enumerate(ys):
        line(c, (352, y), (630, y), color=C_RES, lw=6, z=1)
        arr(c, (610, y), (652, y), color=C_RES, lw=6, head=26, z=1)
        rowstrip(c, 300, y, a[i], s=26)
        c.text(300 - 2 * 26 - 16, y, tok(TOK[i]), fs=22, ha="right")
        arr(c, (480, y - 72), (480, y - 28), color=base, lw=3.4, head=20)
        rowstrip(c, 480, y - 92, b[i], s=18, fc=bt)
        plus(c, 480, y, r=24, color=INK, lw=3.2)
        rowstrip(c, 710, y, out[i], s=26)
    c.text(300, 405, na, fs=26)
    c.text(710, 405, no, fs=26)
    note(c, 480, W("each row: itself plus its correction"))
    S, Sy = 90, 90
    y0 = 545
    yc = y0 + 1.5 * Sy
    toklabels(c, XL + 50, y0, Sy)
    x = mat(c, XL + 62, y0, a, S, DATA, name=na, shape=r"$n \times d$", Sy=Sy)
    op(c, x + 50, yc, r"$+$")
    x = mat(c, x + 100, y0, b, S, lambda i, j, v: bt(v), name=nb, shape=r"$n \times d$", frame=base, Sy=Sy)
    op(c, x + 50, yc, r"$=$")
    mat(c, x + 100, y0, out, S, DATA, name=no, shape=r"$n \times d$", Sy=Sy)
    note(c, 1690, W("added to the stream: nothing replaced, still ") + r"$n \times d$")


def ffn_frame(c, layer):
    strip(c, {"norm2", "ffn"})
    x0, x1, x2, yc = 250, 460, 670, 660
    ffn_net(c, x0, x1, x2, yc, 96, 62, layer=layer)
    yin = [yc + (i - 1.5) * 96 for i in range(4)]
    for i, y in enumerate(yin):                          # court's numbers beside the nodes
        c.text(x0 - 44, y, f"${N2[ROW, i]:.1f}$", fs=FS_NUM, ha="right")
        if layer == 2:
            c.text(x2 + 44, y, f"${F[ROW, i]:.1f}$", fs=FS_NUM, ha="left", color=INK)
    c.text(x0 - 44, 395, tok("court"), fs=23, ha="right")
    for x, lab in ((x0, r"$d$"), (x1, r"$4d$"), (x2, r"$d$")):
        c.text(x, 395, lab, fs=23)
    c.text((x0 + x1) / 2 if layer == 1 else (x1 + x2) / 2, 395, r"$W_1$" if layer == 1 else r"$W_2$", fs=27,
           color=C_MLP)
    note(c, 460, W("the same ") + r"$W_1, W_2$" + W(" for every row"))
    S, Sy = 100, 90
    y0 = 545
    yc2 = y0 + 1.5 * Sy
    G = 34
    if layer == 1:
        XF = 930
        toklabels(c, XF, y0, Sy, hl=ROW)
        x = mat(c, XF + 12, y0, N2, S, DATA, name=r"$\mathrm{LN}(Z)$", shape=r"$n \times d$", hl=ROW, Sy=Sy)
        op(c, x + 45, yc2, r"$\times$")
        xw = x + 90
        yw = yc2 - 2 * G
        xe = wide(c, xw, yw, W1, G, G, wt(C_MLP), frame=C_MLP)
        c.text((xw + xe) / 2, yw - 40, r"$W_1$", fs=27, color=C_MLP)
        c.text((xw + xe) / 2, yw + 4 * G + 36, r"$d \times 4d$", fs=22, color=MUTED)
        op(c, xe + 45, yc2, r"$=$")
        xh = xe + 90
        xe = wide(c, xh, y0, H, 48, Sy, grey, hl=ROW)
        c.text((xh + xe) / 2 - 4, y0 - 40, r"$\mathrm{GELU}$", fs=27, color=ACT, ha="right")
        c.text((xh + xe) / 2 - 4, y0 - 40, r"$(\mathrm{LN}(Z)\,W_1)$", fs=27, ha="left")
        c.text((xh + xe) / 2, y0 + 3 * Sy + 36, r"$n \times 4d$", fs=22, color=MUTED)
        note(c, 1690, W("widen each row to ") + r"$4d$" + W(", then the non-linearity"))
    else:
        XF = 1060
        toklabels(c, XF, y0, Sy, hl=ROW)
        xh = XF + 12
        x = wide(c, xh, y0, H, 48, Sy, grey, hl=ROW)
        c.text((xh + x) / 2, y0 - 40, r"$\mathrm{GELU}(\cdot)$", fs=27, color=ACT)
        c.text((xh + x) / 2, y0 + 3 * Sy + 36, r"$n \times 4d$", fs=22, color=MUTED)
        op(c, x + 45, yc2, r"$\times$")
        xw = x + 90
        yw = yc2 - (8 * G + BRK) / 2
        ye = tall(c, xw, yw, W2, G, wt(C_MLP), frame=C_MLP)
        c.text(xw + 2 * G, yw - 38, r"$W_2$", fs=27, color=C_MLP)
        c.text(xw + 2 * G, ye + 34, r"$4d \times d$", fs=22, color=MUTED)
        op(c, xw + 4 * G + 45, yc2, r"$=$")
        mat(c, xw + 4 * G + 90, y0, F, S, lambda i, j, v: tint(C_MLP, .06 + .35 * min(1, abs(v) / 1.2)),
            name=r"$\mathrm{FFN}(\mathrm{LN}(Z))$", shape=r"$n \times d$", hl=ROW, Sy=Sy)
        note(c, 1690, W("project back to ") + r"$d$" + W(": each row is ") + r"$1 \times d$" + W(" again"))


def frame(k):
    c = Canvas(CW, CH)
    {1: lambda: overview(c), 2: lambda: att_frame(c), 3: lambda: add_frame(c, 1), 4: lambda: ffn_frame(c, 1),
     5: lambda: ffn_frame(c, 2), 6: lambda: add_frame(c, 2), 7: lambda: overview(c, post=True)}[k]()
    return c


if __name__ == "__main__":
    name = "d2-s7-block-net"
    for k in range(1, 7):
        snap(frame(k), f"{name}-{k}")
    snap(frame(7), f"{name}-post")
    print(name, "6 frames + post-norm;", "A row court:", A[ROW], "Z:", Z[ROW], "X':", XP[ROW])
