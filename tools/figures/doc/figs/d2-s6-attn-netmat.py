"""S6 part C, option C ("network + matrices"): the S2 section D pattern for attention, a node-and-edge network
beside the matrix product it computes, built one operation per click, with the real numbers of the running example
of d2-s6-attn-unpacked.py ("the court overturned the ban because it was unlawful", d = 8, d_k = d_v = 4).

The network is always token 'it': its embedding x_it, its query q_it, and what it does with every key and value.
Each click fills the matrix cells it computes and lights the edges that compute them.

Outputs (d2-s6-n-*.png; each slide's frames share one canvas)
  proj-1..6     x_it -> q_it, k_it, v_it through W_Q, W_K, W_V, beside X W = Q / K / V: X; one cell of Q;
                row 'it' of Q; all of Q; K; V
  score-1..4    q_it wired to every key, beside S = Q K^T (K^T above S): empty; s_it,ban; row 'it'; every row
  smax-1..3     the same edges re-weighted by softmax, beside S over A: S; row 'it' of A; every row
  blend-1..4    every value wired to z_it, edge width = weight, beside Z = A V (V above Z): empty; z_it,1;
                row 'it'; every row
  flow-1..6     the whole pipeline for token 'it' as one network, beside every matrix as shapes:
                X; Q, K, V; S; A; Z; rows carried through
Run from this folder: python d2-s6-attn-netmat.py"""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from nn_style import Canvas, BLUE, TEAL, PLUM, OCHRE, MUTED

_spec = importlib.util.spec_from_file_location("attn_unpacked", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                             "d2-s6-attn-unpacked.py"))
U = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(U)

X, WQ, WK, WV, Q, K, V, S, ST, A, Z = U.X, U.WQ, U.WK, U.WV, U.Q, U.K, U.V, U.S, U.ST, U.A, U.Z
SENT, IT, BAN, n, d, dk = U.SENT, U.IT, U.BAN, U.n, U.d, U.dk
INK, DARK, RED, LIGHT, LIGHTTXT = U.INK, U.DARK, U.RED, U.LIGHT, U.LIGHTTXT
mat, box, arrow, name, dims, fmt, mix, shade, it = U.mat, U.box, U.arrow, U.name, U.dims, U.fmt, U.mix, U.shade, U.it
FAINT = "#ececec"
fX, fQ, fK, fV, fS, fZ, fA = U.fX, U.fQ, U.fK, U.fV, U.fS, U.fZ, U.fA


def save(c, stem, W, H):
    U.save(c, stem, W, H)


# ---------------------------------------------------------------- drawing helpers
def circ(c, x, y, r, ec=INK, fc="white", lw=3.2, dashed=False, z=6):
    c.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, ls=(0, (3, 3)) if dashed else "-", zorder=z))


def edge(c, p, q, color, lw, alpha=1.0, z=3):
    c.ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, alpha=alpha, zorder=z, solid_capstyle="round")


def label(c, x, y, s, fs=15, color=INK, ha="center", z=9, pad=1.5):
    c.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va="center", zorder=z,
              bbox=dict(fc="white", ec="none", pad=pad))


def words_v(c, x, y, S_, color=INK, fs=17, rows=range(n)):
    """Column labels written upwards from y, centred on each column."""
    for j in rows:
        c.ax.text(x + (j + .5) * S_, y, it(SENT[j]), fontsize=fs, color=color, ha="left", va="center",
                  rotation=90, rotation_mode="anchor", zorder=7)


def vec(v, dec=2):
    return "$(" + ",\\ ".join("{" + fmt(x, dec)[1:-1] + "}" for x in v) + ")$"


# ---------------------------------------------------------------- the attention network for token 'it'
class Net:
    """q_it on the left, one pill per token (key half ochre | value half teal), z_it on the right."""

    def __init__(self, x0, y0, step=74, xq=None, xp=None, xz=None, pw=180, ph=50):
        self.step, self.pw, self.ph = step, pw, ph
        self.ys = [y0 + step * j for j in range(n)]
        self.ym = (self.ys[0] + self.ys[-1]) / 2
        self.xq = xq if xq is not None else x0
        self.xp = xp if xp is not None else x0 + 360
        self.xz = xz if xz is not None else self.xp + pw + 300
        self.rq = 40

    def pill(self, c, j, kcol=OCHRE, vcol=TEAL, word_col=INK, fade=False, hl=False):
        x, y, w, h = self.xp, self.ys[j] - self.ph / 2, self.pw, self.ph
        kc = mix("#ffffff", kcol, 0.28 if not fade else 0.10)
        vc = mix("#ffffff", vcol, 0.28 if not fade else 0.10)
        c.ax.add_patch(Rectangle((x, y), w / 2, h, fc=kc, ec="none", zorder=5))
        c.ax.add_patch(Rectangle((x + w / 2, y), w / 2, h, fc=vc, ec="none", zorder=5))
        c.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc="none",
                                      ec=INK if hl else "#8a8a8a", lw=4 if hl else 1.6, zorder=6))
        c.text(x + w / 2, self.ys[j], it(SENT[j]), fs=20, color=LIGHTTXT if fade else word_col, z=7)

    def pills(self, c, fade=False, hl=()):
        for j in range(n):
            self.pill(c, j, fade=fade, hl=j in hl)
        c.text(self.xp + self.pw / 4, self.ys[0] - 62, r"$\mathbf{k}_j$", fs=24, color=LIGHTTXT if fade else OCHRE)
        c.text(self.xp + 3 * self.pw / 4, self.ys[0] - 62, r"$\mathbf{v}_j$", fs=24,
               color=LIGHTTXT if fade else TEAL)

    def query(self, c, on=True, values=True):
        circ(c, self.xq, self.ym, self.rq, ec=BLUE if on else LIGHT, fc=mix("#ffffff", BLUE, 0.25) if on else "white",
             lw=4, dashed=not on)
        c.text(self.xq, self.ym, r"$\mathbf{q}_{it}$", fs=24, color=INK if on else LIGHTTXT, z=8)
        if values and on:
            c.text(self.xq - 60, self.ys[-1] + 75, r"$\mathbf{q}_{it} = $" + vec(Q[IT], 1), fs=16, color=BLUE,
                   ha="left")

    def out(self, c, on=True, vals=None):
        circ(c, self.xz, self.ym, self.rq, ec=INK if on else LIGHT, fc=mix("#ffffff", "#8c8c8c", 0.3) if on else "white",
             lw=4, dashed=not on)
        c.text(self.xz, self.ym, r"$\mathbf{z}_{it}$", fs=24, color=INK if on else LIGHTTXT, z=8)
        if vals is not None:
            c.text(self.xz + self.rq + 20, self.ys[-1] + 75, r"$\mathbf{z}_{it} = $" + vals, fs=16, color=INK,
                   ha="right")

    def q_edges(self, c, which, labels=None, color=DARK, widths=None, faint_rest=True):
        """Edges q_it -> key half of each pill; labels[j] written on edge j near the pill."""
        p = (self.xq + self.rq, self.ym)
        for j in range(n):
            q = (self.xp, self.ys[j])
            if j in which:
                edge(c, p, q, color, widths[j] if widths is not None else 2.6)
                if labels is not None:
                    t = 0.80
                    label(c, p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), labels[j], fs=15,
                          color=INK)
            elif faint_rest:
                edge(c, p, q, FAINT, 1.4)

    def v_edges(self, c, which, labels=None, color=TEAL, widths=None, faint_rest=True):
        q = (self.xz - self.rq, self.ym)
        for j in range(n):
            p = (self.xp + self.pw, self.ys[j])
            if j in which:
                edge(c, p, q, color, widths[j] if widths is not None else 2.6)
                if labels is not None:
                    t = 0.22
                    label(c, p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), labels[j], fs=15, color=INK)
            elif faint_rest:
                edge(c, p, q, FAINT, 1.4)


def aw(a):
    return [1.2 + 11 * x for x in a]


# ---------------------------------------------------------------- item 2: the projections x_it -> q, k, v
def proj(stage):
    """1 X; 2 one cell of Q (q_it,1); 3 row 'it' of Q; 4 all of Q; 5 K; 6 V."""
    W_, H_ = 2290, 830
    c = Canvas(W_, H_)
    # network
    xi, ri = 160, 39
    yi = np.linspace(150, 735, d)
    xo, ro, so, gap = 590, 22, 52, 38
    yo = {g: [120 + g * (4 * so + gap) + so * l for l in range(dk)] for g in range(3)}
    cols, Ws, outs, Wn, On = (BLUE, OCHRE, TEAL), (WQ, WK, WV), (Q, K, V), \
        (r"$\mathbf{W}_Q$", r"$\mathbf{W}_K$", r"$\mathbf{W}_V$"), (r"$\mathbf{Q}$", r"$\mathbf{K}$", r"$\mathbf{V}$")
    small = (r"$\mathbf{q}_{it}$", r"$\mathbf{k}_{it}$", r"$\mathbf{v}_{it}$")
    g_cur = 0 if stage <= 4 else stage - 4                    # the projection this click is about
    wmax = max(np.abs(M).max() for M in Ws)
    for g in range(3):
        done = g < g_cur
        cur = g == g_cur and stage >= 2
        for l in range(dk):
            on_l = cur and (stage != 2 or l == 0)
            for k in range(d):
                p, q = (xi + ri, yi[k]), (xo - ro, yo[g][l])
                if on_l:
                    edge(c, p, q, cols[g], 0.8 + 3.4 * abs(Ws[g][k, l]) / wmax, alpha=0.9)
                elif done:
                    edge(c, p, q, cols[g], 0.6 + 1.6 * abs(Ws[g][k, l]) / wmax, alpha=0.22)
                else:
                    edge(c, p, q, FAINT, 0.9)
            filled = done or on_l
            circ(c, xo, yo[g][l], ro, ec=cols[g] if filled else LIGHT,
                 fc=mix("#ffffff", cols[g], 0.3) if filled else "white", lw=3, dashed=not filled)
            if filled:
                c.text(xo + ro + 12, yo[g][l], fmt(outs[g][IT, l], 1), fs=15, ha="left",
                       color=INK if (cur or not done) else DARK)
        c.text(xo + ro + 95, (yo[g][0] + yo[g][-1]) / 2, small[g], fs=24,
               color=cols[g] if (done or cur) else LIGHTTXT, ha="left")
    for k in range(d):
        circ(c, xi, yi[k], ri, ec=INK, fc=fX(X[IT, k]), lw=3)
        c.text(xi, yi[k], fmt(X[IT, k], 1), fs=13, z=8)
    c.text(xi, 72, r"$\mathbf{x}_{it}$", fs=26)
    # matrices: X x W = out
    Sx, Sy, y0 = 70, 44, 230
    xX = 990
    xW = xX + d * Sx + 75
    yW = y0 + (n - d) * Sy / 2
    xO = xW + dk * Sx + 75
    U.words_left(c, xX - 14, y0, Sy, fs=19)
    mat(c, xX, y0, X, Sx, fX, fs=13, Sy=Sy)
    box(c, xX, y0 + IT * Sy, 1, d, Sx, color=INK, lw=4, Sy=Sy)
    name(c, xX + d * Sx / 2, y0 - 55, r"$\mathbf{X}$")
    c.text(xX + d * Sx + 37, y0 + n * Sy / 2, r"$\times$", fs=30, color=DARK)
    c.text(xW + dk * Sx + 37, y0 + n * Sy / 2, r"$=$", fs=30, color=DARK)
    g = g_cur
    col = cols[g]
    wOn = stage >= 2
    mat(c, xW, yW, Ws[g], Sx, shade(col, Ws[g].min(), Ws[g].max()), show=wOn, fs=13, Sy=Sy)
    name(c, xW + dk * Sx / 2, y0 - 55, Wn[g], color=col if wOn else LIGHTTXT)
    if stage == 2:
        show = lambda i, j: i == IT and j == 0          # noqa: E731
    elif stage == 3:
        show = lambda i, j: i == IT                     # noqa: E731
    else:
        show = stage >= 4
    fo = (fQ, fK, fV)[g]
    mat(c, xO, y0, outs[g], Sx, fo, show=show, fs=13, Sy=Sy)
    name(c, xO + dk * Sx / 2, y0 - 55, On[g], color=col if wOn else LIGHTTXT)
    if stage == 2:
        box(c, xW, yW, d, 1, Sx, color=col, lw=4.5, Sy=Sy)
        box(c, xO, y0 + IT * Sy, 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    elif stage >= 3:
        box(c, xO, y0 + IT * Sy, 1, dk, Sx, color=col, lw=4.5, Sy=Sy)
    if stage >= 4:
        yd = y0 + n * Sy + 45
        dims(c, xX + d * Sx / 2, yd, r"$n \times d$")
        dims(c, xW + dk * Sx / 2, yd, r"$d \times d_k$" if g < 2 else r"$d \times d_v$")
        dims(c, xO + dk * Sx / 2, yd, r"$n \times d_k$" if g < 2 else r"$n \times d_v$")
    save(c, f"d2-s6-n-proj-{stage}", W_, H_)


# ---------------------------------------------------------------- item 3: scores, softmax, blend for one query
def net_at(H_, x0=140, y_off=0):
    step = 74
    y0 = (H_ - step * (n - 1)) / 2 - 25 + y_off
    return Net(x0, y0, step=step, xq=x0, xp=x0 + 400, xz=x0 + 400 + 170 + 230, pw=170)


def pills(c, net, kon=True, von=True, hl=()):
    for j in range(n):
        x, y, w, h = net.xp, net.ys[j] - net.ph / 2, net.pw, net.ph
        c.ax.add_patch(Rectangle((x, y), w / 2, h, fc=mix("#ffffff", OCHRE, 0.32 if kon else 0.08), ec="none",
                                 zorder=5))
        c.ax.add_patch(Rectangle((x + w / 2, y), w / 2, h, fc=mix("#ffffff", TEAL, 0.32 if von else 0.08),
                                 ec="none", zorder=5))
        c.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK if j in hl else "#9a9a9a",
                                 lw=4 if j in hl else 1.5, zorder=6))
        c.text(x + w / 2, net.ys[j], it(SENT[j]), fs=20, color=INK, z=7)
    c.text(net.xp + net.pw / 4, net.ys[0] - 58, r"$\mathbf{k}_j$", fs=24, color=OCHRE if kon else LIGHTTXT)
    c.text(net.xp + 3 * net.pw / 4, net.ys[0] - 58, r"$\mathbf{v}_j$", fs=24, color=TEAL if von else LIGHTTXT)


def score(stage):
    """1 Q, K^T, S empty; 2 one cell s_it,ban; 3 row 'it'; 4 every row (dims)."""
    W_, H_ = 2340, 930
    c = Canvas(W_, H_)
    net = net_at(H_, y_off=40)
    which = [] if stage == 1 else ([BAN] if stage == 2 else list(range(n)))
    net.q_edges(c, which, labels=[fmt(v, 2) for v in S[IT]], color=DARK)
    net.v_edges(c, [])
    pills(c, net, von=False, hl=which if stage == 2 else ())
    net.query(c)
    net.out(c, on=False)
    # Q left of S, K^T above S
    Sx, Sy = 74, 42
    xQ = 1300
    xS = xQ + dk * Sx + 40
    yK = 205
    yS = yK + dk * Sy + 34
    U.words_left(c, xQ - 14, yS, Sy, color=BLUE, fs=19)
    mat(c, xQ, yS, Q, Sx, fQ, fs=13, Sy=Sy)
    mat(c, xS, yK, K.T, Sx, fK, fs=13, Sy=Sy)
    words_v(c, xS, yK - 12, Sx, color=OCHRE, fs=18)
    c.text(xQ + dk * Sx - 10, yK + dk * Sy / 2 - 15, r"$\mathbf{K}^{\top}$", fs=30, color=OCHRE, ha="right")
    if stage == 1:
        show = False
    elif stage == 2:
        show = lambda i, j: i == IT and j == BAN        # noqa: E731
    elif stage == 3:
        show = lambda i, j: i == IT                     # noqa: E731
    else:
        show = True
    mat(c, xS, yS, S, Sx, fS, show=show, dec=2, fs=13, Sy=Sy)
    yN = yS + n * Sy + 42
    name(c, xQ + dk * Sx / 2, yN, r"$\mathbf{Q}$", color=BLUE)
    name(c, xS + n * Sx / 2, yN, r"$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top}$")
    if stage >= 2:
        box(c, xQ, yS + IT * Sy, 1, dk, Sx, color=BLUE, lw=4.5, Sy=Sy)
    if stage == 2:
        box(c, xS + BAN * Sx, yK, dk, 1, Sx, color=OCHRE, lw=4.5, Sy=Sy)
        box(c, xS + BAN * Sx, yS + IT * Sy, 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    elif stage >= 3:
        box(c, xS, yS + IT * Sy, 1, n, Sx, color=INK, lw=4.5, Sy=Sy)
    if stage >= 4:
        yd = yN + 50
        dims(c, xQ + dk * Sx / 2, yd, r"$n \times d_k$")
        dims(c, xS + n * Sx / 2, yd, r"$n \times n$")
        dims(c, xQ + dk * Sx / 2 - 60, yK + dk * Sy / 2 + 55, r"$d_k \times n$")
    save(c, f"d2-s6-n-score-{stage}", W_, H_)


def smax(stage):
    """1 S, A empty; 2 row 'it' of A; 3 every row."""
    W_, H_ = 2340, 1050
    c = Canvas(W_, H_)
    net = net_at(H_, y_off=50)
    if stage == 1:
        net.q_edges(c, range(n), labels=[fmt(v, 2) for v in S[IT]], color=DARK)
    else:
        net.q_edges(c, range(n), labels=[fmt(v, 2) for v in A[IT]], color=PLUM, widths=aw(A[IT]))
    net.v_edges(c, [])
    pills(c, net, von=False)
    net.query(c)
    net.out(c, on=False)
    Sx, Sy = 74, 38
    xM = 1300
    yS = 215
    yA = yS + n * Sy + 110
    U.words_left(c, xM - 14, yS, Sy, fs=19)
    U.words_left(c, xM - 14, yA, Sy, fs=19)
    words_v(c, xM, yS - 12, Sx, color=OCHRE, fs=18)
    mat(c, xM, yS, S, Sx, fS, dec=2, fs=13, Sy=Sy)
    c.text(xM + n * Sx + 150, yS + n * Sy / 2, r"$\mathbf{S}$", fs=30, ha="left")
    ym = yS + n * Sy + 55
    arrow(c, (xM + 60, ym - 32), (xM + 60, ym + 32), lw=3.4)
    c.text(xM + 100, ym, r"$\div \sqrt{d_k}$", fs=26, color=DARK, ha="left")
    c.text(xM + 260, ym, r"$\mathrm{softmax}$", fs=26, color=RED, ha="left")
    c.text(xM + 480, ym, r"$\mathrm{row\ by\ row}$", fs=22, color=MUTED, ha="left")
    show = False if stage == 1 else ((lambda i, j: i == IT) if stage == 2 else True)
    mat(c, xM, yA, A, Sx, fA, show=show, dec=2, fs=13, Sy=Sy)
    c.text(xM + n * Sx + 150, yA + n * Sy / 2, r"$\mathbf{A}$", fs=30, color=PLUM, ha="left")
    if stage >= 2:
        box(c, xM, yS + IT * Sy, 1, n, Sx, Sy=Sy)
        box(c, xM, yA + IT * Sy, 1, n, Sx, color=PLUM, lw=4.5, Sy=Sy)
        for i in (range(n) if stage >= 3 else [IT]):
            c.text(xM + n * Sx + 14, yA + (i + .5) * Sy, r"$\Sigma = 1$", fs=18, color=PLUM, ha="left")
    if stage >= 3:
        dims(c, xM + n * Sx + 200, yS + n * Sy / 2 + 55, r"$n \times n$")
        dims(c, xM + n * Sx + 200, yA + n * Sy / 2 + 55, r"$n \times n$")
    save(c, f"d2-s6-n-smax-{stage}", W_, H_)


def blend(stage):
    """1 Z empty; 2 one cell z_it,1; 3 row 'it'; 4 every row (dims)."""
    W_, H_ = 2440, 920
    c = Canvas(W_, H_)
    net = net_at(H_, y_off=20)
    net.q_edges(c, range(n), color=PLUM, widths=aw(A[IT]))
    if stage == 1:
        net.v_edges(c, [])
    else:
        net.v_edges(c, range(n), labels=[fmt(v, 2) for v in A[IT]], color=TEAL, widths=aw(A[IT]))
    pills(c, net)
    net.query(c, values=False)
    zt = None
    if stage == 2:
        zt = "$(" + fmt(Z[IT, 0], 2)[1:-1] + r",\ \cdot,\ \cdot,\ \cdot)$"
    elif stage >= 3:
        zt = vec(Z[IT])
    net.out(c, on=stage >= 2, vals=zt)
    # A left of Z, V above Z
    Sx, Sy = 74, 38
    xA = 1250
    xZ = xA + n * Sx + 40
    yV = 60
    yZ = yV + n * Sy + 30
    U.words_left(c, xA - 14, yZ, Sy, fs=19)
    words_v(c, xA, yZ - 12, Sx, color=OCHRE, fs=18)
    mat(c, xA, yZ, A, Sx, fA, dec=2, fs=13, Sy=Sy)
    mat(c, xZ, yV, V, Sx, fV, fs=13, Sy=Sy)
    for i in range(n):
        c.text(xZ + dk * Sx + 12, yV + (i + .5) * Sy, it(SENT[i]), fs=18, color=TEAL, ha="left")
    c.text(xZ - 25, yV + 40, r"$\mathbf{V}$", fs=30, color=TEAL, ha="right")
    if stage == 1:
        show = False
    elif stage == 2:
        show = lambda i, j: i == IT and j == 0          # noqa: E731
    elif stage == 3:
        show = lambda i, j: i == IT                     # noqa: E731
    else:
        show = True
    mat(c, xZ, yZ, Z, Sx, fZ, show=show, dec=2, fs=13, Sy=Sy)
    yN = yZ + n * Sy + 42
    name(c, xA + n * Sx / 2, yN, r"$\mathbf{A}$", color=PLUM)
    name(c, xZ + dk * Sx / 2, yN, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$")
    if stage >= 2:
        box(c, xA, yZ + IT * Sy, 1, n, Sx, color=PLUM, lw=4.5, Sy=Sy)
    if stage == 2:
        box(c, xZ, yV, n, 1, Sx, color=TEAL, lw=4.5, Sy=Sy)
        box(c, xZ, yZ + IT * Sy, 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    elif stage >= 3:
        box(c, xZ, yZ + IT * Sy, 1, dk, Sx, color=INK, lw=4.5, Sy=Sy)
    if stage >= 4:
        dims(c, xZ + dk * Sx + 80, yZ + n * Sy / 2, r"$n \times d_v$")
    save(c, f"d2-s6-n-blend-{stage}", W_, H_)


# ---------------------------------------------------------------- the summary: one network, every matrix
def flow(stage):
    """1 X; 2 Q, K, V; 3 S; 4 A; 5 Z; 6 X and Z, the rows carried through."""
    W_, H_ = 2600, 1060
    c = Canvas(W_, H_)
    end = stage == 6
    # network: x_it -> q_it; pills; z_it
    step = 80
    net = Net(0, (H_ - step * (n - 1)) / 2 + 20, step=step, xq=420, xp=650, xz=1100, pw=170)
    xi, ri = 110, 36
    yi = np.linspace(net.ys[0] - 10, net.ys[-1] + 10, d)
    fade = lambda on: on and not end                    # noqa: E731
    for k in range(d):
        edge(c, (xi + ri, yi[k]), (net.xq - net.rq, net.ym), BLUE if fade(stage >= 2) else FAINT,
             0.8 + 3 * abs(WQ[k]).mean() if fade(stage >= 2) else 1.2)
    for k in range(d):
        circ(c, xi, yi[k], ri, ec=INK, fc=fX(X[IT, k]), lw=3.6 if end else 3)
        c.text(xi, yi[k], fmt(X[IT, k], 1), fs=13, z=8)
    c.text(xi, yi[0] - 70, r"$\mathbf{x}_{it}$", fs=26)
    if fade(stage >= 2):
        c.text((xi + net.xq) / 2 + 20, yi[0] - 15, r"$\mathbf{W}_Q$", fs=24, color=BLUE)
    if stage == 3:
        net.q_edges(c, range(n), labels=[fmt(v, 2) for v in S[IT]], color=DARK)
    elif stage >= 4 and not end:
        net.q_edges(c, range(n), labels=[fmt(v, 2) for v in A[IT]] if stage == 4 else None, color=PLUM,
                    widths=aw(A[IT]))
    else:
        net.q_edges(c, [])
    if stage == 5:
        net.v_edges(c, range(n), labels=[fmt(v, 2) for v in A[IT]], color=TEAL, widths=aw(A[IT]))
    else:
        net.v_edges(c, [])
    on2 = stage >= 2 and not end
    pills(c, net, kon=on2, von=on2)
    if on2:
        c.text(net.xp + net.pw / 2, net.ys[0] - 105, r"$\mathbf{k}_j = \mathbf{x}_j \mathbf{W}_K,\ "
               r"\mathbf{v}_j = \mathbf{x}_j \mathbf{W}_V$", fs=19, color=DARK)
    circ(c, net.xq, net.ym, net.rq, ec=BLUE if on2 else LIGHT, fc=mix("#ffffff", BLUE, 0.25) if on2 else "white",
         lw=4, dashed=stage < 2)
    c.text(net.xq, net.ym, r"$\mathbf{q}_{it}$", fs=24, color=INK if on2 else LIGHTTXT, z=8)
    if on2:
        c.text(net.xq - 120, net.ys[-1] + 75, r"$\mathbf{q}_{it} = $" + vec(Q[IT], 1), fs=16, color=BLUE, ha="left")
    net.out(c, on=stage >= 5, vals=vec(Z[IT]) if stage >= 5 else None)
    if end:
        circ(c, net.xz, net.ym, net.rq, ec=INK, fc="none", lw=6, z=9)
    # matrices as shapes, row 'it' outlined
    Sc = 30
    xm = 1420
    y1, y2 = 150, 620
    def m(x, y, M, f, on, nm, col, lab_below=True, w=None):
        mat(c, x, y, M, Sc, f, show=on, numbers=False, fade=end and nm not in ("X", "Z"))
        if on:
            box(c, x, y + IT * Sc, 1, M.shape[1], Sc, color=INK if col == INK else col, lw=3.4)
        c.text(x + M.shape[1] * Sc / 2, y + n * Sc + 38, w or rf"$\mathbf{{{nm}}}$", fs=26,
               color=(col if on else LIGHTTXT) if not (end and nm not in ("X", "Z")) else LIGHTTXT)
    xQ = xm + d * Sc + 150
    m(xm, y1, X, fX, True, "X", INK)
    U.words_left(c, xm - 10, y1, Sc, fs=16)
    for g, (M, f, col, nm) in enumerate(((Q, fQ, BLUE, "Q"), (K, fK, OCHRE, "K"), (V, fV, TEAL, "V"))):
        m(xQ + g * (dk * Sc + 60), y1, M, f, stage >= 2, nm, col)
    arrow(c, (xm + d * Sc + 20, y1 + n * Sc / 2), (xQ - 20, y1 + n * Sc / 2),
          color="#4a4a4a" if fade(stage >= 2) else LIGHT, lw=3)
    c.text(xm + d * Sc + 75, y1 + n * Sc / 2 - 34, r"$\mathbf{W}$", fs=22, color=DARK if fade(stage >= 2) else LIGHTTXT)
    xS = xm
    xA = xS + n * Sc + 190
    xZ = xA + n * Sc + 130
    m(xS, y2, S, fS, stage >= 3, "S", INK)
    U.words_left(c, xS - 10, y2, Sc, fs=16)
    arrow(c, (xS + n * Sc + 20, y2 + n * Sc / 2), (xA - 20, y2 + n * Sc / 2),
          color="#4a4a4a" if fade(stage >= 4) else LIGHT, lw=3)
    c.text(xS + n * Sc + 95, y2 + n * Sc / 2 - 34, r"$\mathrm{softmax}$", fs=20,
           color=RED if fade(stage >= 4) else LIGHTTXT)
    m(xA, y2, A, fA, stage >= 4, "A", PLUM)
    arrow(c, (xA + n * Sc + 20, y2 + n * Sc / 2), (xZ - 20, y2 + n * Sc / 2),
          color="#4a4a4a" if fade(stage >= 5) else LIGHT, lw=3)
    c.text(xA + n * Sc + 65, y2 + n * Sc / 2 - 34, r"$\times\mathbf{V}$", fs=20,
           color=DARK if fade(stage >= 5) else LIGHTTXT)
    m(xZ, y2, Z, fZ, stage >= 5, "Z", INK)
    if end:
        box(c, xm, y1, n, d, Sc, color=INK, lw=4)
        box(c, xZ, y2, n, dk, Sc, color=INK, lw=4)
        dims(c, xm + d * Sc + 30, y1 + n * Sc + 38, r"$n \times d$")
        c.ax.texts[-1].set_ha("left")
        dims(c, xZ + dk * Sc + 30, y2 + n * Sc + 38, r"$n \times d_v$")
        c.ax.texts[-1].set_ha("left")
    save(c, f"d2-s6-n-flow-{stage}", W_, H_)


if __name__ == "__main__":
    for s in range(1, 7):
        proj(s)
        flow(s)
    for s in (1, 2, 3, 4):
        score(s)
        blend(s)
    for s in (1, 2, 3):
        smax(s)
