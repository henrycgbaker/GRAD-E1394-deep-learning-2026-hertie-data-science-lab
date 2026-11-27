"""S6 part C, "Attention, unpacked": every figure of the part, row-wise, in Day 1 S2's matrix-multiplication look.

Henry's comments of 2026-11-23 asked for three sequences (the idea; the vectors; the algorithm score -> weights ->
blend), then every token at once built one product at a time (QK^T -> A -> AV = Z) and a full set at the end.
One running example throughout: "the court overturned the ban because it was unlawful", token vectors of d = 8
numbers, queries / keys / values of d_k = d_v = 4 (so sqrt(d_k) = 2). Tokens are rows everywhere (row convention).
Figures hold only the diagram and its labels: no titles, no step strips; the slide text says what each click does.

Look (2026-11-25, C3 rollout: c3_style.py): square cells, mid-dark inner grid, thin near-black outer frame, light
value shading. Every matrix here is data, so greyscale: X, S, products, Z on the signed scale (normalised by the
whole matrix's max |v|), the attention weights A (and alpha_it, a row of A) on the nonnegative prob scale.
Q, K, V (and their rows q_it, k_ban) get a soft glow in the colour of W_Q (blue), W_K (ochre), W_V (teal); A gets a
plum glow (it comes out of data flowing through at inference time); their names sit in the glow colour, lifted
clear of the halo. A plum row box on A marks token 'it' where the figure is about one token's weights. Numbers stay
(these figures are about the arithmetic). An empty cell is a dashed placeholder that fills in on its click; the
softmax is red (the non-linearity); a matrix carries its name above (black) and, on the last click only, its
dimensions below.

Outputs (d2-s6-c-*.png; each slide's frames share one canvas)
  idea-1..5      the sentence; 'it' picked out; 'it' sends out its query (blue arcs from 'it' to every other word;
                 Henry, 2026-11-27: "add a frame visualising this"); one weight per word (dotted lines word -> bar);
                 the blend strip
  vectors-1..5   X; + Q = X W_Q; + K; + V; row 'it' through all four (dims)
  score-1..3     q_it x K^T = s_it: empty; the 'ban' column; every key
  dot-1..6       q_it . k_ban element by element (as s1-matmul-v4-1-dot), then the sum
  weights-1..3   s_it; divided by sqrt(d_k); softmax -> alpha_it
  blend-1..3     alpha_it beside the rows of V; each row weighted; summed -> z_it
  roles-1..3     x_it . x_j (no projections); 'it' matches itself; q_it . k_j: 'ban' wins
  qk-1..3        Q x K^T = S: row 'it' (the row we computed); every row; dims
  softmax-1..3   S -> softmax row by row -> A: empty; row 'it'; every row
  heatmap        A as a heatmap (query words down, key words across)
  av-1..3        A x V = Z: empty; row 'it'; every row
  flow-1..6      the full set: X; -> Q, K, V; S; A; Z; X and Z with the rows carried through (dims, meanings)
  bank           one static vector for 'bank', two contextual ones
Run from this folder: python d2-s6-attn-unpacked.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from nn_style import Canvas, BLUE, TEAL, PLUM, OCHRE, MUTED
import c3_style
from c3_style import block, glow, shade as c3shade, GRID as C3GRID, FRAME as C3FRAME

OUT = os.path.dirname(os.path.abspath(__file__))
INK, DARK, RED = "#111111", "#555555", "#b3302f"
LIGHT, LIGHTTXT = "#d0d0d0", "#c4c4c4"

# ---------------------------------------------------------------- the running example
SENT = ["the", "court", "overturned", "the", "ban", "because", "it", "was", "unlawful"]
IT, BAN, COURT = 6, 4, 1
_r = np.random.default_rng(72725)          # seed chosen so that 'it' looks mostly at 'ban', then 'court'
X = np.round(_r.uniform(-1, 1, (9, 8)), 1)
X[3] = X[0]                                # the same word, the same vector
WQ = np.round(_r.normal(0, 0.6, (8, 4)), 1)
WK = np.round(_r.normal(0, 0.6, (8, 4)), 1)
WV = np.round(_r.normal(0, 0.6, (8, 4)), 1)
# (Henry, 2026-11-27: "here we assume positional info (we just haven't explained it yet) ... the ideal version")
# The token vectors are word vectors E plus a position vector P: X = round(E + P, 1). E is the draw above (the two
# 'the's share one word vector); P is the sinusoidal position code of S7 part E, scaled by 0.5 (P[pos, 2m] =
# 0.5 sin(pos / 10000^(2m/d)), P[pos, 2m+1] = 0.5 cos(...)). So the two 'the's now differ, and W_Q, W_K are refitted
# (d2-s6-attn-tune-qk.py: targets below, the two 'the' rows weighted 4, row it 3, ridge 0.01, best of 10 starts,
# rounded to 0.1) so that every row of A tells a sensible story: the(1) -> court, court -> overturned, overturned ->
# ban and court, the(2) -> ban, ban -> overturned, because -> overturned, it -> ban (0.52) then court (0.19),
# was -> it, unlawful -> ban and it. W_V is unchanged (the draws above are kept so it stays the same).
# D2_NOPOS=1 (environment) drops P (X = E) with the same weights: the order-blind version for part E; figures
# written in that mode get the suffix -nopos.
E = X.copy()
_pos, _m = np.arange(9)[:, None], np.arange(4)[None, :]
_ang = _pos / 10000 ** (2 * _m / 8)
P = np.zeros((9, 8))
P[:, 0::2], P[:, 1::2] = np.sin(_ang), np.cos(_ang)
P = 0.5 * P
NOPOS = os.environ.get("D2_NOPOS") == "1"
X = E.copy() if NOPOS else np.round(E + P, 1) + 0.0
WQ = np.array([[0.5, 0.8, -0.1, 1.6],
               [0.1, -0.4, 1.3, 1.1],
               [-0.4, 0.8, -0.9, 0.1],
               [-0.4, -0.4, 0.0, 1.1],
               [0.7, 1.4, -0.6, -0.2],
               [0.0, -0.4, 0.4, 1.4],
               [-1.4, -1.5, 0.0, -1.9],
               [-1.3, 1.1, -0.2, -1.2]])
WK = np.array([[1.0, -1.1, 1.2, 2.0],
               [-0.6, -0.5, 0.8, -0.6],
               [-0.2, 1.0, -0.5, -1.3],
               [-1.2, -0.5, -0.3, 0.2],
               [-0.4, -0.9, -0.2, -1.0],
               [-0.5, -1.4, 0.0, -2.2],
               [-0.7, 0.3, 0.6, -0.2],
               [1.0, 1.3, -0.5, 0.6]])
Q, K, V = (np.round(X @ M, 1) + 0.0 for M in (WQ, WK, WV))
n, d = X.shape
dk = Q.shape[1]
S = Q @ K.T
ST = S / np.sqrt(dk)


def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


A = softmax(ST)
Z = A @ V
RAW = X[IT] @ X.T
if not NOPOS:
    assert A[IT].argmax() == BAN and np.argsort(-A[IT])[1] == COURT and RAW.argmax() == IT


def fmt(v, dec):
    s = f"{v:.{dec}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return f"${s}$"


def mix(c1, c2, t):
    a = np.array([int(c1[i:i + 2], 16) for i in (1, 3, 5)])
    b = np.array([int(c2[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((a + (b - a) * min(max(t, 0), 1)).astype(int))


def shade(base, lo, hi):
    """Fill by value: light for the smallest value of the matrix, darker for the largest."""
    def f(v):
        return mix("#f7f7f7", base, 0.10 + 0.55 * (v - lo) / (hi - lo + 1e-9))
    return f


GREYC = "#8c8c8c"


def dg(M):
    """Data cells (C3): grey, signed scale normalised by the whole matrix's max |v| (c3_style.shade)."""
    return ("d", float(np.max(np.abs(M))) or 1.0)


# every data matrix (X, Q, K, V, scores, products, Z) on the signed grey scale; A on the nonnegative (prob) scale
fX, fQ, fK, fV, fS, fZ = dg(X), dg(Q), dg(K), dg(V), dg(S), dg(Z)
fA = ("p", None)


def cellfill(fill, v):
    if fill[0] == "p":
        return c3shade(float(v), prob=True)
    return c3shade(float(np.clip(v / fill[1], -1, 1)))


# ---------------------------------------------------------------- drawing helpers
def it(w):
    return rf"$\mathit{{{w}}}$"


def mat(c, x, y, M, S_, fill, show=True, dec=1, fs=17, ec=None, numbers=True, fade=False, Sy=None, glowc=None):
    """One C3 block (square cells of side S_; Sy is ignored). fill = dg(M) or fA. show: bool or f(i, j) -> bool
    (False = dashed placeholder, not computed yet). glowc: halo in a weight's colour (Q, K, V, A). fade: pale ghost."""
    M = np.atleast_2d(M)
    R, C = M.shape
    if fade:
        for i in range(R):
            for j in range(C):
                c.ax.add_patch(Rectangle((x + j * S_, y + i * S_), S_, S_, fc=mix(
                    "#%02x%02x%02x" % tuple(round(255 * t) for t in cellfill(fill, M[i, j])), "#ffffff", 0.7),
                    ec=LIGHT, lw=1.4, zorder=2))
        c.ax.add_patch(Rectangle((x, y), C * S_, R * S_, fc="none", ec=LIGHT, lw=1.9, zorder=4))
        return
    full = show is True or (callable(show) and all(show(i, j) for i in range(R) for j in range(C)))
    none = show is False or (callable(show) and not any(show(i, j) for i in range(R) for j in range(C)))
    if glowc and not none:
        glow(c, x, y, C * S_, R * S_, glowc)
    if full or none:
        prob = fill[0] == "p"
        block(c, x, y, M, S=S_, show=not none, prob=prob, scale=None if prob else fill[1])
    else:                                       # partly computed: C3 cells where shown, placeholders elsewhere
        for i in range(R):
            for j in range(C):
                if show(i, j):
                    c.ax.add_patch(Rectangle((x + j * S_, y + i * S_), S_, S_, fc=cellfill(fill, M[i, j]),
                                             ec=C3GRID, lw=1.6, zorder=2))
                else:
                    c.ax.add_patch(Rectangle((x + j * S_, y + i * S_), S_, S_, fc="white", ec="#c9c9c9", lw=1.2,
                                             ls=(0, (3, 3)), zorder=2))
        c.ax.add_patch(Rectangle((x, y), C * S_, R * S_, fc="none", ec=C3FRAME, lw=1.9, zorder=4,
                                 joinstyle="miter"))
    if numbers:
        for i in range(R):
            for j in range(C):
                if show is True or (callable(show) and show(i, j)):
                    c.text(x + (j + .5) * S_, y + (i + .5) * S_, fmt(M[i, j], dec), fs=fs, color=INK, z=5)


def box(c, x, y, rows, cols, S_, color=INK, lw=4.2, z=6, ls="-", Sy=None):
    Sy = Sy or S_
    c.ax.add_patch(Rectangle((x, y), cols * S_, rows * Sy, fc="none", ec=color, lw=lw, zorder=z, ls=ls))


def arrow(c, p, q, color="#4a4a4a", lw=3.4, head=26, rad=0.0, alpha=1.0, z=3):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, alpha=alpha,
                                   shrinkA=0, shrinkB=0, zorder=z, connectionstyle=f"arc3,rad={rad}"))


def name(c, x, y, s, color=INK, fs=30):
    c.text(x, y, s, fs=fs, color=color)


def dims(c, x, y, s, fs=24):
    c.text(x, y, s, fs=fs, color=MUTED)


def save(c, stem, W, H):
    c.ax.set_xlim(0, W)
    c.ax.set_ylim(H, 0)
    c.fig.savefig(f"{OUT}/{stem}{'-nopos' if NOPOS else ''}.png", dpi=150, facecolor="white")
    plt.close(c.fig)


def words_left(c, x, y, S_, color=INK, fs=24, rows=range(n), hl=None, fade=False):
    for i in rows:
        col = LIGHTTXT if fade else color
        c.text(x, y + (i + .5) * S_, it(SENT[i]), fs=fs, color=col, ha="right")


def words_top(c, x, y, S_, color=INK, fs=22, rot=40, fade=False):
    for j in range(n):
        c.ax.text(x + (j + .5) * S_, y, it(SENT[j]), fontsize=fs, color=LIGHTTXT if fade else color, ha="left",
                  va="bottom", rotation=rot, rotation_mode="anchor", zorder=7)


# ---------------------------------------------------------------- 1 the idea
def idea(stage):
    W_, H_ = 2000, 760
    c = Canvas(W_, H_)
    fig = c.fig
    r = fig.canvas.get_renderer()
    fs = 36
    # natural spacing: measure each word
    widths = []
    for w in SENT:
        t = c.ax.text(0, 0, it(w), fontsize=fs)
        bb = t.get_window_extent(r)
        widths.append(bb.width * (W_ / (fig.get_size_inches()[0] * fig.dpi)))
        t.remove()
    gap = 34
    total = sum(widths) + gap * (n - 1)
    x = (W_ - total) / 2
    xs = []
    for wd in widths:
        xs.append(x + wd / 2)
        x += wd + gap
    yw = 90
    for k, w in enumerate(SENT):
        if stage >= 2 and k == IT:
            c.ax.add_patch(FancyBboxPatch((xs[k] - widths[k] / 2 - 12, yw - 32), widths[k] + 24, 64,
                                          boxstyle="round,pad=0,rounding_size=10", fc=mix("#ffffff", BLUE, 0.22),
                                          ec="none", zorder=1))
        c.text(xs[k], yw, it(w), fs=fs, color=BLUE if (stage >= 2 and k == IT) else INK)
    if stage == 3:                                       # 'it' sends out its query to the other words
        from matplotlib.patches import FancyArrowPatch
        for k in range(n):
            if k == IT:
                continue
            d = abs(k - IT)
            c.ax.add_patch(FancyArrowPatch((xs[IT], yw + 36), (xs[k], yw + 36), arrowstyle="-|>", mutation_scale=26,
                                           lw=3.2, color=BLUE, zorder=2, shrinkA=4, shrinkB=6,
                                           connectionstyle=f"arc3,rad={0.3 if k > IT else -0.3}"))
    if stage >= 4:
        bw, step = 110, 190
        x0 = (W_ - step * (n - 1)) / 2
        base, Hb = 560, 380
        amax = A[IT].max()
        for k in range(n):
            bx = x0 + step * k
            h = Hb * A[IT, k] / amax
            c.ax.plot([xs[k], bx], [yw + 30, base - h - 10], color="#b8b8b8", lw=1.8, ls=(0, (2, 3)), zorder=1)
            c.ax.add_patch(Rectangle((bx - bw / 2, base - h), bw, h, fc=mix("#ffffff", PLUM, 0.25 + 0.65 * A[IT, k] / amax),
                                     ec="none", zorder=3))
        c.ax.plot([x0 - bw, x0 + step * (n - 1) + bw], [base, base], color="#9a9a9a", lw=2, zorder=4)
        if stage >= 5:
            ys, hs = 640, 70
            L = step * (n - 1) + bw
            xx = x0 - bw / 2
            for k in np.argsort(-A[IT]):
                pass
            for k in range(n):
                wk = L * A[IT, k]
                c.ax.add_patch(Rectangle((xx, ys), wk, hs, fc=mix("#ffffff", PLUM, 0.25 + 0.65 * A[IT, k] / amax),
                                         ec="white", lw=2, zorder=3))
                if wk > 150:
                    c.text(xx + wk / 2, ys + hs / 2, it(SENT[k]), fs=26, color=INK if A[IT, k] < 0.4 else "white")
                xx += wk
            c.text(x0 - bw / 2 - 20, ys + hs / 2, r"$\mathrm{new}\ \mathit{it}$", fs=28, color=BLUE, ha="right")
    save(c, f"d2-s6-c-idea-{stage}", W_, H_)


# ---------------------------------------------------------------- 2 the vectors
def vectors(stage):
    Sx = Sy = 68                                         # C3: square cells
    W_, H_ = 2150, 1000
    c = Canvas(W_, H_)
    y0 = 300
    xX = 250
    xQ = xX + d * Sx + 190
    xK = xQ + dk * Sx + 150
    xV = xK + dk * Sx + 150
    words_left(c, xX - 18, y0, Sy)
    mat(c, xX, y0, X, Sx, fX, fs=13, Sy=Sy)
    name(c, xX + d * Sx / 2, y0 - 45, r"$\mathbf{X}$")
    for k, (xm, M, f, col, nm, Wn) in enumerate(((xQ, Q, fQ, BLUE, r"$\mathbf{Q}$", r"$\mathbf{W}_Q$"),
                                                (xK, K, fK, OCHRE, r"$\mathbf{K}$", r"$\mathbf{W}_K$"),
                                                (xV, V, fV, TEAL, r"$\mathbf{V}$", r"$\mathbf{W}_V$"))):
        on = stage >= k + 2
        mat(c, xm, y0, M, Sx, f, show=on, fs=13, Sy=Sy, glowc=col)
        name(c, xm + dk * Sx / 2, y0 - 63, nm, color=col if on else LIGHTTXT)
        if on and stage < 5:                                   # X -> this matrix, through its learned W
            p, q = (xX + d * Sx / 2 + 40 * k, y0 - 105), (xm + dk * Sx / 2, y0 - 105)
            rad = -2 * (70 + 35 * k) / (q[0] - p[0])         # every arc rises 70-140 px, whatever its length
            arrow(c, p, q, color=col, lw=5, head=30, rad=rad, alpha=0.45)
            mx = (p[0] + q[0]) / 2
            my = y0 - 105 + rad * (q[0] - p[0]) / 2
            g = 9
            gx, gy = mx - 2 * g - 30, my - 4 * g
            c.ax.add_patch(Rectangle((gx - 4, gy - 4), 4 * g + 8, 8 * g + 8, fc="white", ec="none", zorder=7))
            block(c, gx, gy, (WQ, WK, WV)[k], weight=col, S=g, grid_lw=0.6, frame_lw=1.1, z=8)   # learned W (C3)
            c.text(gx + 4 * g + 10, my, Wn, fs=24, color=col, ha="left", z=9)
    if stage >= 5:
        for xm, w, col in ((xX, d, DARK), (xQ, dk, BLUE), (xK, dk, OCHRE), (xV, dk, TEAL)):
            box(c, xm, y0 + IT * Sy, 1, w, Sx, color=col, Sy=Sy)
        yd = y0 + n * Sy + 40
        dims(c, xX + d * Sx / 2, yd, r"$n \times d$")
        for xm in (xQ, xK, xV):
            dims(c, xm + dk * Sx / 2, yd, r"$n \times d_k$" if xm != xV else r"$n \times d_v$")
    save(c, f"d2-s6-c-vectors-{stage}", W_, H_)


# ---------------------------------------------------------------- 3 score: q_it K^T = s_it
def score(stage):
    Sx = Sy = 92                                         # C3: square cells
    W_, H_ = 2560, 800
    c = Canvas(W_, H_)
    yK = 300
    yc = yK + dk * Sy / 2
    xq = 120
    xK = xq + dk * Sx + 130
    xs = xK + n * Sx + 130
    yN = 70
    mat(c, xq, yc - Sy / 2, Q[IT:IT + 1], Sx, fQ, fs=18, Sy=Sy, glowc=BLUE)      # a row of Q: blue glow
    name(c, xq + dk * Sx / 2, yN, r"$\mathbf{q}_{it}$", color=BLUE)
    c.text(xq + dk * Sx + 65, yc, r"$\times$", fs=34, color=DARK)
    mat(c, xK, yK, K.T, Sx, fK, fs=18, Sy=Sy, glowc=OCHRE)
    words_top(c, xK, yK - 22, Sx, color=OCHRE)
    name(c, xK + n * Sx / 2, yN, r"$\mathbf{K}^{\top}$", color=OCHRE)
    c.text(xK + n * Sx + 65, yc, r"$=$", fs=34, color=DARK)
    show = (lambda i, j: False) if stage == 1 else ((lambda i, j: j == BAN) if stage == 2 else True)
    mat(c, xs, yc - Sy / 2, S[IT:IT + 1], Sx, fS, show=show, dec=2, fs=15, Sy=Sy)
    words_top(c, xs, yc - Sy / 2 - 10, Sx, color=OCHRE)
    name(c, xs + n * Sx / 2, yN, r"$\mathbf{s}_{it}$")
    if stage >= 2:
        box(c, xK + BAN * Sx, yK, dk, 1, Sx, color=OCHRE, lw=5, Sy=Sy)
        box(c, xs + BAN * Sx, yc - Sy / 2, 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    if stage == 3:
        yd = yK + dk * Sy + 55
        dims(c, xq + dk * Sx / 2, yd, r"$1 \times d_k$")
        dims(c, xK + n * Sx / 2, yd, r"$d_k \times n$")
        dims(c, xs + n * Sx / 2, yd, r"$1 \times n$")
    save(c, f"d2-s6-c-score-{stage}", W_, H_)


# ---------------------------------------------------------------- 4 one dot product, element by element
def dot(stage):
    """stage 0: q_it and k_ban; 1..4: product l; 5: the sum."""
    Sx = Sy = 96                                         # C3: square cells
    W_, H_ = 1750, 940
    c = Canvas(W_, H_)
    yk = 140
    yc = yk + dk * Sy / 2
    xq = 260
    xk = xq + dk * Sx + 140
    xs = xk + Sx + 140
    q, k = Q[IT], K[BAN]
    mat(c, xq, yc - Sy / 2, q[None], Sx, fQ, fs=21, Sy=Sy, glowc=BLUE)
    c.text(xq - 36, yc, r"$\mathbf{q}_{it}$", fs=32, color=BLUE, ha="right")
    c.text(xq + dk * Sx + 70, yc, r"$\times$", fs=36, color=DARK)
    mat(c, xk, yk, k[:, None], Sx, fK, fs=21, Sy=Sy, glowc=OCHRE)
    c.text(xk + Sx + 36, yk + Sy * 0.5, r"$\mathbf{k}_{ban}^{\top}$", fs=32, color=OCHRE, ha="left")
    c.text(xk + Sx + 90, yc, r"$=$", fs=36, color=DARK)
    xs = xk + Sx + 160
    done = stage >= 5
    mat(c, xs, yc - Sy / 2, np.array([[q @ k]]), Sx, fS, show=done, dec=2, fs=20, Sy=Sy)
    c.text(xs + Sx + 22, yc, r"$s_{it,\,ban}$", fs=30, color=INK, ha="left")
    if 1 <= stage <= 4:
        j = stage - 1
        box(c, xq + j * Sx, yc - Sy / 2, 1, 1, Sx, color=INK, lw=5, z=7, Sy=Sy)
        box(c, xk, yk + j * Sy, 1, 1, Sx, color=INK, lw=5, z=7, Sy=Sy)
    ys, P, G = yk + dk * Sy + 140, 200, 46
    xs0 = xq - 40
    c.text(xs0 - 22, ys + 40, r"$q_{l}\,k_{l}$", fs=28, color=DARK, ha="right")
    for j in range(dk):
        on = j < stage
        x = xs0 + j * (P + G)
        cur = j == stage - 1 and stage <= 4
        c.ax.add_patch(Rectangle((x, ys), P, 80, fc=cellfill(dg(q * k), q[j] * k[j]) if on else "white",
                                 ec=INK if cur else (C3FRAME if on else "#cfcfcf"), lw=4 if cur else 1.9,
                                 ls="-" if on else (0, (3, 3)), zorder=3))
        if on:
            c.text(x + P / 2, ys + 40, fmt(q[j] * k[j], 2), fs=26)
            c.text(x + P / 2, ys + 115, rf"$({fmt(q[j], 1)[1:-1]})({fmt(k[j], 1)[1:-1]})$", fs=21, color=MUTED)
        if j < dk - 1:
            c.text(x + P + G / 2, ys + 40, r"$+$", fs=28, color=DARK if on else LIGHTTXT)
    if done:
        xe = xs0 + dk * (P + G) - G + 20
        c.text(xe, ys + 40, rf"$=\ {fmt(q @ k, 2)[1:-1]}$", fs=32, ha="left")
    save(c, f"d2-s6-c-dot-{stage + 1}", W_, H_)


# ---------------------------------------------------------------- 5 weights: scale, softmax
def weights(stage):
    Sx = Sy = 126                                        # C3: square cells
    W_, H_ = 1700, 1000
    c = Canvas(W_, H_)
    x0 = 330
    ys = [200, 200 + Sy + 150, 200 + 2 * (Sy + 150)]
    words_top(c, x0, ys[0] - 12, Sx, color=OCHRE, fs=24)
    rows = [(S[IT], fS, r"$\mathbf{s}_{it}$"), (ST[IT], dg(ST),
                                                r"$\mathbf{s}_{it} / \sqrt{d_k}$"), (A[IT], fA, r"$\boldsymbol{\alpha}_{it}$")]
    for k, (row, f, lab) in enumerate(rows):
        on = stage >= k + 1
        mat(c, x0, ys[k], row[None], Sx, f, show=on, dec=2, fs=20, Sy=Sy, glowc=PLUM if k == 2 else None)
        c.text(x0 - 38, ys[k] + Sy / 2, lab, fs=30, color=(PLUM if k == 2 else INK) if on else LIGHTTXT, ha="right")
    for k, (lab, col) in enumerate(((r"$\div \sqrt{d_k} = \div 2$", DARK), (r"$\mathrm{softmax}$", RED))):
        on = stage >= k + 2
        xa = x0 + n * Sx / 2
        arrow(c, (xa, ys[k] + Sy + 12), (xa, ys[k + 1] - 12), color="#4a4a4a" if on else LIGHT, lw=3.4)
        c.text(xa + 25, (ys[k] + Sy + ys[k + 1]) / 2, lab, fs=28, color=col if on else LIGHTTXT, ha="left")
    if stage >= 3:
        c.text(x0 + n * Sx + 38, ys[2] + Sy / 2, r"$\Sigma = 1$", fs=28, color=PLUM, ha="left")
        box(c, x0 + BAN * Sx, ys[2], 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    save(c, f"d2-s6-c-weights-{stage}", W_, H_)


# ---------------------------------------------------------------- 6 blend: alpha_j v_j, summed
def blend(stage):
    Sx = Sy = 80                                         # C3: square cells
    W_, H_ = 1900, 1180
    c = Canvas(W_, H_)
    y0 = 130
    xa = 270
    xv = xa + Sx + 120
    xw = xv + dk * Sx + 170
    words_left(c, xa - 32, y0, Sy, color=TEAL)
    mat(c, xa, y0, A[IT][:, None], Sx, fA, dec=2, fs=15, Sy=Sy, glowc=PLUM)     # a row of A: plum glow
    name(c, xa + Sx / 2, y0 - 63, r"$\boldsymbol{\alpha}_{it}$", color=PLUM)
    c.text(xa + Sx + 60, y0 + n * Sy / 2, r"$\times$", fs=32, color=DARK)
    mat(c, xv, y0, V, Sx, fV, fs=15, Sy=Sy, glowc=TEAL)
    name(c, xv + dk * Sx / 2, y0 - 63, r"$\mathbf{V}$", color=TEAL)
    c.text(xv + dk * Sx + 85, y0 + n * Sy / 2, r"$\longrightarrow$", fs=32, color=DARK)
    WV_ = A[IT][:, None] * V
    fW = dg(WV_)
    mat(c, xw, y0, WV_, Sx, fW, show=stage >= 2, dec=2, fs=14, Sy=Sy)
    name(c, xw + dk * Sx / 2, y0 - 45, r"$\alpha_{j}\,\mathbf{v}_{j}$", color=TEAL if stage >= 2 else LIGHTTXT)
    box(c, xa, y0 + BAN * Sy, 1, 1, Sx, color=INK, lw=4, Sy=Sy)
    box(c, xv, y0 + BAN * Sy, 1, dk, Sx, color=TEAL, lw=4, Sy=Sy)
    if stage >= 2:
        box(c, xw, y0 + BAN * Sy, 1, dk, Sx, color=TEAL, lw=4, Sy=Sy)
    yz = y0 + n * Sy + 120
    arrow(c, (xw + dk * Sx / 2, y0 + n * Sy + 12), (xw + dk * Sx / 2, yz - 12),
          color="#4a4a4a" if stage >= 3 else LIGHT, lw=3.4)
    c.text(xw + dk * Sx / 2 + 25, y0 + n * Sy + 62, r"$\Sigma_j$", fs=28, color=DARK if stage >= 3 else LIGHTTXT,
           ha="left")
    mat(c, xw, yz, Z[IT][None], Sx, fZ, show=stage >= 3, dec=2, fs=14, Sy=Sy)
    c.text(xw - 22, yz + Sy / 2, r"$\mathbf{z}_{it}$", fs=30, color=INK if stage >= 3 else LIGHTTXT, ha="right")
    if stage >= 3:
        box(c, xw, yz, 1, dk, Sx, color=INK, lw=4.5, Sy=Sy)
        yd = y0 + n * Sy + 40
        dims(c, xa + Sx / 2, yd, r"$n \times 1$")
        dims(c, xv + dk * Sx / 2, yd, r"$n \times d_v$")
        dims(c, xw + dk * Sx + 90, yz + Sy / 2, r"$1 \times d_v$")
    save(c, f"d2-s6-c-blend-{stage}", W_, H_)


# ---------------------------------------------------------------- 7 why three roles: raw vs projected scores
def roles(stage):
    Sx = Sy = 126                                        # C3: square cells
    W_, H_ = 1800, 680
    c = Canvas(W_, H_)
    x0 = 330
    ys = [220, 220 + Sy + 140]
    words_top(c, x0, ys[0] - 12, Sx, fs=24)
    fr = dg(RAW)
    mat(c, x0, ys[0], RAW[None], Sx, fr, dec=2, fs=20, Sy=Sy)
    c.text(x0 - 25, ys[0] + Sy / 2, r"$\mathbf{x}_{it}\,\mathbf{X}^{\top}$", fs=30, ha="right")
    if stage >= 2:
        box(c, x0 + IT * Sx, ys[0], 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    on = stage >= 3
    mat(c, x0, ys[1], S[IT][None], Sx, fS, show=on, dec=2, fs=20, Sy=Sy)
    c.text(x0 - 25, ys[1] + Sy / 2, r"$\mathbf{q}_{it}\,\mathbf{K}^{\top}$", fs=30, color=INK if on else LIGHTTXT,
           ha="right")
    if on:
        box(c, x0 + BAN * Sx, ys[1], 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    save(c, f"d2-s6-c-roles-{stage}", W_, H_)


# ---------------------------------------------------------------- 8 every token at once (one product per slide)
SX8, SY8, Y8, YN8 = 74, 74, 300, 60                 # C3: square cells


def qk(stage):
    Sx, Sy, y0 = SX8, SY8, Y8
    W_, H_ = 2240, 1060
    c = Canvas(W_, H_)
    xq = 250
    xk = xq + dk * Sx + 110
    xs = xk + n * Sx + 110
    yk = y0 + (n - dk) * Sy / 2
    words_left(c, xq - 30, y0, Sy, color=BLUE, fs=22)
    mat(c, xq, y0, Q, Sx, fQ, fs=15, Sy=Sy, glowc=BLUE)
    name(c, xq + dk * Sx / 2, YN8, r"$\mathbf{Q}$", color=BLUE)
    c.text(xq + dk * Sx + 55, y0 + n * Sy / 2, r"$\times$", fs=32, color=DARK)
    mat(c, xk, yk, K.T, Sx, fK, fs=15, Sy=Sy, glowc=OCHRE)
    words_top(c, xk, yk - 22, Sx, color=OCHRE, fs=20)
    name(c, xk + n * Sx / 2, YN8, r"$\mathbf{K}^{\top}$", color=OCHRE)
    c.text(xk + n * Sx + 55, y0 + n * Sy / 2, r"$=$", fs=32, color=DARK)
    mat(c, xs, y0, S, Sx, fS, show=(lambda i, j: i == IT) if stage == 1 else True, dec=2, fs=13, Sy=Sy)
    words_top(c, xs, y0 - 8, Sx, color=OCHRE, fs=20)
    name(c, xs + n * Sx / 2, YN8, r"$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top}$")
    box(c, xq, y0 + IT * Sy, 1, dk, Sx, color=BLUE, Sy=Sy)
    box(c, xs, y0 + IT * Sy, 1, n, Sx, color=INK, Sy=Sy)
    if stage >= 3:
        yd = y0 + n * Sy + 45
        dims(c, xq + dk * Sx / 2, yd, r"$n \times d_k$")
        dims(c, xk + n * Sx / 2, yd, r"$d_k \times n$")
        dims(c, xs + n * Sx / 2, yd, r"$n \times n$")
    save(c, f"d2-s6-c-qk-{stage}", W_, H_)


def smax(stage):
    Sx, Sy, y0 = SX8, SY8, Y8
    W_, H_ = 2200, 1060
    c = Canvas(W_, H_)
    xs = 230
    xa = xs + n * Sx + 360
    words_left(c, xs - 16, y0, Sy, fs=22)
    mat(c, xs, y0, S, Sx, fS, dec=2, fs=13, Sy=Sy)
    words_top(c, xs, y0 - 8, Sx, color=OCHRE, fs=20)
    name(c, xs + n * Sx / 2, YN8, r"$\mathbf{S}$")
    xm = xs + n * Sx + 180
    yc = y0 + n * Sy / 2
    arrow(c, (xs + n * Sx + 35, yc), (xa - 35, yc), lw=3.6)
    c.text(xm, yc - 110, r"$\div \sqrt{d_k}$", fs=28, color=DARK)
    c.text(xm, yc - 40, r"$\mathrm{softmax}$", fs=28, color=RED)
    c.text(xm, yc + 40, r"$\mathrm{row\ by\ row}$", fs=22, color=MUTED)
    show = (lambda i, j: False) if stage == 1 else ((lambda i, j: i == IT) if stage == 2 else True)
    mat(c, xa, y0, A, Sx, fA, show=show, dec=2, fs=13, Sy=Sy, glowc=PLUM)       # A: prob grey, plum glow (1b)
    words_top(c, xa, y0 - 22, Sx, color=OCHRE, fs=20)
    name(c, xa + n * Sx / 2, YN8, r"$\mathbf{A}$", color=PLUM)
    if stage == 2:                                # one token's weights: row 'it' (plum box on A)
        box(c, xs, y0 + IT * Sy, 1, n, Sx, Sy=Sy)
        box(c, xa, y0 + IT * Sy, 1, n, Sx, color=PLUM, Sy=Sy)
    if stage >= 2:
        for i in (range(n) if stage >= 3 else [IT]):
            c.text(xa + n * Sx + 28, y0 + (i + .5) * Sy, r"$\Sigma = 1$", fs=19, color=PLUM, ha="left")
    if stage >= 3:
        yd = y0 + n * Sy + 45
        dims(c, xs + n * Sx / 2, yd, r"$n \times n$")
        dims(c, xa + n * Sx / 2, yd, r"$n \times n$")
    save(c, f"d2-s6-c-softmax-{stage}", W_, H_)


def heatmap():
    Sc = 78
    W_, H_ = 1260, 1060
    c = Canvas(W_, H_)
    x0, y0 = 390, 230
    words_left(c, x0 - 30, y0, Sc, fs=26)
    words_top(c, x0, y0 - 24, Sc, fs=26, color=OCHRE)
    mat(c, x0, y0, A, Sc, fA, dec=2, fs=16, glowc=PLUM)                           # A: prob grey, plum glow (1b)
    box(c, x0, y0 + IT * Sc, 1, n, Sc, color=PLUM, lw=4.5)                          # one token's weights: 'it'
    c.text(x0 + n * Sc / 2, y0 + n * Sc + 50, r"$\mathrm{keys:\ who\ is\ looked\ at}$", fs=26, color=MUTED)
    c.ax.text(45, y0 + n * Sc / 2, r"$\mathrm{queries:\ who\ asks}$", fontsize=26, color=MUTED, rotation=90,
              ha="center", va="center")
    save(c, "d2-s6-c-heatmap", W_, H_)


def av(stage):
    Sx, Sy, y0 = SX8, SY8, Y8
    W_, H_ = 2200, 1060
    c = Canvas(W_, H_)
    xa = 230
    xv = xa + n * Sx + 110
    xz = xv + dk * Sx + 130
    words_left(c, xa - 16, y0, Sy, fs=22)
    mat(c, xa, y0, A, Sx, fA, dec=2, fs=13, Sy=Sy, glowc=PLUM)                  # A: prob grey, plum glow (1b)
    words_top(c, xa, y0 - 22, Sx, color=OCHRE, fs=20)
    name(c, xa + n * Sx / 2, YN8, r"$\mathbf{A}$", color=PLUM)
    c.text(xa + n * Sx + 55, y0 + n * Sy / 2, r"$\times$", fs=32, color=DARK)
    mat(c, xv, y0, V, Sx, fV, fs=15, Sy=Sy, glowc=TEAL)
    words_left(c, xv - 10, y0, Sy, color=TEAL, fs=17, rows=[])
    name(c, xv + dk * Sx / 2, YN8, r"$\mathbf{V}$", color=TEAL)
    c.text(xv + dk * Sx + 65, y0 + n * Sy / 2, r"$=$", fs=32, color=DARK)
    show = (lambda i, j: False) if stage == 1 else ((lambda i, j: i == IT) if stage == 2 else True)
    mat(c, xz, y0, Z, Sx, fZ, show=show, dec=2, fs=13, Sy=Sy)
    name(c, xz + dk * Sx / 2, YN8, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$")
    for i in range(n):
        if stage >= 3 or (stage == 2 and i == IT):
            c.text(xz + dk * Sx + 14, y0 + (i + .5) * Sy, rf"$\mathbf{{z}}_{{\mathit{{{SENT[i]}}}}}$", fs=20,
                   ha="left")
    if stage == 2:                                # one token's weights: row 'it' (plum box on A)
        box(c, xa, y0 + IT * Sy, 1, n, Sx, color=PLUM, Sy=Sy)
        box(c, xz, y0 + IT * Sy, 1, dk, Sx, Sy=Sy)
    if stage >= 3:
        yd = y0 + n * Sy + 45
        dims(c, xa + n * Sx / 2, yd, r"$n \times n$")
        dims(c, xv + dk * Sx / 2, yd, r"$n \times d_v$")
        dims(c, xz + dk * Sx / 2, yd, r"$n \times d_v$")
    save(c, f"d2-s6-c-av-{stage}", W_, H_)


# ---------------------------------------------------------------- 9 the full set, built one product at a time
def flow(stage):
    """1 X; 2 Q, K, V (arrows through W); 3 S; 4 A; 5 Z; 6 X and Z, rows carried through, dims and meanings."""
    Sc = 40
    W_, H_ = 2620, 1180
    c = Canvas(W_, H_)
    yb = 640                                      # top of the row band
    xX = 230
    xQ = xX + d * Sc + 200
    xS = xQ + dk * Sc + 190
    xA = xS + n * Sc + 240
    xZ = xA + n * Sc + 190
    yK = yb - 50 - dk * Sc
    yV = yb - 50 - n * Sc
    end = stage == 6
    fade_rest = end
    words_left(c, xX - 14, yb, Sc, fs=22)
    mat(c, xX, yb, X, Sc, fX, numbers=False)
    name(c, xX + d * Sc / 2, yb + n * Sc + 45, r"$\mathbf{X}$")
    c.ax.plot([xX + d * Sc + 100] * 2, [yV - 40, yb + n * Sc + 140], color="#bbbbbb", lw=2, ls=(0, (4, 4)),
              zorder=1)
    qkv = stage >= 2
    mat(c, xQ, yb, Q, Sc, fQ, show=qkv, numbers=False, fade=fade_rest, glowc=BLUE)
    mat(c, xS, yK, K.T, Sc, fK, show=qkv, numbers=False, fade=fade_rest, glowc=OCHRE)
    mat(c, xZ, yV, V, Sc, fV, show=qkv, numbers=False, fade=fade_rest, glowc=TEAL)
    nc = lambda col: (LIGHTTXT if (not qkv or fade_rest) else col)          # noqa: E731
    name(c, xQ + dk * Sc / 2, yb + n * Sc + 45, r"$\mathbf{Q}$", color=nc(BLUE))
    name(c, xS - 55, yK + dk * Sc / 2, r"$\mathbf{K}^{\top}$", color=nc(OCHRE))
    name(c, xZ + dk * Sc / 2, yV - 53, r"$\mathbf{V}$", color=nc(TEAL))
    if qkv:
        for i in range(n):
            c.text(xQ + dk * Sc + 24, yb + (i + .5) * Sc, it(SENT[i]), fs=19, color=nc(BLUE), ha="left")
            c.text(xZ + dk * Sc + 24, yV + (i + .5) * Sc, it(SENT[i]), fs=19, color=nc(TEAL), ha="left")
        words_top(c, xS, yK - 20, Sc, color=nc(OCHRE), fs=19)
    if stage == 2:                                # X -> Q, K, V through the learned W's (translucent)
        src = (xX + d * Sc + 4, yb + n * Sc / 2)
        arrow(c, src, (xQ - 8, yb + n * Sc / 2), color=BLUE, lw=7, head=36, alpha=0.4, z=9)
        arrow(c, (xX + d * Sc / 2, yb - 10), (xS - 110, yK + dk * Sc / 2), color=OCHRE, lw=7, head=36,
              rad=-0.2, alpha=0.4, z=9)
        arrow(c, (xX + d * Sc / 2 - 60, yb - 10), (xZ - 20, yV + n * Sc / 2), color=TEAL, lw=7, head=36,
              rad=-0.25, alpha=0.4, z=9)
        c.text(xX + d * Sc + 75, yb + n * Sc / 2 - 34, r"$\mathbf{W}_Q$", fs=26, color=BLUE, z=10)
        c.text(xS - 260, yK - 40, r"$\mathbf{W}_K$", fs=26, color=OCHRE, z=10)
        c.text(xS + 80, yV - 10, r"$\mathbf{W}_V$", fs=26, color=TEAL, z=10)
    sOn = stage >= 3
    mat(c, xS, yb, S, Sc, fS, show=sOn, numbers=False, fade=fade_rest)
    name(c, xS + n * Sc / 2, yb + n * Sc + 45, r"$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top}$",
         color=INK if (sOn and not fade_rest) else LIGHTTXT)
    aOn = stage >= 4
    on_ = aOn and not end
    xm = xS + n * Sc + 120
    arrow(c, (xS + n * Sc + 25, yb + n * Sc / 2), (xA - 25, yb + n * Sc / 2), color="#4a4a4a" if on_ else LIGHT,
          lw=3.4)
    c.text(xm, yb + n * Sc / 2 - 85, r"$\div \sqrt{d_k}$", fs=24, color=DARK if on_ else LIGHTTXT)
    c.text(xm, yb + n * Sc / 2 - 38, r"$\mathrm{softmax}$", fs=24, color=RED if on_ else LIGHTTXT)
    mat(c, xA, yb, A, Sc, fA, show=aOn, numbers=False, fade=fade_rest, glowc=PLUM)
    name(c, xA + n * Sc / 2, yb + n * Sc + 45, r"$\mathbf{A}$", color=PLUM if (aOn and not fade_rest) else LIGHTTXT)
    zOn = stage >= 5
    mat(c, xZ, yb, Z, Sc, fZ, show=zOn, numbers=False)
    name(c, xZ + dk * Sc / 2, yb + n * Sc + 45, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$",
         color=INK if zOn else LIGHTTXT)
    if zOn:
        for i in range(n):
            c.text(xZ + dk * Sc + 12, yb + (i + .5) * Sc, it(SENT[i]), fs=19, color=INK, ha="left")
    if end:                                       # the rows carried through, X to Z
        c.ax.add_patch(FancyBboxPatch((xX - 10, yb - 10), xZ + dk * Sc + 20 - xX, n * Sc + 20,
                                      boxstyle="round,pad=0,rounding_size=14", fc="none", ec="#9a9a9a", lw=2.4,
                                      ls=(0, (4, 4)), zorder=8))
        box(c, xX, yb, n, d, Sc, color=INK, lw=4)
        box(c, xZ, yb, n, dk, Sc, color=INK, lw=4)
        yd = yb + n * Sc + 100
        c.text(xX + d * Sc / 2, yd, r"$n \times \mathbf{d}$", fs=30)
        c.text(xX + d * Sc / 2, yd + 48, r"$\mathrm{one\ row\ vector\ per\ token}$", fs=23, color=DARK)
        c.text(xZ + dk * Sc / 2, yd, r"$n \times \mathbf{d_v}$", fs=30)
        c.text(xZ + dk * Sc / 2, yd + 48, r"$\mathrm{a\ new\ row\ vector\ per\ token}$", fs=23, color=DARK)
        for x, w, s, m in ((xQ, dk, r"$n \times d_k$", r"$\mathrm{queries}$"),
                           (xS, n, r"$n \times n$", r"$\mathrm{scores}$"),
                           (xA, n, r"$n \times n$", r"$\mathrm{weights}$")):
            c.text(x + w * Sc / 2, yd, s, fs=24, color=LIGHTTXT)
            c.text(x + w * Sc / 2, yd + 48, m, fs=22, color=LIGHTTXT)
    save(c, f"d2-s6-c-flow-{stage}", W_, H_)


# ---------------------------------------------------------------- 10 one static vector, two contextual ones
def bank():
    Sc = 52
    W_, H_ = 1650, 520
    c = Canvas(W_, H_)
    rb = np.random.default_rng(3)
    xb = np.round(rb.uniform(-1, 1, 8), 1)
    z1, z2 = np.round(rb.uniform(-1, 1, 4), 2), np.round(rb.uniform(-1, 1, 4), 2)
    f8 = dg(np.concatenate([xb, z1, z2]))
    for k, (sent, z) in enumerate(((r"$\mathit{the\ river}\ \mathbf{bank}$", z1),
                                   (r"$\mathit{the}\ \mathbf{bank}\ \mathit{loan}$", z2))):
        y = 150 + 200 * k
        c.text(400, y + Sc / 2, sent, fs=30, ha="right")
        mat(c, 450, y, xb[None], Sc, f8, numbers=False)
        arrow(c, (450 + 8 * Sc + 30, y + Sc / 2), (450 + 8 * Sc + 250, y + Sc / 2), lw=3.6)
        c.text(450 + 8 * Sc + 140, y + Sc / 2 - 34, r"$\mathrm{attention}$", fs=22, color=PLUM)
        mat(c, 450 + 8 * Sc + 280, y, z[None], Sc, f8, numbers=False)
    c.text(450 + 4 * Sc, 70, r"$\mathbf{x}_{bank}\ \mathrm{(static)}$", fs=26, color=MUTED)
    c.text(450 + 8 * Sc + 280 + 2 * Sc, 70, r"$\mathbf{z}_{bank}\ \mathrm{(contextual)}$", fs=26, color=MUTED)
    save(c, "d2-s6-c-bank", W_, H_)


if __name__ == "__main__":
    for s in (1, 2, 3, 4, 5):
        idea(s)
    for s in range(1, 6):
        vectors(s)
    for s in (1, 2, 3):
        score(s)
        weights(s)
        blend(s)
        roles(s)
        qk(s)
        smax(s)
        av(s)
    for s in range(6):
        dot(s)
    heatmap()
    for s in range(1, 7):
        flow(s)
    bank()
    print("part C figures written; weights of 'it':", dict(zip(SENT, A[IT].round(2))), "z_it", Z[IT].round(2))
