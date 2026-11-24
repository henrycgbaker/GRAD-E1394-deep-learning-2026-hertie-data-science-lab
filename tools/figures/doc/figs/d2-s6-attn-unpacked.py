"""S6 part C, "Attention, unpacked": every figure of the part, row-wise, in Day 1 S2's matrix-multiplication look.

Henry's comments of 2026-11-23 asked for three sequences (the idea; the vectors; the algorithm score -> weights ->
blend), then every token at once built one product at a time (QK^T -> A -> AV = Z) and a full set at the end.
One running example throughout: "the court overturned the ban because it was unlawful", token vectors of d = 8
numbers, queries / keys / values of d_k = d_v = 4 (so sqrt(d_k) = 2). Tokens are rows everywhere (row convention).
Figures hold only the diagram and its labels: no titles, no step strips; the slide text says what each click does.

Look (as s1-matmul-v4): data (X, scores S, outputs Z) grey by value; Q blue, K ochre, V teal, weights A plum, each
tinted by value; an empty cell is white with a dashed outline and fills in on its click; the softmax is red (the
non-linearity); a matrix carries its name above (black) and, on the last click only, its dimensions below.

Outputs (d2-s6-c-*.png; each slide's frames share one canvas)
  idea-1..4      the sentence; 'it' picked out; one weight per word (dotted lines word -> bar); the blend strip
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
fX = shade(GREYC, X.min(), X.max())
fQ = shade(BLUE, Q.min(), Q.max())
fK = shade(OCHRE, K.min(), K.max())
fV = shade(TEAL, V.min(), V.max())
fS = shade(GREYC, S.min(), S.max())
fZ = shade(GREYC, Z.min(), Z.max())


def fA(v):
    return mix("#f7f7f7", PLUM, 0.06 + 0.85 * v / A.max())


# ---------------------------------------------------------------- drawing helpers
def it(w):
    return rf"$\mathit{{{w}}}$"


def mat(c, x, y, M, S_, fill, show=True, dec=1, fs=17, ec="#8a8a8a", numbers=True, fade=False, Sy=None):
    """M: array; fill(v) -> colour; show: bool or f(i, j) -> bool (False = empty white cell, dashed)."""
    Sy = Sy or S_
    M = np.atleast_2d(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            on = show(i, j) if callable(show) else show
            if not on:
                c.ax.add_patch(Rectangle((x + j * S_, y + i * Sy), S_, Sy, fc="white", ec="#cfcfcf", lw=1.3,
                                         ls=(0, (3, 3)), zorder=2))
                continue
            fc = fill(M[i, j]) if callable(fill) else fill
            if fade:
                fc = mix(fc, "#ffffff", 0.75)
            c.ax.add_patch(Rectangle((x + j * S_, y + i * Sy), S_, Sy, fc=fc, ec=LIGHT if fade else ec, lw=1.5,
                                     zorder=2))
            if numbers:
                c.text(x + (j + .5) * S_, y + (i + .5) * Sy, fmt(M[i, j], dec), fs=fs,
                       color=LIGHTTXT if fade else INK, z=5)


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
    c.fig.savefig(f"{OUT}/{stem}.png", dpi=150, facecolor="white")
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
    if stage >= 3:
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
        if stage >= 4:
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
    Sx, Sy = 64, 44
    W_, H_ = 2150, 860
    c = Canvas(W_, H_)
    y0 = 300
    xX = 250
    xQ = xX + d * Sx + 190
    xK = xQ + dk * Sx + 150
    xV = xK + dk * Sx + 150
    words_left(c, xX - 18, y0, Sy)
    mat(c, xX, y0, X, Sx, fX, fs=15, Sy=Sy)
    name(c, xX + d * Sx / 2, y0 - 45, r"$\mathbf{X}$")
    for k, (xm, M, f, col, nm, Wn) in enumerate(((xQ, Q, fQ, BLUE, r"$\mathbf{Q}$", r"$\mathbf{W}_Q$"),
                                                (xK, K, fK, OCHRE, r"$\mathbf{K}$", r"$\mathbf{W}_K$"),
                                                (xV, V, fV, TEAL, r"$\mathbf{V}$", r"$\mathbf{W}_V$"))):
        on = stage >= k + 2
        mat(c, xm, y0, M, Sx, f, show=on, fs=15, Sy=Sy)
        name(c, xm + dk * Sx / 2, y0 - 45, nm, color=col if on else LIGHTTXT)
        if on and stage < 5:                                   # X -> this matrix, through its learned W
            p, q = (xX + d * Sx / 2 + 40 * k, y0 - 80), (xm + dk * Sx / 2, y0 - 80)
            rad = -2 * (70 + 35 * k) / (q[0] - p[0])         # every arc rises 70-140 px, whatever its length
            arrow(c, p, q, color=col, lw=5, head=30, rad=rad, alpha=0.45)
            mx = (p[0] + q[0]) / 2
            my = y0 - 80 + rad * (q[0] - p[0]) / 2
            g = 9
            gx, gy = mx - 2 * g - 30, my - 4 * g
            c.ax.add_patch(Rectangle((gx - 4, gy - 4), 4 * g + 8, 8 * g + 8, fc="white", ec="none", zorder=7))
            for i in range(8):
                for j in range(4):
                    c.ax.add_patch(Rectangle((gx + j * g, gy + i * g), g, g, fc=mix("#ffffff", col, 0.55),
                                             ec="white", lw=0.8, zorder=8))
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
    Sx, Sy = 92, 62
    Sxs = 118                                  # the s_it cells: wide enough for two decimals and a sign
    W_, H_ = 2760, 720
    c = Canvas(W_, H_)
    yK = 300
    yc = yK + dk * Sy / 2
    xq = 120
    xK = xq + dk * Sx + 130
    xs = xK + n * Sx + 130
    yN = 70
    mat(c, xq, yc - Sy / 2, Q[IT:IT + 1], Sx, fQ, fs=19, Sy=Sy)
    box(c, xq, yc - Sy / 2, 1, dk, Sx, color=BLUE, Sy=Sy)
    name(c, xq + dk * Sx / 2, yN, r"$\mathbf{q}_{it}$", color=BLUE)
    c.text(xq + dk * Sx + 65, yc, r"$\times$", fs=34, color=DARK)
    mat(c, xK, yK, K.T, Sx, fK, fs=19, Sy=Sy)
    words_top(c, xK, yK - 10, Sx, color=OCHRE)
    name(c, xK + n * Sx / 2, yN, r"$\mathbf{K}^{\top}$", color=OCHRE)
    c.text(xK + n * Sx + 65, yc, r"$=$", fs=34, color=DARK)
    show = (lambda i, j: False) if stage == 1 else ((lambda i, j: j == BAN) if stage == 2 else True)
    mat(c, xs, yc - Sy / 2, S[IT:IT + 1], Sxs, fS, show=show, dec=2, fs=18, Sy=Sy)
    words_top(c, xs, yc - Sy / 2 - 10, Sxs, color=OCHRE)
    name(c, xs + n * Sxs / 2, yN, r"$\mathbf{s}_{it}$")
    if stage >= 2:
        box(c, xK + BAN * Sx, yK, dk, 1, Sx, color=OCHRE, lw=5, Sy=Sy)
        box(c, xs + BAN * Sxs, yc - Sy / 2, 1, 1, Sxs, color=INK, lw=4.5, Sy=Sy)
    if stage == 3:
        yd = yK + dk * Sy + 55
        dims(c, xq + dk * Sx / 2, yd, r"$1 \times d_k$")
        dims(c, xK + n * Sx / 2, yd, r"$d_k \times n$")
        dims(c, xs + n * Sxs / 2, yd, r"$1 \times n$")
    save(c, f"d2-s6-c-score-{stage}", W_, H_)


# ---------------------------------------------------------------- 4 one dot product, element by element
def dot(stage):
    """stage 0: q_it and k_ban; 1..4: product l; 5: the sum."""
    Sx, Sy = 104, 72
    W_, H_ = 1750, 820
    c = Canvas(W_, H_)
    yk = 140
    yc = yk + dk * Sy / 2
    xq = 260
    xk = xq + dk * Sx + 140
    xs = xk + Sx + 140
    q, k = Q[IT], K[BAN]
    mat(c, xq, yc - Sy / 2, q[None], Sx, fQ, fs=24, Sy=Sy)
    box(c, xq, yc - Sy / 2, 1, dk, Sx, color=BLUE, Sy=Sy)
    c.text(xq - 22, yc, r"$\mathbf{q}_{it}$", fs=32, color=BLUE, ha="right")
    c.text(xq + dk * Sx + 70, yc, r"$\times$", fs=36, color=DARK)
    mat(c, xk, yk, k[:, None], Sx, fK, fs=24, Sy=Sy)
    box(c, xk, yk, dk, 1, Sx, color=OCHRE, Sy=Sy)
    c.text(xk + Sx + 22, yk + Sy * 0.5, r"$\mathbf{k}_{ban}^{\top}$", fs=32, color=OCHRE, ha="left")
    c.text(xk + Sx + 90, yc, r"$=$", fs=36, color=DARK)
    xs = xk + Sx + 160
    done = stage >= 5
    mat(c, xs, yc - Sy / 2, np.array([[q @ k]]), Sx, fS, show=done, dec=2, fs=24, Sy=Sy)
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
        c.ax.add_patch(Rectangle((x, ys), P, 80, fc=mix("#ffffff", BLUE, 0.15) if on else "white",
                                 ec=INK if cur else ("#8a8a8a" if on else "#cfcfcf"), lw=4 if cur else 1.5,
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
    Sx, Sy = 126, 80
    W_, H_ = 1700, 840
    c = Canvas(W_, H_)
    x0 = 330
    ys = [200, 430, 660]
    words_top(c, x0, ys[0] - 12, Sx, color=OCHRE, fs=24)
    rows = [(S[IT], fS, r"$\mathbf{s}_{it}$"), (ST[IT], shade(GREYC, ST.min(), ST.max()),
                                                r"$\mathbf{s}_{it} / \sqrt{d_k}$"), (A[IT], fA, r"$\boldsymbol{\alpha}_{it}$")]
    for k, (row, f, lab) in enumerate(rows):
        on = stage >= k + 1
        mat(c, x0, ys[k], row[None], Sx, f, show=on, dec=2, fs=22, Sy=Sy)
        c.text(x0 - 25, ys[k] + Sy / 2, lab, fs=30, color=(PLUM if k == 2 else INK) if on else LIGHTTXT, ha="right")
    for k, (lab, col) in enumerate(((r"$\div \sqrt{d_k} = \div 2$", DARK), (r"$\mathrm{softmax}$", RED))):
        on = stage >= k + 2
        xa = x0 + n * Sx / 2
        arrow(c, (xa, ys[k] + Sy + 12), (xa, ys[k + 1] - 12), color="#4a4a4a" if on else LIGHT, lw=3.4)
        c.text(xa + 25, (ys[k] + Sy + ys[k + 1]) / 2, lab, fs=28, color=col if on else LIGHTTXT, ha="left")
    if stage >= 3:
        c.text(x0 + n * Sx + 25, ys[2] + Sy / 2, r"$\Sigma = 1$", fs=28, color=PLUM, ha="left")
        box(c, x0 + BAN * Sx, ys[2], 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    save(c, f"d2-s6-c-weights-{stage}", W_, H_)


# ---------------------------------------------------------------- 6 blend: alpha_j v_j, summed
def blend(stage):
    Sx, Sy = 92, 50
    W_, H_ = 1900, 880
    c = Canvas(W_, H_)
    y0 = 130
    xa = 270
    xv = xa + Sx + 120
    xw = xv + dk * Sx + 170
    words_left(c, xa - 18, y0, Sy, color=TEAL)
    mat(c, xa, y0, A[IT][:, None], Sx, fA, dec=2, fs=17, Sy=Sy)
    name(c, xa + Sx / 2, y0 - 45, r"$\boldsymbol{\alpha}_{it}$", color=PLUM)
    c.text(xa + Sx + 60, y0 + n * Sy / 2, r"$\times$", fs=32, color=DARK)
    mat(c, xv, y0, V, Sx, fV, fs=17, Sy=Sy)
    name(c, xv + dk * Sx / 2, y0 - 45, r"$\mathbf{V}$", color=TEAL)
    c.text(xv + dk * Sx + 85, y0 + n * Sy / 2, r"$\longrightarrow$", fs=32, color=DARK)
    WV_ = A[IT][:, None] * V
    fW = shade(TEAL, WV_.min(), WV_.max())
    mat(c, xw, y0, WV_, Sx, fW, show=stage >= 2, dec=2, fs=17, Sy=Sy)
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
    mat(c, xw, yz, Z[IT][None], Sx, fZ, show=stage >= 3, dec=2, fs=17, Sy=Sy)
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
    Sx, Sy = 126, 80
    W_, H_ = 1800, 600
    c = Canvas(W_, H_)
    x0 = 330
    ys = [220, 430]
    words_top(c, x0, ys[0] - 12, Sx, fs=24)
    fr = shade(GREYC, RAW.min(), RAW.max())
    mat(c, x0, ys[0], RAW[None], Sx, fr, dec=2, fs=22, Sy=Sy)
    c.text(x0 - 25, ys[0] + Sy / 2, r"$\mathbf{x}_{it}\,\mathbf{X}^{\top}$", fs=30, ha="right")
    if stage >= 2:
        box(c, x0 + IT * Sx, ys[0], 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    on = stage >= 3
    mat(c, x0, ys[1], S[IT][None], Sx, fS, show=on, dec=2, fs=22, Sy=Sy)
    c.text(x0 - 25, ys[1] + Sy / 2, r"$\mathbf{q}_{it}\,\mathbf{K}^{\top}$", fs=30, color=INK if on else LIGHTTXT,
           ha="right")
    if on:
        box(c, x0 + BAN * Sx, ys[1], 1, 1, Sx, color=INK, lw=4.5, Sy=Sy)
    save(c, f"d2-s6-c-roles-{stage}", W_, H_)


# ---------------------------------------------------------------- 8 every token at once (one product per slide)
SX8, SY8, Y8, YN8 = 74, 46, 300, 60


def qk(stage):
    Sx, Sy, y0 = SX8, SY8, Y8
    W_, H_ = 2200, 830
    c = Canvas(W_, H_)
    xq = 230
    xk = xq + dk * Sx + 110
    xs = xk + n * Sx + 110
    yk = y0 + (n - dk) * Sy / 2
    words_left(c, xq - 16, y0, Sy, color=BLUE, fs=22)
    mat(c, xq, y0, Q, Sx, fQ, fs=15, Sy=Sy)
    name(c, xq + dk * Sx / 2, YN8, r"$\mathbf{Q}$", color=BLUE)
    c.text(xq + dk * Sx + 55, y0 + n * Sy / 2, r"$\times$", fs=32, color=DARK)
    mat(c, xk, yk, K.T, Sx, fK, fs=15, Sy=Sy)
    words_top(c, xk, yk - 8, Sx, color=OCHRE, fs=20)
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
    W_, H_ = 2200, 830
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
    c.text(xm, yc - 95, r"$\div \sqrt{d_k}$", fs=28, color=DARK)
    c.text(xm, yc - 40, r"$\mathrm{softmax}$", fs=28, color=RED)
    c.text(xm, yc + 40, r"$\mathrm{row\ by\ row}$", fs=22, color=MUTED)
    show = (lambda i, j: False) if stage == 1 else ((lambda i, j: i == IT) if stage == 2 else True)
    mat(c, xa, y0, A, Sx, fA, show=show, dec=2, fs=13, Sy=Sy)
    words_top(c, xa, y0 - 8, Sx, color=OCHRE, fs=20)
    name(c, xa + n * Sx / 2, YN8, r"$\mathbf{A}$", color=PLUM)
    if stage >= 2:
        box(c, xs, y0 + IT * Sy, 1, n, Sx, Sy=Sy)
        box(c, xa, y0 + IT * Sy, 1, n, Sx, Sy=Sy)
        for i in (range(n) if stage >= 3 else [IT]):
            c.text(xa + n * Sx + 14, y0 + (i + .5) * Sy, r"$\Sigma = 1$", fs=19, color=PLUM, ha="left")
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
    words_left(c, x0 - 16, y0, Sc, fs=26)
    words_top(c, x0, y0 - 10, Sc, fs=26, color=OCHRE)
    mat(c, x0, y0, A, Sc, fA, dec=2, fs=18, ec="white")
    box(c, x0, y0 + IT * Sc, 1, n, Sc, lw=4.5)
    c.text(x0 + n * Sc / 2, y0 + n * Sc + 50, r"$\mathrm{keys:\ who\ is\ looked\ at}$", fs=26, color=MUTED)
    c.ax.text(45, y0 + n * Sc / 2, r"$\mathrm{queries:\ who\ asks}$", fontsize=26, color=MUTED, rotation=90,
              ha="center", va="center")
    save(c, "d2-s6-c-heatmap", W_, H_)


def av(stage):
    Sx, Sy, y0 = SX8, SY8, Y8
    W_, H_ = 2200, 830
    c = Canvas(W_, H_)
    xa = 230
    xv = xa + n * Sx + 110
    xz = xv + dk * Sx + 130
    words_left(c, xa - 16, y0, Sy, fs=22)
    mat(c, xa, y0, A, Sx, fA, dec=2, fs=13, Sy=Sy)
    words_top(c, xa, y0 - 8, Sx, color=OCHRE, fs=20)
    name(c, xa + n * Sx / 2, YN8, r"$\mathbf{A}$", color=PLUM)
    c.text(xa + n * Sx + 55, y0 + n * Sy / 2, r"$\times$", fs=32, color=DARK)
    mat(c, xv, y0, V, Sx, fV, fs=15, Sy=Sy)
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
    if stage >= 2:
        box(c, xa, y0 + IT * Sy, 1, n, Sx, Sy=Sy)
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
    W_, H_ = 2680, 1180
    c = Canvas(W_, H_)
    yb = 640                                      # top of the row band
    xX = 230
    xQ = xX + d * Sc + 200
    xS = xQ + dk * Sc + 250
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
    mat(c, xQ, yb, Q, Sc, fQ, show=qkv, numbers=False, fade=fade_rest)
    mat(c, xS, yK, K.T, Sc, fK, show=qkv, numbers=False, fade=fade_rest)
    mat(c, xZ, yV, V, Sc, fV, show=qkv, numbers=False, fade=fade_rest)
    nc = lambda col: (LIGHTTXT if (not qkv or fade_rest) else col)          # noqa: E731
    name(c, xQ + dk * Sc / 2, yb + n * Sc + 45, r"$\mathbf{Q}$", color=nc(BLUE))
    name(c, xS - 55, yK + dk * Sc / 2, r"$\mathbf{K}^{\top}$", color=nc(OCHRE))
    name(c, xZ + dk * Sc / 2, yV - 35, r"$\mathbf{V}$", color=nc(TEAL))
    if qkv:
        for i in range(n):
            c.text(xQ + dk * Sc + 10, yb + (i + .5) * Sc, it(SENT[i]), fs=19, color=nc(BLUE), ha="left")
            c.text(xZ + dk * Sc + 10, yV + (i + .5) * Sc, it(SENT[i]), fs=19, color=nc(TEAL), ha="left")
        words_top(c, xS, yK - 6, Sc, color=nc(OCHRE), fs=18, rot=90)
    if stage == 2:                                # X -> Q, K, V through the learned W's (translucent)
        src = (xX + d * Sc + 4, yb + n * Sc / 2)
        arrow(c, src, (xQ - 8, yb + n * Sc / 2), color=BLUE, lw=7, head=36, alpha=0.4, z=9)
        arrow(c, (xX + d * Sc / 2, yb - 10), (xS - 110, yK + dk * Sc / 2), color=OCHRE, lw=7, head=36,
              rad=-0.2, alpha=0.4, z=9)
        arrow(c, (xX + d * Sc / 2 - 60, yb - 10), (xZ - 20, yV + n * Sc / 2), color=TEAL, lw=7, head=36,
              rad=-0.33, alpha=0.4, z=9)
        c.text(xX + d * Sc + 75, yb + n * Sc / 2 - 34, r"$\mathbf{W}_Q$", fs=26, color=BLUE, z=10)
        c.text(xS - 260, yK - 40, r"$\mathbf{W}_K$", fs=26, color=OCHRE, z=10)
        c.text(xS + 80, yV - 75, r"$\mathbf{W}_V$", fs=26, color=TEAL, z=10)
    sOn = stage >= 3
    mat(c, xS, yb, S, Sc, fS, show=sOn, numbers=False, fade=fade_rest)
    name(c, xS + n * Sc / 2, yb + n * Sc + 45, r"$\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top}$",
         color=INK if (sOn and not fade_rest) else LIGHTTXT)
    aOn = stage >= 4
    on_ = aOn and not end
    xm = xS + n * Sc + 120
    arrow(c, (xS + n * Sc + 25, yb + n * Sc / 2), (xA - 25, yb + n * Sc / 2), color="#4a4a4a" if on_ else LIGHT,
          lw=3.4)
    c.text(xm, yb + n * Sc / 2 - 100, r"$\div \sqrt{d_k}$", fs=24, color=DARK if on_ else LIGHTTXT)
    c.text(xm, yb + n * Sc / 2 - 38, r"$\mathrm{softmax}$", fs=24, color=RED if on_ else LIGHTTXT)
    mat(c, xA, yb, A, Sc, fA, show=aOn, numbers=False, fade=fade_rest)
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
    f8 = shade(GREYC, -1, 1)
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
    for s in (1, 2, 3, 4):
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
