"""d2-s6-embedding-lookup: token ids -> vectors, as a table lookup and as the equivalent one-hot product.
Toy model (d2_s6_common.py): vocabulary of |V| = 8 tokens, width d = 4, E hand-picked (1 decimal).
"the court overturned the ban" has ids 0 1 2 0 3; X = E[ids] is 5 x 4.
  d2-s6-embedding-lookup-table.png   the lookup: each id points at one row of E, which is copied into X
  d2-s6-embedding-lookup-1..7.png    the same as O E (s1-matmul-v4 style): O is n x |V| one-hot, one row per token;
                                     frame 1 E alone | 2-6 one token each (its one-hot row, the row of E it picks,
                                     and the sum that proves it) | 7 the whole product X = O E
  d2-s6-embedding-lookup.gif / .png  the frames played / the last frame
Colours: E blue (a learned weight matrix, like W in Day 1), the one-hot and X grey (data)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_E, tint, W, T, arr, cells, outline, snap,
                          write_gif, VOCAB, E_TOY, SENT, IDS, num)
from c3_style import block, highlight
from c3_2b import SUF, LIFT, pglow, ncol

S = 92                                         # E, X and (C3: square cells) O cells
SO = S                                         # width of a one-hot column
n, V, d = 5, 8, 4
O = np.zeros((n, V))
O[np.arange(n), IDS] = 1
X = E_TOY[IDS]
EF = lambda i, j, v: tint(C_E, 0.12 + 0.45 * abs(v))        # noqa: E731
YC = 570                                       # vertical centre of E
YE = YC - V * S / 2
YX = YC - n * S / 2


def tok(w):
    return rf"$\mathit{{{w}}}$"


def frame(k):
    """k = 0: E only; 1..5: tokens 1..k done (token k current); 6: all, no current."""
    xo = 430
    xe = xo + V * SO + 95 + 195                # C3 spacing: ~95 for x, then room for E's word labels on its left
    xx = xe + d * S + 135
    CW, CH = xx + d * S + 70, 1230
    c = Canvas(CW, CH)
    cur = k - 1 if 1 <= k <= 5 else None
    done = min(k, 5)
    # ---- tokens and ids
    for i, w in enumerate(SENT):
        col = INK if i < done else "#b5b5b5"
        c.text(xo - 120, YX + (i + .5) * S, tok(w), fs=23, ha="right", color=col)
        c.text(xo - 30, YX + (i + .5) * S, rf"${IDS[i]}$", fs=22, ha="right", color=col)
    c.text(xo - 30, YX - 34, W("id"), fs=20, color=MUTED, ha="right")
    # ---- O, one-hot rows
    rows(c, xo, YX, O, done, prob=True, ints=True)
    for j, w in enumerate(VOCAB):
        c.ax.text(xo + (j + .5) * SO - 6, YX - 12, tok(w), fontsize=18, ha="left", va="bottom", rotation=55,
                  rotation_mode="anchor", color=MUTED, zorder=7)
    if cur is not None:
        highlight(c, xo, YX + cur * S, 1, V, S=S, color=INK)
    c.text(xo + V * SO / 2, YX + n * S + 40, r"$O\ \ \ n \times |\mathcal{V}|$", fs=24, color=INK)
    c.text(xo + V * SO / 2, YX + n * S + 82, W("one-hot rows"), fs=20, color=MUTED)
    c.text(xo + V * SO + 95 / 2 + 5, YC, r"$\times$", fs=32, color=DARK)
    # ---- E with its vocabulary rows
    block(c, xe, YE, E_TOY, weight=C_E, nums=True, S=S, fs=19, scale=1.0)     # C3: learned weight, numbers kept
    for j, w in enumerate(VOCAB):
        c.text(xe - 14, YE + (j + .5) * S, tok(w), fs=19, ha="right", color=MUTED)
        c.text(xe + d * S + 14, YE + (j + .5) * S, rf"${j}$", fs=18, ha="left", color="#a0a0a0")
    if cur is not None:
        highlight(c, xe, YE + IDS[cur] * S, 1, d, S=S, color=INK)
    c.text(xe + d * S / 2, YE - 40, r"$E\ \ \ |\mathcal{V}| \times d$", fs=24, color=C_E)
    c.text(xe + d * S + 135 / 2 + 12, YC, r"$=$", fs=32, color=DARK)
    # ---- X
    if done: pglow(c, xx, YX, d * S, done * S, C_E)          # 2b: X = O E is the product of the table E
    rows(c, xx, YX, X, done)
    if cur is not None:
        highlight(c, xx, YX + cur * S, 1, d, S=S, color=INK)
    c.text(xx + d * S / 2, YX - 40 - (LIFT if done else 0), r"$X$", fs=26, color=ncol(C_E, INK) if done else INK)
    c.text(xx + d * S / 2, YX + n * S + 40, r"$n \times d$", fs=22, color=MUTED)
    # ---- caption / the sum for the current token's first entry
    yS = CH - 150
    if cur is not None:
        terms = [rf"{int(O[cur, j])}\cdot{num(E_TOY[j, 0], 1)[1:-1] if E_TOY[j, 0] >= 0 else '(' + num(E_TOY[j, 0], 1)[1:-1] + ')'}"
                 for j in range(V)]
        s = r"$x_{" + str(cur + 1) + r",1} = " + " + ".join(terms) + " = " + num(X[cur, 0], 1)[1:-1] + "$"
        c.text(CW / 2, yS, s, fs=23, color=INK)
    return c


DATA_LT = "#f1f1f1"


def rows(c, x0, y0, vals, done, prob=False, ints=False):
    """C3 (c3_style) data block whose first `done` rows are computed; the rest are dashed placeholders."""
    R, C = vals.shape
    if done < R:
        block(c, x0, y0 + done * S, vals[done:], S=S, show=False)
    if done:
        block(c, x0, y0, vals[:done], S=S, prob=prob, nums=not ints, fs=19, scale=None if prob else 1.0)
        if ints:
            for i in range(done):
                for j in range(C):
                    c.text(x0 + (j + .5) * S, y0 + (i + .5) * S, f"{int(vals[i, j])}", fs=19,
                           color=INK if vals[i, j] else "#8a8a8a", z=7)


def table():
    """The lookup view: each id points at its row of E; the row is copied into X."""
    c = Canvas(2250, 1000)
    yc = 520
    ye, yx = yc - V * S / 2, yc - n * S / 2
    xi, xe, xx = 400, 820, 1800
    for i, w in enumerate(SENT):
        y = yx + (i + .5) * S
        c.text(xi - 70, y, tok(w), fs=23, ha="right")
        c.ax.add_patch(__import__("matplotlib.patches", fromlist=["FancyBboxPatch"]).FancyBboxPatch(
            (xi - 45, y - 28), 90, 56, boxstyle="round,pad=0,rounding_size=8", fc="#f1f1f1", ec="#9a9a9a", lw=2,
            zorder=3))
        c.text(xi, y, rf"${IDS[i]}$", fs=23)
        arr(c, (xi + 55, y), (xe - 12, ye + (IDS[i] + .5) * S), color="#8a8a8a", lw=2.6, head=20)
        arr(c, (xe + d * S + 260, ye + (IDS[i] + .5) * S), (xx - 14, y), color="#8a8a8a", lw=2.6, head=20)
    c.text(xi, yx - 44, W("id"), fs=20, color=MUTED)
    block(c, xe, ye, E_TOY, weight=C_E, nums=True, S=S, fs=19, scale=1.0)       # C3
    for j, w in enumerate(VOCAB):
        on = j in IDS
        c.text(xe + d * S + 14, ye + (j + .5) * S, rf"${j}\ \ $" + tok(w), fs=20, ha="left",
               color=INK if on else "#a8a8a8")
        if on:
            highlight(c, xe, ye + j * S, 1, d, S=S, color=INK, lw=3.5)
    c.text(xe + d * S / 2, ye - 44, r"$E\ \ \ |\mathcal{V}| \times d = 8 \times 4$", fs=24, color=C_E)
    pglow(c, xx, yx, d * S, n * S, C_E)                                          # 2b
    block(c, xx, yx, X, nums=True, S=S, fs=19, scale=1.0)                       # C3: data, grey
    c.text(xx + d * S / 2, yx - 44 - LIFT, r"$X = E[\mathrm{ids}]$", fs=26, color=ncol(C_E, INK))
    c.text(xx + d * S / 2, yx + n * S + 44, r"$n \times d = 5 \times 4$", fs=22, color=MUTED)
    return c

def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


frame = _crop(frame, 130, 1130)
table = _crop(table, 60)


if __name__ == "__main__":
    name = "d2-s6-embedding-lookup" + SUF
    table().save(f"{name}-table", OUT)
    frames, durs = [], []
    for k in range(7):
        frames.append(snap(frame(k), f"{name}-{k + 1}"))
        durs.append(2400 if 0 < k < 6 else (1800 if k == 0 else 4500))
    frame(6).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    print(name, "X =", X.tolist())
