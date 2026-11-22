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

S = 92                                         # E and X cells
SO = 60                                        # width of a one-hot column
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
    CW, CH = 2200, 1230
    c = Canvas(CW, CH)
    cur = k - 1 if 1 <= k <= 5 else None
    done = min(k, 5)
    xo, xe, xx = 430, 1220, 1740
    # ---- tokens and ids
    for i, w in enumerate(SENT):
        col = INK if i < done else "#b5b5b5"
        c.text(xo - 120, YX + (i + .5) * S, tok(w), fs=23, ha="right", color=col)
        c.text(xo - 30, YX + (i + .5) * S, rf"${IDS[i]}$", fs=22, ha="right", color=col)
    c.text(xo - 30, YX - 34, W("id"), fs=20, color=MUTED, ha="right")
    # ---- O, one-hot rows
    cells(c, xo, YX, O, SO, lambda i, j, v: "#555555" if v else DATA_LT, fs=20,
          fmt=lambda v: f"${int(v)}$", color=lambda i, j, v: "white" if v else "#8a8a8a",
          show=lambda i, j: i < done, Sy=S)
    for j, w in enumerate(VOCAB):
        c.ax.text(xo + (j + .5) * SO - 6, YX - 12, tok(w), fontsize=18, ha="left", va="bottom", rotation=55,
                  rotation_mode="anchor", color=MUTED, zorder=7)
    if cur is not None:
        outline(c, xo, YX + cur * S, 1, V, SO, color=INK, lw=4.5, Sy=S)
    c.text(xo + V * SO / 2, YX + n * S + 40, r"$O\ \ \ n \times |\mathcal{V}|$", fs=24, color=INK)
    c.text(xo + V * SO / 2, YX + n * S + 82, W("one-hot rows"), fs=20, color=MUTED)
    c.text(xo + V * SO + 50, YC, r"$\times$", fs=32, color=DARK)
    # ---- E with its vocabulary rows
    cells(c, xe, YE, E_TOY, S, EF, fs=19, dec=1, ec="white", lw=2.5)
    outline(c, xe, YE, V, d, S, color=C_E, lw=3)
    for j, w in enumerate(VOCAB):
        c.text(xe - 14, YE + (j + .5) * S, tok(w), fs=19, ha="right", color=MUTED)
        c.text(xe + d * S + 14, YE + (j + .5) * S, rf"${j}$", fs=18, ha="left", color="#a0a0a0")
    if cur is not None:
        outline(c, xe, YE + IDS[cur] * S, 1, d, S, color=INK, lw=4.5)
    c.text(xe + d * S / 2, YE - 40, r"$E\ \ \ |\mathcal{V}| \times d$", fs=24, color=C_E)
    c.text(xe + d * S + 74, YC, r"$=$", fs=32, color=DARK)
    # ---- X
    cells(c, xx, YX, X, S, DATA, fs=19, dec=1, show=lambda i, j: i < done)
    if cur is not None:
        outline(c, xx, YX + cur * S, 1, d, S, color=INK, lw=4.5)
    c.text(xx + d * S / 2, YX - 40, r"$X$", fs=26)
    c.text(xx + d * S / 2, YX + n * S + 40, r"$n \times d$", fs=22, color=MUTED)
    # ---- caption / the sum for the current token's first entry
    yS = CH - 150
    if k == 0:
        cap = "$E$ holds one learned row of $d$ numbers for each of the $|\\mathcal{V}|$ tokens"
    elif k == 6:
        cap = "$X = O\\,E$: the product only copies rows, so in code it is a lookup, $E$[ids]"
    elif cur == 3:
        cap = "the second $\\mathit{the}$ has the same id, so it gets the same row: $E$ ignores context"
    else:
        cap = f"$\\mathit{{{SENT[cur]}}}$ has id {IDS[cur]}: the 1 in its one-hot row picks row {IDS[cur]} of $E$"
    c.text(CW / 2, 70, T(cap), fs=26)
    if cur is not None:
        terms = [rf"{int(O[cur, j])}\cdot{num(E_TOY[j, 0], 1)[1:-1] if E_TOY[j, 0] >= 0 else '(' + num(E_TOY[j, 0], 1)[1:-1] + ')'}"
                 for j in range(V)]
        s = r"$x_{" + str(cur + 1) + r",1} = " + " + ".join(terms) + " = " + num(X[cur, 0], 1)[1:-1] + "$"
        c.text(CW / 2, yS, s, fs=23, color=INK)
        c.text(CW / 2, yS + 52, W("row of ") + r"$O$" + W(" times column 1 of ") + r"$E$" +
               W(": every term is 0 except the one the 1 picks"), fs=20, color=MUTED)
    return c


DATA_LT = "#f1f1f1"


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
    cells(c, xe, ye, E_TOY, S, EF, fs=19, dec=1, ec="white", lw=2.5)
    outline(c, xe, ye, V, d, S, color=C_E, lw=3)
    for j, w in enumerate(VOCAB):
        on = j in IDS
        c.text(xe + d * S + 14, ye + (j + .5) * S, rf"${j}\ \ $" + tok(w), fs=20, ha="left",
               color=INK if on else "#a8a8a8")
        if on:
            outline(c, xe, ye + j * S, 1, d, S, color=INK, lw=3.5)
    c.text(xe + d * S / 2, ye - 44, r"$E\ \ \ |\mathcal{V}| \times d = 8 \times 4$", fs=24, color=C_E)
    cells(c, xx, yx, X, S, DATA, fs=19, dec=1)
    c.text(xx + d * S / 2, yx - 44, r"$X = E[\mathrm{ids}]$", fs=26)
    c.text(xx + d * S / 2, yx + n * S + 44, r"$n \times d = 5 \times 4$", fs=22, color=MUTED)
    return c


if __name__ == "__main__":
    name = "d2-s6-embedding-lookup"
    table().save(f"{name}-table", OUT)
    frames, durs = [], []
    for k in range(7):
        frames.append(snap(frame(k), f"{name}-{k + 1}"))
        durs.append(2400 if 0 < k < 6 else (1800 if k == 0 else 4500))
    frame(6).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    print(name, "X =", X.tolist())
