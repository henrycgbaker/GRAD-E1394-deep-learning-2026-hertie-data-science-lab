"""d2-s5-embedding-lookup: ids become vectors, the slide-filling S5 version of d2-s6-embedding-lookup-table.

Toy model of d2_s6_common.py: vocabulary of V = 8 tokens, d = 4, E hand-picked (1 decimal);
"the court overturned the ban" has ids 0 1 2 0 3 and X = E[ids] is T x d = 5 x 4.
  -1  the ids and E (one learned row per vocabulary entry)
  -2  each id picks its row; both "the" pick row 0
  -3  the picked rows stacked: X = E[ids], T x d; the two "the" rows are identical
d2-s5-embedding-lookup.gif plays them; d2-s5-embedding-lookup.png = frame 3.

-alt-1..3 (+ .gif, .png): the same build with d = 3 and the rows of "the", "court", "overturned", "ban" taken from
d2-s5-rnn-step-matmul / d2-s5-rnn-hidden-state-run (their x_t), so the lookup feeds the RNN figures' numbers
directly; the four unused rows are hand-picked. X is then 5 x 3.
-d10-1..3: the same build with d = 10 (cells shaded by value, no numbers), so the vectors look like vectors.
From frame 2 on the two "the" ids and their arrows stay dark, and in frame 3 their arrows from E into X are dark too.
Two extra build frames for the S5 slide 'Ids become vectors' (same canvas as -d10-1..3):
  -d10-0   E alone in focus (outlined heavily), ids and words greyed: "E is a weight matrix"
  -d10-1b  every id picks its row, all arrows grey and no label: "each token id selects one row"
Colours: E blue (a learned weight matrix), ids and X grey (data)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch
from d2_s6_common import (Canvas, OUT, INK, MUTED, DATA, C_E, tint, W, arr, cells, outline, snap, write_gif, VOCAB,
                          E_TOY, SENT, IDS)

RNN_EMB = {"the": [0.3, 0.5, -0.4], "court": [0.9, -0.6, 0.7], "overturned": [-0.5, 1.0, 0.8], "ban": [0.6, 0.4, -1.0]}
E_ALT = np.array([RNN_EMB["the"], RNN_EMB["court"], RNN_EMB["overturned"], RNN_EMB["ban"],
                  [0.7, 0.2, -0.5], [-0.6, 0.8, 0.3], [0.1, -0.7, 0.6], [0.4, -0.3, -0.8]])

V, n = 8, 5
CH = 820
YE = 112                                   # top of E
XI = 400                                   # id boxes
XE = 820                                   # E, left edge
GREY_ARR, DARK_ARR = "#a0a0a0", "#2a2a2a"


def tok(w):
    return rf"$\mathit{{{w}}}$"


def draw(k, E, the_dark=True):
    d = E.shape[1]
    nums = d <= 4                              # d = 10: shading only (no numbers)
    S = 84 if nums else 60
    SX = 116 if nums else S                    # d = 10: square cells; numbered variants stay wide so numbers fit
    YX = YE + V * S / 2 - n * S / 2            # X centred on E
    BH = min(60, S - 10)                       # id box height
    X = E[IDS]
    xx = XE + d * SX + 650                 # X, left edge
    CW = xx + d * SX + 110
    c = Canvas(CW, CH if nums else YE + V * S + 90)
    EF = lambda i, j, v: tint(C_E, 0.12 + 0.45 * abs(v))        # noqa: E731
    the_rows = [i for i, w in enumerate(SENT) if w == "the"]
    # ---- tokens and their ids
    c.text(XI, YX - 50, W("id"), fs=26, color=MUTED)
    for i, w in enumerate(SENT):
        y = YX + (i + .5) * S
        c.text(XI - 70, y, tok(w), fs=30, ha="right", **({"color": "#b8b8b8"} if k == 0 else {}))
        hl = k >= 2 and w == "the" and the_dark
        grey = k == 0
        c.ax.add_patch(FancyBboxPatch((XI - 45, y - BH / 2), 90, BH, boxstyle="round,pad=0,rounding_size=8",
                                      fc="#f6f6f6" if grey else "#ececec", ec="#cfcfcf" if grey else (INK if hl else "#9a9a9a"),
                                      lw=3.6 if hl else 2.2, zorder=3))
        c.text(XI, y, rf"${IDS[i]}$", fs=30 if BH >= 60 else 26, color="#b8b8b8" if grey else INK)
    # ---- E
    cells(c, XE, YE, E, SX, EF, fs=25, dec=1, ec="white", lw=2.5, Sy=S, numbers=nums)
    outline(c, XE, YE, V, d, SX, color=C_E, lw=7 if k == 0 else 3, Sy=S)
    for j, w in enumerate(VOCAB):
        used = j in IDS
        col = INK if (k >= 2 and used) or k == 1 else "#a8a8a8"
        c.text(XE + d * SX + 18, YE + (j + .5) * S, rf"${j}\ \ $" + tok(w), fs=26, ha="left", color=col)
    c.text(XE + d * SX / 2, YE - 44, r"$E\ \ \ V \times d$", fs=30, color=C_E)
    # ---- picking rows
    if k >= 2:
        for j in sorted(set(IDS)):
            outline(c, XE, YE + j * S, 1, d, SX, color=INK, lw=4.2 if j == 0 else 3.2, Sy=S)
        for i in range(n):
            y = YX + (i + .5) * S
            dark = k >= 2 and SENT[i] == "the" and the_dark
            arr(c, (XI + 55, y), (XE - 12, YE + (IDS[i] + .5) * S), color=DARK_ARR if dark else GREY_ARR,
                lw=4.0 if dark else 2.8, head=24)
        if k == 2 and the_dark:
            c.text(XI - 20, YX + n * S + 70, W("same id, same row"), fs=26, color=INK)
    # ---- X
    if k >= 3:
        for i in range(n):
            y = YX + (i + .5) * S
            dark = SENT[i] == "the"
            arr(c, (XE + d * SX + (330 if nums else 380), YE + (IDS[i] + .5) * S), (xx - 14, y), color=DARK_ARR if dark else GREY_ARR,
                lw=4.0 if dark else 2.8, head=24)
        cells(c, xx, YX, X, SX, (lambda i, j, v: tint("#8a8a8a", 0.15 + 0.6 * abs(v))) if not nums else DATA,
              fs=25, dec=1, Sy=S, numbers=nums)
        for i in the_rows:
            outline(c, xx, YX + i * S, 1, d, SX, color=INK, lw=4.2, Sy=S)
        c.text(xx + d * SX / 2, YX - 46, r"$X = E[\mathrm{ids}]$", fs=32)
        c.text(xx + d * SX / 2, YX + n * S + 46, r"$T \times d$", fs=28, color=MUTED)
        c.text(xx + d * SX + 22, YX + 0.5 * S, r"$x_1$", fs=26, ha="left", color=MUTED)
        c.text(xx + d * SX + 22, YX + 3.5 * S, r"$x_4$", fs=26, ha="left", color=MUTED)
    return c


if __name__ == "__main__":
    E_D10 = np.round(np.random.default_rng(10).uniform(-1, 1, (8, 10)), 1)
    for name, E in (("d2-s5-embedding-lookup", E_TOY), ("d2-s5-embedding-lookup-alt", E_ALT),
                    ("d2-s5-embedding-lookup-d10", E_D10)):
        frames = [snap(draw(k, E), f"{name}-{k}") for k in (1, 2, 3)]
        draw(3, E).save(name, OUT)
        if name.endswith("-d10"):
            snap(draw(0, E), f"{name}-0")
            snap(draw(2, E, the_dark=False), f"{name}-1b")
        write_gif(frames, [2200, 2600, 4500], f"{name}.gif")
        print(name, "X =", E[IDS].tolist())
