"""S6 · The two heads, same layout: classification (encoder, reads the [CLS] row, W is d x C)
and next token (decoder, reads the last row, W is d x V). Row-vector convention:
z = x W (scores, i.e. pre-activations), y_hat = softmax(z). The row the head reads is BLUE,
the head's weights PURPLE (output layer), probabilities on the SEQUENTIAL scale.
Writes png/s6_head_classify.png and png/s6_head_next_token.png."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

def vec(ax, x0, y0, vals, cell, color, edge="#9a9a9a"):
    for k, v in enumerate(vals):
        ax.add_patch(Rectangle((x0 + k * cell, y0), cell, cell, fc=tint(color, v), ec=edge,
                               lw=0.6, zorder=2))
    ax.add_patch(Rectangle((x0, y0), len(vals) * cell, cell, fc="none", ec=color, lw=1.6, zorder=3))
    return x0 + len(vals) * cell

def head(kind):
    cls = kind == "classify"
    toks = ["[CLS]", "the", "minister", "resigned", "[SEP]"] if cls else ["the", "minister", "resigned"]
    pick = 0 if cls else len(toks) - 1
    n, d, c = len(toks), 6, 0.24
    fig, ax = canvas(14.0, 6.6)
    yt = 4.6                                        # vertical centre of the equation row
    # X_N with the picked row
    x0, y0 = 1.55, yt - n * c / 2
    for i in range(n):
        for j in range(d):
            ax.add_patch(Rectangle((x0 + j * c, y0 + (n - 1 - i) * c), c, c,
                                   fc=tint(BLUE, 0.55) if i == pick else CELL, ec="#9a9a9a",
                                   lw=0.6, zorder=2))
        lab = toks[i]
        label(ax, x0 - 0.1, y0 + (n - 1 - i) * c + c / 2, lab, ha="right",
              size=SMALL, color=BLUE if i == pick else GREY)
    label(ax, x0 + d * c / 2, y0 + n * c + 0.55, r"$X_N$", size=BASE + 2)
    label(ax, x0 + d * c / 2, y0 + n * c + 0.22, "[CLS] row" if cls else "last row",
          color=BLUE, size=SMALL + 1)
    label(ax, x0 + d * c / 2, y0 - 0.25, r"$n \times d$", color=GREY, size=SMALL)
    # arrow to the picked vector
    py = y0 + (n - 1 - pick) * c + c / 2
    arrow(ax, (x0 + d * c + 0.1, py), (3.65, yt), color=GREY, lw=1.4, head=11)
    # x (1 x d)
    xv = 3.75
    vec(ax, xv, yt - c / 2, [0.55] * d, c, BLUE)
    label(ax, xv + d * c / 2, yt + 0.55, r"$x$", size=BASE + 2)
    label(ax, xv + d * c / 2, yt - 0.42, r"$1 \times d$", color=GREY, size=SMALL)
    # times W
    label(ax, 5.55, yt, r"$\cdot$", size=BASE + 10)
    cols = 3 if cls else 12
    wx, wc = 5.85, 0.22
    for i in range(d):
        for j in range(cols):
            ax.add_patch(Rectangle((wx + j * wc, yt - d * wc / 2 + (d - 1 - i) * wc), wc, wc,
                                   fc=tint(PURPLE, 0.22), ec="#9a9a9a", lw=0.6, zorder=2))
    ax.add_patch(Rectangle((wx, yt - d * wc / 2), cols * wc, d * wc, fc="none", ec=PURPLE,
                           lw=1.8, zorder=3))
    wcx = wx + cols * wc / 2
    label(ax, wcx, yt + d * wc / 2 + 0.3, r"$W$", size=BASE + 2)
    label(ax, wcx, yt - d * wc / 2 - 0.25, r"$d \times C$" if cls else r"$d \times V$",
          color=GREY, size=SMALL)
    ex = wx + cols * wc + 0.35
    label(ax, ex, yt, r"$=$", size=BASE + 4)
    # scores z and probabilities y_hat
    m = 3 if cls else 24
    sc = 0.3 if cls else 0.075
    if cls:
        z = np.array([-1.2, 0.3, 2.1])
        p = np.exp(z) / np.exp(z).sum()
        names = ["negative", "neutral", "positive"]
    else:
        p = np.array([1.0 + ((k * 13) % 4) for k in range(m)])
        p = 0.06 * p / (p.sum() - p[1] - p[6] - p[13])   # the other 21 tokens share 0.06
        p[1], p[6], p[13] = 0.62, 0.22, 0.10
        z = np.log(p)
    zn = (z - z.min()) / (z.max() - z.min())
    w_z = m * (c if cls else sc)
    ZC = ex + 0.35 + w_z / 2
    PC = ZC + max(2.8, w_z + 1.0)
    zx = ZC - w_z / 2
    end = vec(ax, zx, yt - sc / 2 if not cls else yt - c / 2, 0.15 + 0.6 * zn,
              sc if not cls else c, BLUE)
    zc = (zx + end) / 2
    label(ax, zc, yt + 0.55, r"$z = xW$", size=BASE + 1)
    label(ax, zc, yt - 0.42, r"$1 \times C$" if cls else r"$1 \times V$", color=GREY, size=SMALL)
    arrow(ax, (ZC + w_z / 2 + 0.15, yt), (PC - w_z / 2 - 0.15, yt), color=GREY, lw=1.6)
    label(ax, (ZC + PC) / 2, yt + 0.28, "softmax", color=GREY, size=SMALL)
    px = PC - w_z / 2
    pend = vec(ax, px, yt - sc / 2 if not cls else yt - c / 2, p / p.max(),
               sc if not cls else c, BLUE)
    pc = (px + pend) / 2
    label(ax, pc, yt + 0.55, r"$\hat{y}$", size=BASE + 2)
    label(ax, pc, yt - 0.42, r"$1 \times C$" if cls else r"$1 \times V$", color=GREY, size=SMALL)
    # bar chart of y_hat underneath
    by, bh = 0.75, 2.2
    bw = 0.9 if cls else 0.2
    gap = 0.45 if cls else 0.07
    total = m * bw + (m - 1) * gap
    bx0 = 7.0 - total / 2
    line(ax, [bx0 - 0.2, bx0 + total + 0.2], [by, by], color=INK, lw=1.2)
    for k in range(m):
        h = max(0.02, p[k] * bh / (0.9 if cls else 0.7))
        xk = bx0 + k * (bw + gap)
        ax.add_patch(Rectangle((xk, by), bw, h, fc=tint(BLUE, 0.85), ec="none", zorder=2))
        if cls:
            label(ax, xk + bw / 2, by - 0.25, names[k], size=SMALL + 1)
            label(ax, xk + bw / 2, by + h + 0.18, f"{p[k]:.2f}", size=SMALL)
        elif k in (1, 6, 13):
            word = {1: "``.''", 6: "after", 13: "today"}[k]
            label(ax, xk + bw / 2, by + h + 0.2, word, size=SMALL + 1)
            label(ax, xk + bw / 2, by - 0.22, f"{p[k]:.2f}", color=GREY, size=TINY)
    label(ax, 7.0, by - 0.62, r"$C = 3$ classes" if cls else
          r"$V$ vocabulary tokens (24 of tens of thousands drawn)", color=GREY, size=SMALL)
    # dashed link from y_hat to the bar chart
    ax.plot([pc, pc, 7.0, 7.0], [yt - 0.62, 3.45, 3.45, by + bh + 0.35], color=RULE, lw=1.0,
            ls=(0, (3, 3)), zorder=1)
    label(ax, 0.2, 6.35, "classify (encoder)" if cls else "next token (decoder)", ha="left",
          size=BASE + 1, **BOLD)
    return save(fig, "s6_head_classify" if cls else "s6_head_next_token")

head("classify")
head("next_token")
