"""S5 · Scaled dot-product attention as two matrix multiplies, following one query i.
Row 1: Q K^T scores every query against every key; divide by sqrt(d_k); softmax each row
-> weights A (row i sums to 1). Row 2: one output entry = weights row i times column c of V.
Row 3: doing that for every column gives output row o_i, a blend of the value rows.
Everything that belongs to query i is TEAL (attention); the key/value column is GOLD.
Matrix labels: name on top (black), picked piece below it (coloured), dims at bottom."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

C = 0.3
fig, ax = canvas(11.4, 8.9)
I, J, COL = 1, 2, 1          # query i, key j, value column c (0-based)


def mat(x0, y0, rows, cols, hl, name, picked=None, pcol=INK, dims=None, ytop=None):
    for r in range(rows):
        for c in range(cols):
            col = hl(r, c)
            fc = tint(col, 0.45) if col else CELL
            ec = col if col else "#9a9a9a"
            ax.add_patch(Rectangle((x0 + c * C, y0 + (rows - 1 - r) * C), C, C, fc=fc,
                                   ec=ec, lw=1.4 if col else 0.8, zorder=3 if col else 2))
    cx = x0 + cols * C / 2
    if picked:
        label(ax, cx, ytop - 0.4, picked, color=pcol, size=SMALL + 1)
    label(ax, cx, ytop, name, size=BASE + 1)
    if dims:
        label(ax, cx, y0 - 0.25, dims, color=GREY, size=SMALL)
    return x0 + cols * C


def op(x, y, s, size=BASE + 4):
    label(ax, x, y, s, size=size)


def step_title(y, s):
    ax.text(0.2, y, s, ha="left", va="center", fontsize=BASE, color=GREY, **BOLD)


# ---------- row 1 ----------
y1 = 6.3
T1 = 8.15
step_title(8.6, r"1 $\cdot$ score every pair, scale, softmax each row")
ym = y1 + 2 * C
xe = mat(0.3, y1, 4, 3, lambda r, c: TEAL if r == I else None, r"$\mathbf{Q}$",
         r"$\mathbf{q}_i$", TEAL, r"$n \times d_k$", ytop=T1)
op(xe + 0.3, ym, r"$\times$")
xe = mat(xe + 0.6, y1 + 0.5 * C, 3, 4, lambda r, c: GOLD if c == J else None,
         r"$\mathbf{K}^{\top}$", r"$\mathbf{k}_j^{\top}$", GOLD, r"$d_k \times m$", ytop=T1)
op(xe + 0.3, ym, r"$=$")
xs = xe + 0.6
xe = mat(xs, y1, 4, 4, lambda r, c: TEAL if (r == I and c == J) else None,
         r"$\mathbf{Q}\mathbf{K}^{\top}$", r"$\mathbf{q}_i \mathbf{k}_j^{\top}$", TEAL,
         r"$n \times m$", ytop=T1)
arrow(ax, (xe + 0.15, ym), (xe + 1.15, ym), color=GREY, lw=1.6, head=12)
label(ax, xe + 0.65, ym + 0.28, r"$\div \sqrt{d_k}$", color=GREY, size=SMALL + 1)
xe = mat(xe + 1.3, y1, 4, 4, lambda r, c: TEAL if (r == I and c == J) else None,
         "scaled scores", r"$\mathbf{q}_i \mathbf{k}_j^{\top} / \sqrt{d_k}$", TEAL, r"$n \times m$", ytop=T1)
arrow(ax, (xe + 0.15, ym), (xe + 1.15, ym), color=GREY, lw=1.6, head=12)
label(ax, xe + 0.65, ym + 0.28, "softmax", color=GREY, size=SMALL + 1)
label(ax, xe + 0.65, ym - 0.28, "each row", color=GREY, size=SMALL)
xw = xe + 1.3
mat(xw, y1, 4, 4, lambda r, c: TEAL if r == I else None, r"weights $\mathbf{A}$",
    r"row $\boldsymbol{\alpha}_i$: sums to 1", TEAL, r"$n \times m$", ytop=T1)

line(ax, [0.2, 11.2], [5.9, 5.9], color=RULE, lw=1.0)

# ---------- row 2 ----------
y2 = 3.3
T2 = 5.15
step_title(5.6, r"2 $\cdot$ one output entry = weights row $i$ $\cdot$ column $c$ of $\mathbf{V}$")
ym = y2 + 2 * C
xe = mat(0.3, y2, 4, 4, lambda r, c: TEAL if r == I else None, r"$\mathbf{A}$",
         r"$\boldsymbol{\alpha}_i$", TEAL, r"$n \times m$", ytop=T2)
op(xe + 0.3, ym, r"$\times$")
xe = mat(xe + 0.6, y2, 4, 3, lambda r, c: GOLD if c == COL else None, r"$\mathbf{V}$",
         r"$\mathbf{V}_{:,c}$", GOLD, r"$m \times d_v$", ytop=T2)
op(xe + 0.3, ym, r"$=$")
xe = mat(xe + 0.6, y2, 4, 3, lambda r, c: TEAL if (r == I and c == COL) else None,
         "output", r"$o_{ic}$", TEAL, r"$n \times d_v$", ytop=T2)
label(ax, xe + 0.5, ym, r"$o_{ic} = \Sigma_j\, \alpha_{ij} V_{jc}$", size=BASE + 2, ha="left")

line(ax, [0.2, 11.2], [2.85, 2.85], color=RULE, lw=1.0)

# ---------- row 3 ----------
y3 = 0.25
T3 = 2.1
step_title(2.55, r"3 $\cdot$ every column $c$: the whole output row $i$")
ym = y3 + 2 * C
xe = mat(0.3, y3, 4, 3, lambda r, c: TEAL if r == I else None, "output",
         r"$\mathbf{o}_i$", TEAL, None, ytop=T3)
label(ax, xe + 0.5, ym, r"$\mathbf{o}_i = \Sigma_j\, \alpha_{ij} \mathbf{v}_j$:  a blend of the value rows",
      size=BASE + 2, ha="left")

save(fig, "s5_scaled_dot_product")
