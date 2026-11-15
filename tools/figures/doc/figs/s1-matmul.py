"""s1-matmul-1 / -2 / -3 (house style): one layer as matrices, X W + b = Z, g(Z) = H (row-vector convention).
  1: row i of X . column j of W + b_j = z_ij        (one observation, one unit)
  2: row i of X . all of W     + b   = row i of Z  (one observation, all units)
  3: all of X   . all of W     + b   = Z           (a batch through the layer)
Colour: the observation (row i) TERRA; the layer's weights and bias BLUE (layer 1), one shade per unit (column);
cells not in play are ghosted; only g is red."""
from s1_common import Canvas, OUT, grid, outline, op, tint, BLUE, TERRA, MUTED, INK, ACT

n, d, H = 5, 8, 3
S = 46
i_row, j_col = 2, 1
UNIT = [tint(BLUE, t) for t in (0.25, 0.5, 0.8)]      # one shade per unit / column of W
ROWS = [tint(TERRA, t) for t in (0.12, 0.25, 0.4, 0.55, 0.7)]


def fig(mode, stem):
    c = Canvas(2200, 860)
    yc = 430                                          # vertical centre of the row of matrices
    top = lambda r: yc - (i_row + 0.5) * S if r == n else yc - r * S / 2      # noqa: E731
    yX = yc - (i_row + 0.5) * S                       # X, Z, H aligned so row i sits on the centre line
    yW = yc - d * S / 2

    def head(x, w, s, y):
        c.text(x + w / 2, y - 48, s, fs=30)

    def shape(x, w, s):
        c.text(x + w / 2, yW + d * S + 58, s, fs=22, color=MUTED)

    # X
    x0 = 300
    if mode == 3:
        fx = lambda i, j: ROWS[i]                                                  # noqa: E731
    else:
        fx = lambda i, j: tint(TERRA, 0.3) if i == i_row else None                 # noqa: E731
    grid(c, x0, yX, n, d, S, fx)
    outline(c, x0, yX + i_row * S, 1, d, S, TERRA)
    head(x0, d * S, r"$\mathbf{X}$", yW)
    c.text(x0 - 18, yX + (i_row + 0.5) * S, r"$\mathbf{x} = \mathrm{row}\ i$" if mode < 3 else r"$\mathrm{row}\ i$",
           fs=22, ha="right", color=TERRA)
    shape(x0, d * S, r"$1 \times d$" if mode < 3 else r"$n \times d$")
    op(c, x0 + d * S + 60, yc, r"$\times$")
    # W
    xw = x0 + d * S + 120
    if mode == 1:
        fw = lambda i, j: UNIT[1] if j == j_col else None                          # noqa: E731
    else:
        fw = lambda i, j: UNIT[j]                                                  # noqa: E731
    grid(c, xw, yW, d, H, S, fw)
    if mode == 1:
        outline(c, xw + j_col * S, yW, d, 1, S, BLUE)
        c.text(xw + (j_col + 0.5) * S, yW - 18, r"$\mathbf{w} = \mathrm{column}\ j$", fs=22, color=BLUE, va="bottom")
    head(xw, H * S, r"$\mathbf{W}$", yW - (40 if mode == 1 else 0))
    shape(xw, H * S, r"$d \times 1$" if mode == 1 else r"$d \times H$")
    op(c, xw + H * S + 60, yc, r"$+$")
    # b
    xb = xw + H * S + 120
    fb = (lambda i, j: UNIT[1] if j == j_col else None) if mode == 1 else (lambda i, j: UNIT[j])   # noqa: E731
    grid(c, xb, yc - S / 2, 1, H, S, fb)
    head(xb, H * S, r"$\mathbf{b}$", yW)
    shape(xb, H * S, r"$1$" if mode == 1 else r"$1 \times H$")
    op(c, xb + H * S + 60, yc, r"$=$")
    # Z and H
    xz = xb + H * S + 120
    xh = xz + H * S + 150

    def fzh(i, j, hue):
        if mode == 1:
            return hue if (i, j) == (i_row, j_col) else None
        if mode == 2:
            return UNIT[j] if (i == i_row and hue == "z") else (tint(TERRA, 0.25 + 0.2 * j) if i == i_row else None)
        return UNIT[j] if hue == "z" else tint(TERRA, 0.15 + 0.2 * j)

    grid(c, xz, yX, n, H, S, lambda i, j: fzh(i, j, "z") if mode > 1 else (UNIT[1] if (i, j) == (i_row, j_col) else None))
    grid(c, xh, yX, n, H, S, lambda i, j: fzh(i, j, "h") if mode > 1 else (tint(TERRA, 0.5) if (i, j) == (i_row, j_col) else None))
    if mode == 1:
        c.text(xz + (j_col + 0.5) * S, yX + (i_row + 0.5) * S, r"$z_{ij}$", fs=17)
        c.text(xh + (j_col + 0.5) * S, yX + (i_row + 0.5) * S, r"$h_{ij}$", fs=17)
    else:
        outline(c, xz, yX + i_row * S, 1, H, S, TERRA)
        outline(c, xh, yX + i_row * S, 1, H, S, TERRA)
    if mode == 3:
        outline(c, xz + j_col * S, yX + i_row * S, 1, 1, S, INK, lw=3.5, z=5)
        c.text(xz + (j_col + 0.5) * S, yX + (i_row + 0.5) * S, r"$z_{ij}$", fs=15, z=8)
    head(xz, H * S, r"$\mathbf{Z}$", yW)
    head(xh, H * S, r"$\mathbf{H}$", yW)
    op(c, xz + H * S + 75, yc, "g")
    c.text(xh + H * S + 18, yX + (i_row + 0.5) * S, r"$\mathrm{row}\ i$", fs=22, ha="left", color=TERRA)
    zs = {1: r"$1$", 2: r"$1 \times H$", 3: r"$n \times H$"}[mode]
    shape(xz, H * S, zs)
    shape(xh, H * S, zs)
    # crop to the drawing
    W_, y_top, y_bot = xh + H * S + 140, yW - 120, yW + d * S + 100
    c.ax.set_xlim(0, W_)
    c.ax.set_ylim(y_bot, y_top)
    c.fig.set_size_inches(W_ / 150, (y_bot - y_top) / 150)
    c.save(stem, OUT)


fig(1, "s1-matmul-1")
fig(2, "s1-matmul-2")
fig(3, "s1-matmul-3")
