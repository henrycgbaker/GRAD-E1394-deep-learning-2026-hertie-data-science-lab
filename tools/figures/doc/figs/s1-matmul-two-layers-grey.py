"""s1-matmul-two-layers (house style): a batch through two layers, 8 -> 3 -> 5.
Row 1:  X (n x 8) W(1) (8 x 3) + b(1) = Z(1) -g-> H(1) (n x 3)
Row 2:  H(1) (n x 3) W(2) (3 x 5) + b(2) = Z(2) -g-> H(2) (n x 5)
Each row of the data is one observation and keeps its shade (TERRA) from X to H(2); weights and biases carry their
layer's colour (layer 1 BLUE, layer 2 TEAL). Only the number of columns changes."""
from matplotlib.patches import Rectangle
from s1_common import Canvas, OUT, grid, op, arr, tint, BLUE, TEAL, TERRA, MUTED, INK

n, S = 5, 40
OBS = [tint(TERRA, t) for t in (0.12, 0.24, 0.36, 0.5, 0.64)]
c = Canvas(1600, 1120)


def row(y, xin, din, dout, wcol, lab_in, l):
    top = y - max(din, n) * S / 2
    bot = y + max(din, n) * S / 2

    def mat(x, r, k, fill, name, shape):
        grid(c, x, y - r * S / 2, r, k, S, fill)
        c.text(x + k * S / 2, top - 40, name, fs=26)
        c.text(x + k * S / 2, bot + 38, shape, fs=19, color=MUTED)
        return x + k * S

    obs = lambda i, j: OBS[i]                                            # noqa: E731
    sh = lambda a, b: rf"${a} \times {b}$"                               # noqa: E731
    e = mat(xin, n, din, (lambda i, j: "#ededed") if l == 1 else (lambda i, j: "#bdbdbd"), lab_in, sh("n", din))
    op(c, e + 50, y, r"$\times$", fs=28)
    e = mat(e + 100, din, dout, tint(wcol, 0.32), rf"$\mathbf{{W}}^{{({l})}}$", sh(din, dout))
    op(c, e + 50, y, r"$+$", fs=28)
    e = mat(e + 100, 1, dout, tint(wcol, 0.32), rf"$\mathbf{{b}}^{{({l})}}$", sh(1, dout))
    op(c, e + 50, y, r"$=$", fs=28)
    e = mat(e + 100, n, dout, lambda i, j: "#d6d6d6", rf"$\mathbf{{Z}}^{{({l})}}$", sh("n", dout))
    op(c, e + 65, y, "g", fs=28)
    xh = e + 130
    e = mat(xh, n, dout, lambda i, j: "#bdbdbd", rf"$\mathbf{{H}}^{{({l})}}$", sh("n", dout))
    c.ax.add_patch(Rectangle((xh, y - n * S / 2), dout * S, n * S, fc="none", ec=INK, lw=3.2, zorder=4))
    c.text(xh + dout * S / 2, bot + 78, rf"${din} \rightarrow {dout}$", fs=19, color=INK)
    return e


y1, y2 = 300, 860
e1 = row(y1, 140, 8, 3, BLUE, r"$\mathbf{X}$", 1)
row(y2, 140, 3, 5, TEAL, r"$\mathbf{H}^{(1)}$", 2)
# H(1), the output of layer 1, is the input of layer 2 (dashed connector)
xr, ym = e1 + 40, 590
kw = dict(color=MUTED, lw=2.4, ls=(0, (5, 4)), zorder=1)
c.ax.plot([e1 + 8, xr, xr, 60, 60], [y1, y1, ym, ym, y2], **kw)
arr(c, (60, y2), (132, y2), color=MUTED, lw=2.4, head=22)
c.save("s1-matmul-two-layers-grey", OUT)
