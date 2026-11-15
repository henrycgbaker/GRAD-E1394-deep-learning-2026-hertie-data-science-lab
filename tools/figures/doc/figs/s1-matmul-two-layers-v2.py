"""s1-matmul-two-layers-v2: a batch through two layers, 8 -> 3 -> 5, in the v2 matmul style.
Data/activations grey; W, b one shade per unit in the layer's colour (layer 1 blue, layer 2 teal); only g(.) red.
No dashed hand-off arrow: row 2 simply starts from H(1)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_common import Canvas, grid, outline, tint, BLUE, TEAL, MUTED, INK, ACT

OUT = os.path.dirname(os.path.abspath(__file__))
n, S = 5, 42
XG, ZG, HG, DARK = "#e4e4e4", "#d6d6d6", "#bdbdbd", "#555555"
c = Canvas(2300, 1500)

def row(yc, din, dout, col, l, lab_in, fill_in):
    shades = [tint(col, 0.2 + 0.6 * k / max(dout - 1, 1)) for k in range(dout)]
    ytop = yc - max(din, n) * S / 2 - 30
    ybot = yc + max(din, n) * S / 2 + 55
    def mat(x, r, k, f, name, shp):
        grid(c, x, yc - r * S / 2, r, k, S, f)
        c.text(x + k * S / 2, ytop - 30, name, fs=30)
        c.text(x + k * S / 2, ybot, shp, fs=22, color=MUTED)
        return x + k * S
    def opx(x, s): c.text(x, yc, s, fs=34, color=DARK)
    sh = lambda a, b: rf"${a} \times {b}$"
    x = 330
    e = mat(x, n, din, lambda i, j: fill_in, lab_in, sh("n", din)); opx(e + 60, r"$\times$")
    e = mat(e + 120, din, dout, lambda i, j: shades[j], rf"$\mathbf{{W}}^{{({l})}}$", sh(din, dout)); opx(e + 60, r"$+$")
    e = mat(e + 120, 1, dout, lambda i, j: shades[j], rf"$\mathbf{{b}}^{{({l})}}$", sh(1, dout)); opx(e + 60, r"$=$")
    e = mat(e + 120, n, dout, lambda i, j: ZG, rf"$\mathbf{{Z}}^{{({l})}}$", sh("n", dout))
    c.text(e + 85, yc, r"$\longrightarrow$", fs=34, color=DARK)
    c.text(e + 85, yc - 40, r"$g(\cdot)$", fs=28, color=ACT)
    e = mat(e + 170, n, dout, lambda i, j: HG, rf"$\mathbf{{H}}^{{({l})}}$", sh("n", dout))
    c.text(330 - 22, yc, rf"$\mathrm{{layer}}\ {l}$", fs=24, ha="right", color=DARK)
    c.text(e + 25, yc, rf"${din} \rightarrow {dout}$", fs=26, ha="left", color=INK)
    return e

e1 = row(330, 8, 3, BLUE, 1, r"$\mathbf{X}$", XG)
e2 = row(1000, 3, 5, TEAL, 2, r"$\mathbf{H}^{(1)}$", HG)
W_, y0, y1 = max(e1, e2) + 200, 60, 1230
c.ax.set_xlim(0, W_); c.ax.set_ylim(y1, y0); c.fig.set_size_inches(W_ / 150, (y1 - y0) / 150)
c.save("s1-matmul-two-layers-v2", OUT)

# batch, static and complete (no highlighted row) -- the full non-dynamic version of the batch GIF
import importlib.util
spec = importlib.util.spec_from_file_location("m2", os.path.join(OUT, "s1-matmul-v2.py")); m2 = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0], OUT]; spec.loader.exec_module(m2)
m2.XG = m2.XLITE
m2.draw(3, {"hl_row": False}).save("s1-matmul-v2-3-full", OUT)
