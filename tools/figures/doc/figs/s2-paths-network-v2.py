"""s2-paths-net-2-v2 / s2-paths-net-4-v2: the house-style multi-path figures, v2.
Changes from v1: (1) each route is also written out as a small chain of nodes (as in the original s2-two-paths /
s2-four-paths), with its product of factors beside it and the sum underneath; (2) per-layer colouring throughout:
an edge takes the colour of the layer it feeds (into layer 1 BLUE, into layer 2 TEAL, into the output PLUM), and
each factor d(out)/d(in) takes the colour of the edge it belongs to, in the network, the chains and the formulae.
Off-route edges stay grey. Layer names sit on the left of the network. Run: python s2-paths-network-v2.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from nn_style import Canvas, MUTED
from gen_net_layers import LAYER

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, EDGE, GH = "#b3302f", "#111111", "#cfcfcf"
B1, B2, B3 = LAYER
R, r = 60, 30


def unit(c, p, lab, on=True, icon="sigmoid"):
    c.node(p, R, icon=icon, icon_color=ACT if on else GH, ec=EDGE if on else GH)
    c.text(p[0] - R - 22, p[1], lab, fs=34, ha="right", color=EDGE if on else GH)


def seq(c, x, y, pieces, fs=30):
    """write [(latex, colour), ...] left to right from x, vertically centred on y"""
    rend = c.fig.canvas.get_renderer(); inv = c.ax.transData.inverted()
    for s_, col in pieces:
        t = c.ax.text(x, y, s_, fontsize=fs, color=col, ha="left", va="center", zorder=7)
        x = inv.transform((t.get_window_extent(rend).x1, 0))[0] + 4
    return x


def d(o, i):
    return rf"$\frac{{\partial {o}}}{{\partial {i}}}$"


def mini(c, x, y, names, cols, gap=150):
    """a small chain of nodes, names[0] -> ... -> names[-1]; cols[k] colours the k-th arrow"""
    xs = [x + k * gap for k in range(len(names))]
    for k in range(len(names) - 1):
        c.arrow((xs[k], y), (xs[k + 1], y), r, r, color=cols[k], lw=3.4, head=20, z=3)
    for xx, nm in zip(xs, names):
        c.node((xx, y), r, label=rf"${nm}$", fs=24, lw=3.0)
    return xs[-1] + r


def fig2():
    c = Canvas(2250, 1000)
    DX = 380                                            # network shifted right; layer names on the left
    A, B, U, V, F = (330 + DX, 820), (730 + DX, 820), (330 + DX, 480), (730 + DX, 480), (530 + DX, 150)
    for s, t, col in ((A, U, B2), (A, V, B2), (B, U, None), (B, V, None), (U, F, B3), (V, F, B3)):
        c.arrow(s, t, R, R, color=col or GH, lw=4.2 if col else 2.6, head=26 if col else 18, z=3 if col else 1)
    unit(c, A, r"$a$"); unit(c, B, r"$b$", on=False); unit(c, U, r"$u$"); unit(c, V, r"$v$")
    unit(c, F, r"$f$", icon="identity")
    for y, s_ in ((820, r"$\mathrm{one\ layer}$"), (480, r"$\mathrm{the\ next\ layer}$"), (150, r"$\mathrm{output}$")):
        c.text(60, y, s_, fs=24, color=MUTED, ha="left")
    X0 = 1360
    for y, m in ((330, "u"), (520, "v")):
        xe = mini(c, X0, y, ["a", m, "f"], [B2, B3])
        seq(c, xe + 70, y, [(d("f", m), B3), (d(m, "a"), B2)], fs=34)
    seq(c, X0 - 40, 760, [(r"$\frac{\partial f}{\partial a} = $", EDGE), (d("f", "u"), B3), (d("u", "a"), B2),
                          (r"$+$", EDGE), (d("f", "v"), B3), (d("v", "a"), B2)], fs=38)
    c.save("s2-paths-net-2-v2", OUT)


def fig4():
    c = Canvas(2350, 1250)
    DX = 330
    Wn, A, B, U, V, F = [(x + DX, y) for x, y in ((530, 1090), (330, 790), (730, 790), (330, 470), (730, 470), (530, 150))]
    for s, t, col in ((Wn, A, B1), (Wn, B, B1), (A, U, B2), (A, V, B2), (B, U, B2), (B, V, B2), (U, F, B3), (V, F, B3)):
        c.arrow(s, t, R, R, color=col, lw=4.0, head=26, z=3)
    c.node(Wn, R, label=r"$w$", fs=38)
    unit(c, A, r"$a$"); unit(c, B, r"$b$"); unit(c, U, r"$u$"); unit(c, V, r"$v$")
    unit(c, F, r"$f$", icon="identity")
    for y, s_ in ((1090, r"$\mathrm{a\ parameter}$"), (790, r"$\mathrm{layer}\ 1$"), (470, r"$\mathrm{layer}\ 2$"),
                  (150, r"$\mathrm{output}$")):
        c.text(60, y, s_, fs=24, color=MUTED, ha="left")
    X0 = 1360
    for k, (m1, m2) in enumerate((("a", "u"), ("a", "v"), ("b", "u"), ("b", "v"))):
        y = 300 + k * 150
        xe = mini(c, X0, y, ["w", m1, m2, "f"], [B1, B2, B3], gap=140)
        seq(c, xe + 60, y, [(d("f", m2), B3), (d(m2, m1), B2), (d(m1, "w"), B1)], fs=32)
    seq(c, X0, 940, [(r"$\frac{\partial f}{\partial w} = \mathrm{the\ sum\ of\ the\ four}$", EDGE)], fs=34)
    c.save("s2-paths-net-4-v2", OUT)


fig2()
fig4()
print("wrote", OUT)
