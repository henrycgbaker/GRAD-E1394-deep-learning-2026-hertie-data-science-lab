"""s2-eight-paths and s2-paths-net-8-v2: one more layer than s2-four-paths / s2-paths-net-4-v2.
w now reaches f along 2 x 2 x 2 = 8 routes (via a or b, then p or q, then u or v): each extra layer of width 2
doubles the routes. Same style as the four-path versions (s2-paths.py, s2-paths-network-v2.py).
Run: python s2-paths-8.py [outdir]"""
import sys, os, itertools
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUTD = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))

# ---------------- code version (as s2-four-paths)
import s1_common as S
from s1_common import Canvas as C1, W, TERRA, LIGHT, MUTED as M1, INK, tint
R = 46


def graph(c, pos, edges, hot, src, out):
    hn = {n for e in hot for n in e}
    for p, q in edges:
        on = (p, q) in hot
        c.arrow(pos[p], pos[q], R, R, color=TERRA if on else LIGHT, lw=4.0 if on else 2.6, head=24 if on else 18)
    for k, xy in pos.items():
        grey = k in ("x", "y", "z")
        ec = TERRA if k in (src, out) else ("#b5b5b5" if grey else INK)
        c.node(xy, R, label=rf"${k}$", fs=32, ec=ec, fc=tint(TERRA, 0.15) if k in (src, out) else "white", lw=4.0,
               label_color="#9a9a9a" if grey else INK)


def route(c, x0, y, nodes, expr):
    r = 26
    for k, n in enumerate(nodes):
        xy = (x0 + k * 105, y)
        if k:
            c.arrow((x0 + (k - 1) * 105, y), xy, r, r, color=TERRA, lw=2.8, head=16)
        end = k in (0, len(nodes) - 1)
        c.node(xy, r, label=rf"${n}$", fs=20, lw=2.8, ec=TERRA if end else INK, fc=tint(TERRA, 0.15) if end else "white")
    c.text(x0 + len(nodes) * 105 - 20, y, expr, fs=24, ha="left")


c = C1(2300, 1400)
pos = {"w": (110, 200), "x": (110, 480), "y": (110, 760), "z": (110, 1040),
       "a": (390, 400), "b": (390, 840), "p": (660, 400), "q": (660, 840),
       "u": (930, 400), "v": (930, 840), "f": (1180, 620)}
edges = ([(i, j) for i in "wxyz" for j in "ab"] + [(i, j) for i in "ab" for j in "pq"]
         + [(i, j) for i in "pq" for j in "uv"] + [("u", "f"), ("v", "f")])
hot = [("w", "a"), ("w", "b")] + [(i, j) for i in "ab" for j in "pq"] + [(i, j) for i in "pq" for j in "uv"] + [("u", "f"), ("v", "f")]
graph(c, pos, edges, hot, "w", "f")
for x, s in zip((110, 390, 660, 930, 1180), ("layer 1", "layer 2", "layer 3", "layer 4", "output")):
    c.text(x, 1200, W(s), fs=22, color=M1)
for k, (p, q, s_) in enumerate(itertools.product("ab", "pq", "uv")):
    route(c, 1330, 130 + k * 128, "w" + p + q + s_ + "f",
          rf"$\frac{{\partial f}}{{\partial {s_}}}\,\frac{{\partial {s_}}}{{\partial {q}}}\,\frac{{\partial {q}}}{{\partial {p}}}\,\frac{{\partial {p}}}{{\partial w}}$")
c.text(1760, 1200, r"$\frac{\partial f}{\partial w} = \mathrm{the\ sum\ of\ the\ eight\ products}$", fs=28, color=INK)
c.save("s2-eight-paths", OUTD)

# ---------------- house-style version (as s2-paths-net-4-v2)
from nn_style import Canvas, MUTED
from gen_net_layers import LAYER
import importlib.util
spec = importlib.util.spec_from_file_location("pn2", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2-paths-network-v2.py"))
ACT, EDGE, GH = "#b3302f", "#111111", "#cfcfcf"
B1, B2, B3 = LAYER
B4 = "#c9a24f"     # ochre for the extra layer's edges
RR, r = 60, 30


def unit(c, p, lab, icon="sigmoid"):
    c.node(p, RR, icon=icon, icon_color=ACT, ec=EDGE)
    c.text(p[0] - RR - 22, p[1], lab, fs=34, ha="right", color=EDGE)


def seq(c, x, y, pieces, fs=30):
    rend = c.fig.canvas.get_renderer(); inv = c.ax.transData.inverted()
    for s_, col in pieces:
        t = c.ax.text(x, y, s_, fontsize=fs, color=col, ha="left", va="center", zorder=7)
        x = inv.transform((t.get_window_extent(rend).x1, 0))[0] + 4
    return x


def d(o, i):
    return rf"$\frac{{\partial {o}}}{{\partial {i}}}$"


def mini(c, x, y, names, cols, gap=130):
    xs = [x + k * gap for k in range(len(names))]
    for k in range(len(names) - 1):
        c.arrow((xs[k], y), (xs[k + 1], y), r, r, color=cols[k], lw=3.4, head=20, z=3)
    for xx, nm in zip(xs, names):
        c.node((xx, y), r, label=rf"${nm}$", fs=24, lw=3.0)
    return xs[-1] + r


c = Canvas(2450, 1600)
DX = 330
P = {k: (x + DX, y) for k, (x, y) in {"w": (530, 1440), "a": (330, 1140), "b": (730, 1140), "p": (330, 820),
                                        "q": (730, 820), "u": (330, 490), "v": (730, 490), "f": (530, 160)}.items()}
for s, t, col in ([("w", "a", B1), ("w", "b", B1)] + [(i, j, B2) for i in "ab" for j in "pq"]
                  + [(i, j, B4) for i in "pq" for j in "uv"] + [("u", "f", B3), ("v", "f", B3)]):
    c.arrow(P[s], P[t], RR, RR, color=col, lw=4.0, head=26, z=3)
c.node(P["w"], RR, label=r"$w$", fs=38)
for k in "abpquv":
    unit(c, P[k], rf"${k}$")
unit(c, P["f"], r"$f$", icon="identity")
for y, s_ in ((1440, r"$\mathrm{a\ parameter}$"), (1140, r"$\mathrm{layer}\ 1$"), (820, r"$\mathrm{layer}\ 2$"),
              (490, r"$\mathrm{layer}\ 3$"), (160, r"$\mathrm{output}$")):
    c.text(60, y, s_, fs=24, color=MUTED, ha="left")
X0 = 1360
for k, (m1, m2, m3) in enumerate(itertools.product("ab", "pq", "uv")):
    y = 260 + k * 130
    xe = mini(c, X0, y, ["w", m1, m2, m3, "f"], [B1, B2, B4, B3], gap=120)
    seq(c, xe + 50, y, [(d("f", m3), B3), (d(m3, m2), B4), (d(m2, m1), B2), (d(m1, "w"), B1)], fs=28)
seq(c, X0, 1380, [(r"$\frac{\partial f}{\partial w} = \mathrm{the\ sum\ of\ the\ eight}$", EDGE)], fs=34)
c.save("s2-paths-net-8-v2", OUTD)
print("wrote", OUTD)
