"""s2-two-paths and s2-four-paths (house style): the multivariate chain rule as a sum over routes.
Left: the graph, with every route from the chosen variable to the output f in TERRA (other edges light grey).
Right: one row per route, with the product of local derivatives along it; their sum is the derivative.
  s2-two-paths   a reaches f through u and through v
  s2-four-paths  one more layer: w reaches f along four routes (via a or b, then u or v)"""
from s1_common import Canvas, OUT, W, TERRA, LIGHT, MUTED, INK, tint

R = 52


def graph(c, pos, edges, hot, src, out):
    for p, q in edges:
        on = (p, q) in hot
        c.arrow(pos[p], pos[q], R, R, color=TERRA if on else LIGHT, lw=4.0 if on else 2.6, head=24 if on else 18)
    for k, xy in pos.items():
        ec = TERRA if k in (src, out) else (INK if k not in ("b", "x", "y", "z") or k in hot_nodes(hot) else "#b5b5b5")
        fc = tint(TERRA, 0.15) if k in (src, out) else "white"
        c.node(xy, R, label=rf"${k}$", fs=34, ec=ec, fc=fc, lw=4.0,
               label_color=INK if ec != "#b5b5b5" else "#9a9a9a")


def hot_nodes(hot):
    return {n for e in hot for n in e}


def route(c, x0, y, nodes, expr):
    r = 30
    for k, n in enumerate(nodes):
        xy = (x0 + k * 130, y)
        if k:
            c.arrow((x0 + (k - 1) * 130, y), xy, r, r, color=TERRA, lw=3.0, head=18)
        end = k in (0, len(nodes) - 1)
        c.node(xy, r, label=rf"${n}$", fs=22, lw=3.0, ec=TERRA if end else INK, fc=tint(TERRA, 0.15) if end else "white")
    c.text(x0 + len(nodes) * 130 - 20, y, expr, fs=26, ha="left")


def labels(c, xs, names, y):
    for x, s in zip(xs, names):
        c.text(x, y, W(s), fs=22, color=MUTED)


# ---------------- two paths
c = Canvas(2000, 820)
pos = {"a": (140, 210), "b": (140, 560), "u": (520, 210), "v": (520, 560), "f": (880, 385)}
edges = [("a", "u"), ("a", "v"), ("b", "u"), ("b", "v"), ("u", "f"), ("v", "f")]
hot = [("a", "u"), ("a", "v"), ("u", "f"), ("v", "f")]
graph(c, pos, edges, hot, "a", "f")
labels(c, (140, 520, 880), ("one layer", "the next layer", "output"), 720)
route(c, 1100, 230, "auf", r"$\frac{\partial f}{\partial u}\,\frac{\partial u}{\partial a}$")
route(c, 1100, 450, "avf", r"$\frac{\partial f}{\partial v}\,\frac{\partial v}{\partial a}$")
c.text(1460, 650, r"$\frac{\partial f}{\partial a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a}"
       r" + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$", fs=30, color=INK)
c.save("s2-two-paths", OUT)

# ---------------- four paths
c = Canvas(2100, 1000)
pos = {"w": (110, 120), "x": (110, 330), "y": (110, 540), "z": (110, 750),
       "a": (420, 300), "b": (420, 600), "u": (720, 300), "v": (720, 600), "f": (1000, 450)}
edges = [(i, j) for i in "wxyz" for j in "ab"] + [(i, j) for i in "ab" for j in "uv"] + [("u", "f"), ("v", "f")]
hot = [("w", "a"), ("w", "b")] + [(i, j) for i in "ab" for j in "uv"] + [("u", "f"), ("v", "f")]
graph(c, pos, edges, hot, "w", "f")
labels(c, (110, 420, 720, 1000), ("layer 1", "layer 2", "layer 3", "output"), 900)
for k, (p, q) in enumerate((("a", "u"), ("a", "v"), ("b", "u"), ("b", "v"))):
    route(c, 1160, 150 + k * 165, "w" + p + q + "f",
          rf"$\frac{{\partial f}}{{\partial {q}}}\,\frac{{\partial {q}}}{{\partial {p}}}\,\frac{{\partial {p}}}{{\partial w}}$")
c.text(1600, 860, r"$\frac{\partial f}{\partial w} = \mathrm{the\ sum\ of\ the\ four\ products}$",
       fs=28, color=INK)
c.save("s2-four-paths", OUT)
