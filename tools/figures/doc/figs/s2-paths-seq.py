"""s2-paths-seq-1/2/3: the two-, four- and eight-route figures (s2-two-paths, s2-four-paths, s2-eight-paths) redrawn
as ONE additive click-through. All three share the canvas, scale and the positions of everything already shown:
  LHS  the output f and the layers next to it stay put; each click adds one more layer on the LEFT
       (1: a -> u,v -> f   2: w -> a,b -> u,v -> f   3: w -> p,q -> a,b -> u,v -> f)
  RHS  every route is drawn right-anchored on f, so earlier routes keep their place and only grow leftwards;
       new routes are added as new rows below; the products keep their prefix (df/du du/da ...).
Run: python s2-paths-seq.py [outdir]"""
import sys, os, itertools
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s1_common import Canvas, W, TERRA, LIGHT, MUTED, INK, tint
OUTD = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))

R, r = 46, 26
CW, CH = 2560, 1420
XF, STEP = 1250, 290                     # the output column, and the gap between columns (fixed for all frames)
YH = (380, 820)                          # the two units of every hidden layer
YIN = (150, 450, 750, 1050)              # the four inputs (w + three grey ones)
YF = 600
RX, RG, RY0, RDY = 2010, 110, 150, 130   # routes: f's x, node gap, first row, row gap
LABY = 1270


def d(o, i):
    return rf"\frac{{\partial {o}}}{{\partial {i}}}"


def frame(n):
    """n = 1, 2, 3 : the number of layers between the source and f."""
    c = Canvas(CW, CH)
    hidden = [("u", "v"), ("a", "b"), ("p", "q")][:max(2, n)]  # placed columns, from f leftwards
    cols = {}                                                  # name -> (x, y)
    cols["f"] = (XF, YF)
    for k, (t, b) in enumerate(hidden):
        x = XF - (k + 1) * STEP
        cols[t], cols[b] = (x, YH[0]), (x, YH[1])
    if n == 1:                                                 # frame 1: the source is a itself (b grey)
        src, grey = "a", {"b"}
        layers = [("a", "b"), ("u", "v")]
        hidden = hidden[:1]
    else:
        xs = XF - (n + 1) * STEP
        for nm, y in zip("wxyz", YIN):
            cols[nm] = (xs, y)
        src, grey = "w", set("xyz")
        layers = [tuple("wxyz")] + hidden[::-1]
    edges = [(i, j) for L1, L2 in zip(layers, layers[1:]) for i in L1 for j in L2] + [("u", "f"), ("v", "f")]
    hot = lambda e: e[0] not in grey
    for e in edges:
        on = hot(e)
        c.arrow(cols[e[0]], cols[e[1]], R, R, color=TERRA if on else LIGHT, lw=4.0 if on else 2.6, head=24 if on else 18)
    for k, xy in cols.items():
        g = k in grey
        end = k in (src, "f")
        c.node(xy, R, label=rf"${k}$", fs=32, lw=4.0, ec=TERRA if end else ("#b5b5b5" if g else INK),
               fc=tint(TERRA, 0.15) if end else "white", label_color="#9a9a9a" if g else INK)
    # column labels (fixed per column)
    c.text(XF, LABY, W("output"), fs=22, color=MUTED)
    for k in range(len(layers) - 1):
        x = XF - (k + 1) * STEP
        c.text(x, LABY, W("hidden"), fs=22, color=MUTED)
    c.text(XF - len(layers) * STEP, LABY, W("input"), fs=22, color=MUTED)
    # routes, right-anchored on f; rows in an order that keeps earlier rows first
    mids = [h for h in hidden[::-1]]                           # e.g. [(p,q),(a,b),(u,v)]
    if n == 1:
        routes = [("a", m) for m in "uv"]
    else:
        routes = [("w",) + combo for combo in itertools.product(*mids)]
    for k, rt in enumerate(routes):
        y = RY0 + k * RDY
        chain = list(rt) + ["f"]
        xs = [RX - (len(chain) - 1 - i) * RG for i in range(len(chain))]
        for i in range(1, len(chain)):
            c.arrow((xs[i - 1], y), (xs[i], y), r, r, color=TERRA, lw=2.8, head=16)
        for i, (x, nm) in enumerate(zip(xs, chain)):
            end = i in (0, len(chain) - 1)
            c.node((x, y), r, label=rf"${nm}$", fs=20, lw=2.8, ec=TERRA if end else INK,
                   fc=tint(TERRA, 0.15) if end else "white")
        rev = chain[::-1]
        prod = r"\,".join(d(rev[i], rev[i + 1]) for i in range(len(rev) - 1))
        c.text(RX + 70, y, rf"${prod}$", fs=24, ha="left")
    s = {1: r"$\frac{\partial f}{\partial a} = \mathrm{the\ sum\ of\ the\ two\ products}$",
         2: r"$\frac{\partial f}{\partial w} = \mathrm{the\ sum\ of\ the\ four\ products}$",
         3: r"$\frac{\partial f}{\partial w} = \mathrm{the\ sum\ of\ the\ eight\ products}$"}[n]
    c.text(RX - 4 * RG - r, LABY, s, fs=30, ha="left", color=INK)
    c.save(f"s2-paths-seq-{n}", OUTD)


for n in (1, 2, 3):
    frame(n)
print("wrote", OUTD)
