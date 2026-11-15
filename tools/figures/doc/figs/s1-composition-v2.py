"""
s1-composition-v2 (house style): dynamic versions with much more RE-USE between layers.
Four layers each, every unit drawn on by two or more units above it (strong connections coloured
by the layer they feed; all other connections light-grey ghosts).

Images: edges -> shapes -> parts -> objects
Text:   tokens -> phrases -> concepts -> meaning

Frames: 1 all; 2-5 one top unit's tree each (backward: what it is built from);
        6 forward from one low-level unit (everything it ends up inside).
Writes s1-composition-v2-{1..6}.png + s1-composition-v2.gif and
       s1-composition-text-v2-{1..6}.png + s1-composition-text-v2.gif
Run:  python s1-composition-v2.py [outdir]
"""
import sys
import numpy as np
from PIL import Image
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle, FancyBboxPatch, Arc
sys.path.insert(0, "..")
sys.path.insert(0, ".")
from nn_style import Canvas, MUTED, BLUE, TEAL, PLUM, OCHRE, ARROW_LIGHT

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
FADE = "#d9d9d9"
GHOST = "#efefef"
LCOL = [BLUE, TEAL, PLUM, OCHRE]


def m(s):
    return r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"


# ------------------------------------------------------------------ generic graph machinery
class Graph:
    def __init__(self, layers, links):
        self.layers = layers                      # list of lists of names
        self.links = links                        # list of dicts: upper name -> list of lower names
        self.layer_of = {n: k for k, L in enumerate(layers) for n in L}

    def back(self, top):
        keep, frontier = {top}, {top}
        for k in range(len(self.layers) - 1, 0, -1):
            nxt = set()
            for u in frontier:
                if self.layer_of[u] == k:
                    nxt |= set(self.links[k - 1].get(u, []))
            keep |= nxt
            frontier = nxt
        return keep

    def forward(self, low):
        keep, frontier = {low}, {low}
        for k in range(len(self.layers) - 1):
            nxt = {u for u, srcs in self.links[k].items() if frontier & set(srcs)}
            keep |= nxt
            frontier = nxt
        return keep

    def all(self):
        return {n for L in self.layers for n in L}


def ys(n, mid, step):
    return [mid + (i - (n - 1) / 2) * step for i in range(n)]


def draw_graph(g, active, stem, xs, mid, step, titles, words, word_cols, W, H, node_fn, anchor_fn):
    c = Canvas(W, H)
    ax = c.ax
    pos = {}
    for L, x in zip(g.layers, xs):
        for n, y in zip(L, ys(len(L), mid, step)):
            pos[n] = (x, y)
    for x, t, w, col in zip(xs, titles, words, word_cols):
        c.text(x, 58, m(t), fs=22, color=MUTED)
        c.text(x, 118, m(w), fs=32, color=col)
    for k, mp in enumerate(g.links):
        lc = word_cols[k + 1]
        for a in g.layers[k]:
            for b in g.layers[k + 1]:
                p, q = anchor_fn(pos, a, +1), anchor_fn(pos, b, -1)
                ax.plot([p[0], q[0]], [p[1], q[1]], color=GHOST, lw=1.5, zorder=0)
        for b, srcs in mp.items():
            for a in srcs:
                on = a in active and b in active
                c.arrow(anchor_fn(pos, a, +1), anchor_fn(pos, b, -1), 0, 0, color=lc if on else ARROW_LIGHT,
                        lw=4.0 if on else 2.2, head=20 if on else 14, z=2 if on else 1, gap=0)
    for n, p in pos.items():
        node_fn(c, n, p, g.layer_of[n], n in active)
    c.save(stem, OUT)


def gif(stem, n, durations):
    ims = [Image.open(f"{OUT}/{stem}-{i}.png").convert("RGB") for i in range(1, n + 1)]
    w = 1400
    ims = [im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) for im in ims]
    pal = [im.quantize(colors=128, method=Image.MEDIANCUT) for im in ims]
    pal[0].save(f"{OUT}/{stem}.gif", save_all=True, append_images=pal[1:], duration=durations, loop=0,
                optimize=True)


# ------------------------------------------------------------------ images
R = 52


def icon(ax, name, c, col, z=6):
    x, y = c
    kw = dict(color=col, lw=4.5, solid_capstyle="round", zorder=z)
    pk = dict(fc="none", ec=col, lw=4.2, zorder=z, joinstyle="round")
    if name == "h":
        ax.plot([x - 28, x + 28], [y, y], **kw)
    elif name == "v":
        ax.plot([x, x], [y - 28, y + 28], **kw)
    elif name == "d":
        ax.plot([x - 22, x + 22], [y + 22, y - 22], **kw)
    elif name == "arc":
        ax.add_patch(Arc((x, y + 8), 56, 44, theta1=180, theta2=360, ec=col, lw=4.5, zorder=z))
    elif name == "circle":
        ax.add_patch(Circle(c, 24, **pk))
    elif name == "triangle":
        ax.add_patch(Polygon([(x - 26, y + 22), (x, y - 26), (x + 26, y + 22)], closed=True, **pk))
    elif name == "square":
        ax.add_patch(Rectangle((x - 22, y - 22), 44, 44, **pk))
    elif name == "plus":
        ax.plot([x - 26, x + 26], [y, y], **kw)
        ax.plot([x, x], [y - 26, y + 26], **kw)
    elif name == "archs":                          # arch: verticals with a round top
        ax.add_patch(Arc((x, y - 6), 40, 40, theta1=180, theta2=360, ec=col, lw=4.5, zorder=z))
        ax.plot([x - 20, x - 20], [y - 6, y + 24], **kw)
        ax.plot([x + 20, x + 20], [y - 6, y + 24], **kw)
    elif name == "eye":
        ax.add_patch(Arc((x, y + 10), 62, 44, theta1=180, theta2=360, ec=col, lw=4.2, zorder=z))
        ax.add_patch(Arc((x, y - 10), 62, 44, theta1=0, theta2=180, ec=col, lw=4.2, zorder=z))
        ax.add_patch(Circle(c, 9, fc=col, ec="none", zorder=z))
    elif name == "peak":
        ax.add_patch(Polygon([(x - 26, y + 20), (x, y - 24), (x + 26, y + 20)], closed=True, fc=col, ec=col, lw=2,
                             zorder=z, alpha=0.9))
    elif name == "wheel":
        ax.add_patch(Circle(c, 26, **pk))
        ax.plot([x - 26, x + 26], [y, y], color=col, lw=3, zorder=z)
        ax.plot([x, x], [y - 26, y + 26], color=col, lw=3, zorder=z)
    elif name == "window":
        ax.add_patch(Rectangle((x - 24, y - 24), 48, 48, **pk))
        ax.plot([x, x], [y - 24, y + 24], color=col, lw=3.2, zorder=z)
        ax.plot([x - 24, x + 24], [y, y], color=col, lw=3.2, zorder=z)
    elif name == "door":
        ax.add_patch(Arc((x, y - 8), 36, 36, theta1=180, theta2=360, ec=col, lw=4.2, zorder=z))
        ax.plot([x - 18, x - 18], [y - 8, y + 26], **kw)
        ax.plot([x + 18, x + 18], [y - 8, y + 26], **kw)
        ax.plot([x - 18, x + 18], [y + 26, y + 26], **kw)
        ax.add_patch(Circle((x + 9, y + 10), 3, fc=col, ec="none", zorder=z))
    elif name == "sail":                           # mast + triangular sail (also a fin)
        ax.plot([x - 14, x - 14], [y - 28, y + 26], **kw)
        ax.add_patch(Polygon([(x - 8, y - 26), (x + 24, y + 18), (x - 8, y + 18)], closed=True, **pk))
    elif name == "fish":
        ax.add_patch(Ellipse((x - 6, y), 46, 28, fc="none", ec=col, lw=4.2, zorder=z))
        ax.add_patch(Polygon([(x + 16, y), (x + 34, y - 14), (x + 34, y + 14)], closed=True, **pk))
        ax.add_patch(Circle((x - 18, y - 3), 3.5, fc=col, ec="none", zorder=z + 1))
    elif name == "bus":
        ax.add_patch(Rectangle((x - 36, y - 20), 72, 34, **pk))
        for dx in (-26, -12, 2):
            ax.add_patch(Rectangle((x + dx, y - 14), 10, 10, fc=col, ec="none", zorder=z))
        ax.add_patch(Rectangle((x + 18, y - 14), 10, 24, fc="none", ec=col, lw=3, zorder=z))
        for s_ in (-1, 1):
            ax.add_patch(Circle((x + s_ * 20, y + 16), 8, fc="white", ec=col, lw=4.2, zorder=z + 1))
    elif name == "boat":
        ax.add_patch(Polygon([(x - 34, y + 10), (x + 34, y + 10), (x + 22, y + 26), (x - 22, y + 26)], closed=True, **pk))
        ax.plot([x - 4, x - 4], [y - 32, y + 10], **kw)
        ax.add_patch(Polygon([(x + 2, y - 30), (x + 26, y + 4), (x + 2, y + 4)], closed=True, **pk))
    elif name == "cat":
        ax.add_patch(Circle((x, y + 6), 22, fc="none", ec=col, lw=4.2, zorder=z))
        for s in (-1, 1):
            ax.add_patch(Polygon([(x + s * 20, y - 4), (x + s * 19, y - 30), (x + s * 6, y - 16)], closed=True,
                                 fc="white", ec=col, lw=4.2, joinstyle="round", zorder=z + 1))
            ax.add_patch(Circle((x + s * 8, y + 3), 3.5, fc=col, ec="none", zorder=z + 2))
    elif name == "owl":
        ax.add_patch(Ellipse((x, y + 6), 50, 54, fc="none", ec=col, lw=4.2, zorder=z))
        for s in (-1, 1):
            ax.add_patch(Circle((x + s * 10, y), 8, fc="none", ec=col, lw=3, zorder=z + 1))
            ax.add_patch(Polygon([(x + s * 8, y - 18), (x + s * 18, y - 34), (x + s * 22, y - 14)], closed=True,
                                 fc=col, ec=col, lw=2, zorder=z + 1))
        ax.add_patch(Polygon([(x - 4, y + 10), (x + 4, y + 10), (x, y + 17)], closed=True, fc=col, ec="none",
                             zorder=z + 1))
    elif name == "house":
        ax.add_patch(Polygon([(x - 30, y - 2), (x, y - 30), (x + 30, y - 2)], closed=True, **pk))
        ax.add_patch(Rectangle((x - 22, y - 2), 44, 32, **pk))
        ax.add_patch(Rectangle((x - 6, y + 12), 12, 18, fc=col, ec="none", zorder=z))
    elif name == "car":
        ax.add_patch(Polygon([(x - 34, y + 10), (x - 34, y - 2), (x - 19, y - 4), (x - 10, y - 19), (x + 13, y - 19),
                              (x + 22, y - 4), (x + 34, y - 2), (x + 34, y + 10)], closed=True, **pk))
        for s in (-1, 1):
            ax.add_patch(Circle((x + s * 19, y + 13), 8.5, fc="white", ec=col, lw=4.2, zorder=z + 1))


img = Graph(
    [["h", "v", "d", "arc"],
     ["circle", "triangle", "square", "plus", "archs"],
     ["eye", "peak", "sail", "wheel", "window", "door"],
     ["cat", "owl", "fish", "boat", "house", "car", "bus"]],
    [{"circle": ["arc"], "triangle": ["d", "h"], "square": ["h", "v"], "plus": ["h", "v"], "archs": ["arc", "v", "d"]},
     {"eye": ["circle", "archs"], "peak": ["triangle"], "wheel": ["circle", "plus"], "window": ["square", "plus"],
      "door": ["square", "archs"], "sail": ["triangle", "plus"]},
     {"cat": ["eye", "peak"], "owl": ["eye", "peak"], "fish": ["eye", "sail"], "boat": ["sail", "window"],
      "house": ["peak", "window", "door"], "car": ["wheel", "window", "door"], "bus": ["wheel", "window", "door"]}])


def img_node(c, n, p, k, on):
    c.node(p, R, ec="#111111" if on else FADE, lw=5 if on else 4)
    icon(c.ax, n, p, LCOL[k] if on else FADE)


def img_anchor(pos, n, side):
    x, y = pos[n]
    return (x + side * (R + 4), y)


def circ_anchor(pos, n, side):
    return pos[n]


# arrows between circles: aim centre to centre, clipped at the outline
def img_draw(active, stem):
    c = Canvas(1880, 1330)
    ax = c.ax
    xs = [230, 700, 1170, 1640]
    pos = {}
    for L, x in zip(img.layers, xs):
        for n, y in zip(L, ys(len(L), 760, 160)):
            pos[n] = (x, y)
    for x, t, w, col in zip(xs, ["layer 1", "layer 2", "layer 3", "layer 4"],
                            ["edges", "shapes", "parts", "objects"], LCOL):
        c.text(x, 58, m(t), fs=22, color=MUTED)
        c.text(x, 118, m(w), fs=32, color=col)
    for k, mp in enumerate(img.links):
        for a in img.layers[k]:
            for b in img.layers[k + 1]:
                c.line(pos[a], pos[b], R, R, color=GHOST, lw=1.5, z=0)
        for b, srcs in mp.items():
            for a in srcs:
                on = a in active and b in active
                c.arrow(pos[a], pos[b], R, R, color=LCOL[k + 1] if on else ARROW_LIGHT, lw=4.0 if on else 2.2,
                        head=20 if on else 14, z=2 if on else 1)
    for n, p in pos.items():
        img_node(c, n, p, img.layer_of[n], n in active)
    c.save(stem, OUT)


frames = [img.all(), img.back("cat"), img.back("fish"), img.back("house"), img.back("bus"), img.forward("h")]
for i, act in enumerate(frames, 1):
    img_draw(act, f"s1-composition-v2-{i}")
gif("s1-composition-v2", 6, [2400, 2600, 2600, 2600, 2600, 3200])

# ------------------------------------------------------------------ text
PH = 60
TW = [130, 220, 220, 250]
txt = Graph(
    [["rate", "cut", "bank", "bad"],
     ["rate cut", "bank rate", "bad bank", "bad rate", "bank cut"],
     ["policy", "cost", "finance", "risk", "criticism", "jobs"],
     ["economy", "politics", "markets", "banking", "sentiment", "stance", "employment"]],
    [{"rate cut": ["rate", "cut"], "bank rate": ["bank", "rate"], "bad bank": ["bad", "bank"],
      "bad rate": ["bad", "rate"], "bank cut": ["bank", "cut"]},
     {"policy": ["rate cut", "bank rate"], "cost": ["rate cut", "bad rate"],
      "finance": ["bank rate", "bad bank", "bank cut"], "risk": ["bad bank", "bad rate"],
      "criticism": ["bad bank", "bad rate"], "jobs": ["bank cut"]},
     {"economy": ["policy", "cost", "finance"], "politics": ["policy", "jobs"], "markets": ["finance", "risk", "cost"],
      "banking": ["finance", "risk", "jobs"], "sentiment": ["criticism", "risk"], "stance": ["policy", "criticism"],
      "employment": ["jobs", "cost"]}])
TCOL = ["#777777", BLUE, PLUM, OCHRE]
XT = [180, 600, 1040, 1480]


def txt_anchor(pos, n, side):
    x, y = pos[n]
    return (x + side * (TW[txt.layer_of[n]] / 2 + 6), y)


def txt_node(c, n, p, k, on):
    x, y = p
    w = TW[k]
    if k == 0:
        c.ax.add_patch(FancyBboxPatch((x - w / 2, y - PH / 2), w, PH, boxstyle="round,pad=0,rounding_size=12",
                                      fc="#e6e6e6" if on else "#f3f3f3", ec="none", zorder=3))
    else:
        c.ax.add_patch(FancyBboxPatch((x - w / 2, y - PH / 2), w, PH, boxstyle="round,pad=0,rounding_size=14",
                                      fc="white", ec="#111111" if on else FADE, lw=4.5 if on else 3.5, zorder=3))
    c.text(x, y, m(n), fs=21, color=TCOL[k] if on else FADE)


tframes = [txt.all(), txt.back("economy"), txt.back("sentiment"), txt.back("employment"), txt.back("banking"),
           txt.forward("bank")]
for i, act in enumerate(tframes, 1):
    draw_graph(txt, act, f"s1-composition-text-v2-{i}", XT, 640, 112, ["input", "layer 1", "layer 2", "layer 3"],
               ["tokens", "phrases", "concepts", "meaning"], TCOL, 1720, 1140, txt_node, txt_anchor)
gif("s1-composition-text-v2", 6, [2400, 2600, 2600, 2600, 2600, 3200])
print("wrote", OUT)
