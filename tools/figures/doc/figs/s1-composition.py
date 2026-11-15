"""
s1-composition (house style): features are composed and RE-composed.
Edges -> parts -> objects as a sparse network: only the strong connections are coloured
(colour = the layer they feed), all others are light grey ghosts. One edge feeds several parts,
one part (the triangle: ear AND roof) feeds several objects.
Writes: s1-composition.png/.svg (static, all trees), s1-composition-{1..4}.png (click-through:
all, then the cat, house and car trees) and s1-composition.gif.
Run:  python s1-composition.py [outdir]
"""
import sys
import numpy as np
from PIL import Image
from matplotlib.patches import Circle, Ellipse, Polygon, Rectangle
sys.path.insert(0, "..")
sys.path.insert(0, ".")
from nn_style import Canvas, MUTED, BLUE, PLUM, OCHRE, ARROW_LIGHT

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
FADE = "#d9d9d9"
R = 62
XS = [330, 900, 1470]
EY = [230, 420, 610, 800]
PY = EY
OY = [325, 515, 705]

EDGES = ["h", "d", "v", "arc"]
PARTS = ["eye", "tri", "wheel", "win"]
OBJS = ["cat", "house", "car"]
E2P = {"eye": ["arc", "h"], "tri": ["d", "h"], "wheel": ["arc", "d", "v"], "win": ["h", "v"]}
P2O = {"cat": ["eye", "tri"], "house": ["tri", "win"], "car": ["wheel", "win"]}
pos = {**{k: (XS[0], y) for k, y in zip(EDGES, EY)},
       **{k: (XS[1], y) for k, y in zip(PARTS, PY)},
       **{k: (XS[2], y) for k, y in zip(OBJS, OY)}}


def icon(ax, name, c, col, z=6):
    x, y = c
    kw = dict(color=col, lw=5, solid_capstyle="round", zorder=z)
    if name == "h":
        ax.plot([x - 30, x + 30], [y, y], **kw)
    elif name == "v":
        ax.plot([x, x], [y - 30, y + 30], **kw)
    elif name == "d":
        ax.plot([x - 24, x + 24], [y + 24, y - 24], **kw)
    elif name == "arc":
        t = np.linspace(np.pi * 0.15, np.pi * 0.85, 50)
        ax.plot(x + 32 * np.cos(t), y - 14 + 32 * np.sin(t) - 6, **kw)
    elif name == "eye":
        ax.add_patch(Ellipse(c, 64, 34, fc="none", ec=col, lw=4.5, zorder=z))
        ax.add_patch(Circle(c, 9, fc=col, ec="none", zorder=z))
    elif name == "tri":
        ax.add_patch(Polygon([(x - 28, y + 24), (x, y - 30), (x + 28, y + 24)], closed=True, fc="none", ec=col,
                             lw=4.5, joinstyle="round", zorder=z))
    elif name == "wheel":
        ax.add_patch(Circle(c, 30, fc="none", ec=col, lw=4.5, zorder=z))
        for a in (0, 60, 120):
            t = np.deg2rad(a)
            ax.plot([x - 30 * np.cos(t), x + 30 * np.cos(t)], [y - 30 * np.sin(t), y + 30 * np.sin(t)],
                    color=col, lw=3, zorder=z)
    elif name == "win":
        ax.add_patch(Rectangle((x - 26, y - 26), 52, 52, fc="none", ec=col, lw=4.5, zorder=z))
        ax.plot([x, x], [y - 26, y + 26], color=col, lw=3.5, zorder=z)
        ax.plot([x - 26, x + 26], [y, y], color=col, lw=3.5, zorder=z)
    elif name == "cat":
        ax.add_patch(Circle((x, y + 6), 24, fc="none", ec=col, lw=4.5, zorder=z))
        for s in (-1, 1):
            ax.add_patch(Polygon([(x + s * 22, y - 4), (x + s * 21, y - 34), (x + s * 7, y - 18)], closed=True,
                                 fc="white", ec=col, lw=4.5, joinstyle="round", zorder=z + 1))
            ax.add_patch(Circle((x + s * 9, y + 2), 3.5, fc=col, ec="none", zorder=z + 2))
    elif name == "house":
        ax.add_patch(Polygon([(x - 30, y - 2), (x, y - 32), (x + 30, y - 2)], closed=True, fc="none", ec=col,
                             lw=4.5, joinstyle="round", zorder=z))
        ax.add_patch(Rectangle((x - 22, y - 2), 44, 34, fc="none", ec=col, lw=4.5, zorder=z))
        ax.add_patch(Rectangle((x - 7, y + 14), 14, 18, fc=col, ec="none", zorder=z))
    elif name == "car":
        ax.add_patch(Polygon([(x - 36, y + 10), (x - 36, y - 2), (x - 20, y - 4), (x - 11, y - 20), (x + 14, y - 20),
                              (x + 23, y - 4), (x + 36, y - 2), (x + 36, y + 10)], closed=True, fc="none", ec=col,
                             lw=4.5, joinstyle="round", zorder=z))
        for s in (-1, 1):
            ax.add_patch(Circle((x + s * 20, y + 14), 9, fc="white", ec=col, lw=4.5, zorder=z + 1))


def tree(obj):
    parts = P2O[obj]
    edges = sorted({e for p in parts for e in E2P[p]})
    return {obj, *parts, *edges}


def draw(active, stem):
    c = Canvas(1800, 960)
    ax = c.ax
    for x, top, word, col in zip(XS, ["early layer", "middle layer", "late layer"],
                                 ["edges", "parts", "objects"], [BLUE, PLUM, OCHRE]):
        c.text(x, 58, r"$\mathrm{" + top.replace(" ", r"\ ") + "}$", fs=22, color=MUTED)
        c.text(x, 118, r"$\mathrm{" + word + "}$", fs=32, color=col)
    # ghost connections: every unit sees every unit below
    for a in EDGES:
        for b in PARTS:
            c.line(pos[a], pos[b], R, R, color="#ececec", lw=1.6, z=0)
    for a in PARTS:
        for b in OBJS:
            c.line(pos[a], pos[b], R, R, color="#ececec", lw=1.6, z=0)
    # strong connections, coloured by the layer they feed
    for p, es in E2P.items():
        for e in es:
            on = e in active and p in active
            c.arrow(pos[e], pos[p], R, R, color=PLUM if on else ARROW_LIGHT, lw=4.2 if on else 2.4,
                    head=22 if on else 16, z=2 if on else 1)
    for o, ps in P2O.items():
        for p in ps:
            on = p in active and o in active
            c.arrow(pos[p], pos[o], R, R, color=OCHRE if on else ARROW_LIGHT, lw=4.2 if on else 2.4,
                    head=22 if on else 16, z=2 if on else 1)
    # units
    for names, col in ((EDGES, BLUE), (PARTS, PLUM), (OBJS, OCHRE)):
        for n in names:
            on = n in active
            c.node(pos[n], R, ec="#111111" if on else FADE, lw=5 if on else 4)
            icon(ax, n, pos[n], col if on else FADE)
    c.save(stem, OUT)


ALL = set(EDGES + PARTS + OBJS)
draw(ALL, "s1-composition")
frames = [ALL, tree("cat"), tree("house"), tree("car")]
for i, act in enumerate(frames, 1):
    draw(act, f"s1-composition-{i}")

ims = [Image.open(f"{OUT}/s1-composition-{i}.png").convert("RGB") for i in range(1, 5)]
w = 1400
ims = [im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) for im in ims]
pal = [im.quantize(colors=128, method=Image.MEDIANCUT) for im in ims]
pal[0].save(f"{OUT}/s1-composition.gif", save_all=True, append_images=pal[1:], duration=[2200, 2600, 2600, 2600],
            loop=0, optimize=True)
print("wrote", OUT)
