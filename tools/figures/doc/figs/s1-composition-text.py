"""
s1-composition-text (house style): the text twin of s1-composition.
tokens -> phrases -> concepts -> meaning as a sparse network; strong connections coloured by the
layer they feed, all others light-grey ghosts. Re-use: "bank" feeds both "river bank" and "bank rate",
"rate" feeds both "bank rate" and "rate cut".
Writes s1-composition-text.png/.svg, s1-composition-text-{1..4}.png and s1-composition-text.gif.
Run:  python s1-composition-text.py [outdir]
"""
import sys
from PIL import Image
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, "..")
sys.path.insert(0, ".")
from nn_style import Canvas, MUTED, BLUE, PLUM, OCHRE, ARROW_LIGHT

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
FADE = "#d9d9d9"
TOKGREY = "#777777"
XS = [190, 630, 1090, 1540]
PH = 66
W = [130, 260, 240, 250]

TOK = ["not", "bad", "river", "bank", "rate", "cut"]
PHR = ["not bad", "river bank", "bank rate", "rate cut"]
CON = ["praise", "place", "finance"]
MEA = ["positive", "geography", "economy"]
T2P = {"not bad": ["not", "bad"], "river bank": ["river", "bank"], "bank rate": ["bank", "rate"],
       "rate cut": ["rate", "cut"]}
P2C = {"praise": ["not bad"], "place": ["river bank"], "finance": ["bank rate", "rate cut"]}
C2M = {"positive": ["praise"], "geography": ["place"], "economy": ["finance"]}


def ys(n, y0=250, step=118):
    mid = y0 + step * 2.5
    return [mid + (i - (n - 1) / 2) * step for i in range(n)]


pos, col_of = {}, {}
for k, (names, x) in enumerate(zip([TOK, PHR, CON, MEA], XS)):
    for n, y in zip(names, ys(len(names))):
        pos[n] = (x, y)
        col_of[n] = k


def m(s):
    return r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"


def edge_pt(n, side):
    x, y = pos[n]
    w = W[col_of[n]]
    return (x + side * (w / 2 + 6), y)


def tree(m_):
    cs = C2M[m_]
    ps = sorted({p for c in cs for p in P2C[c]})
    ts = sorted({t for p in ps for t in T2P[p]})
    return {m_, *cs, *ps, *ts}


def draw(active, stem):
    c = Canvas(1760, 940)
    ax = c.ax
    for x, top, word, col in zip(XS, ["input", "early layer", "middle layer", "late layer"],
                                 ["tokens", "phrases", "concepts", "meaning"], [TOKGREY, BLUE, PLUM, OCHRE]):
        c.text(x, 58, m(top), fs=22, color=MUTED)
        c.text(x, 118, m(word), fs=32, color=col)
    links = [(T2P, PHR, TOK, BLUE), (P2C, CON, PHR, PLUM), (C2M, MEA, CON, OCHRE)]
    for mp, upper, lower, lc in links:
        for a in lower:                         # ghosts
            for b in upper:
                p, q = edge_pt(a, 1), edge_pt(b, -1)
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#ececec", lw=1.6, zorder=0)
        for b, srcs in mp.items():              # strong
            for a in srcs:
                on = a in active and b in active
                c.arrow(edge_pt(a, 1), edge_pt(b, -1), 0, 0, color=lc if on else ARROW_LIGHT,
                        lw=4.2 if on else 2.4, head=22 if on else 16, z=2 if on else 1, gap=0)
    for names, k, tc in ((TOK, 0, TOKGREY), (PHR, 1, BLUE), (CON, 2, PLUM), (MEA, 3, OCHRE)):
        for n in names:
            on = n in active
            x, y = pos[n]
            w = W[k]
            if k == 0:
                ax.add_patch(FancyBboxPatch((x - w / 2, y - PH / 2), w, PH, boxstyle="round,pad=0,rounding_size=12",
                                            fc="#e6e6e6" if on else "#f3f3f3", ec="none", zorder=3))
            else:
                ax.add_patch(FancyBboxPatch((x - w / 2, y - PH / 2), w, PH, boxstyle="round,pad=0,rounding_size=14",
                                            fc="white", ec="#111111" if on else FADE, lw=4.5 if on else 3.5,
                                            zorder=3))
            c.text(x, y, m(n), fs=22, color=tc if on else FADE)
    c.save(stem, OUT)


ALL = set(TOK + PHR + CON + MEA)
draw(ALL, "s1-composition-text")
for i, act in enumerate([ALL, tree("positive"), tree("geography"), tree("economy")], 1):
    draw(act, f"s1-composition-text-{i}")

ims = [Image.open(f"{OUT}/s1-composition-text-{i}.png").convert("RGB") for i in range(1, 5)]
w = 1400
ims = [im.resize((w, int(im.height * w / im.width)), Image.LANCZOS) for im in ims]
pal = [im.quantize(colors=128, method=Image.MEDIANCUT) for im in ims]
pal[0].save(f"{OUT}/s1-composition-text.gif", save_all=True, append_images=pal[1:],
            duration=[2200, 2600, 2600, 2600], loop=0, optimize=True)
print("wrote", OUT)
