"""
Representation ladder: a deep network as a chain f_3(f_2(f_1(x))), each layer re-describing the input
(pixels -> edges -> textures -> patterns -> parts -> objects -> cat). Schematic glyphs above each layer; standard NN style below.
Run:  python gen_ladder_v3.py [outdir]     Writes s1-representation-ladder-v3.svg/.png (house style: layer colours, red activations; no bias stubs, too crowded at this scale)
"""
import sys
import numpy as np
from matplotlib.patches import Rectangle, Circle, Polygon
from nn_style import Canvas, ARROW_LIGHT, MUTED, EDGE, BLUE, TEAL, TERRA, PLUM, OCHRE, SAGE
ACT = "#b3302f"                               # activation (red, inside each unit)

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
c = Canvas(2960, 1120)    # no title: it lives in the caption

XS = [200 + 420 * k for k in range(7)]
NS = [5, 4, 4, 4, 4, 4, 1]
YC, SP, R = 700, 135, 52
GY = 150                                      # glyph centre height
LEVEL_COL = ["#777777", BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE]   # one colour per layer f_1..f_6

def col(k):
    return [(XS[k], YC + (i - (NS[k] - 1) / 2) * SP) for i in range(NS[k])]

for k in range(6):
    for p in col(k):
        for q in col(k + 1):
            c.arrow(p, q, R, R, color=LEVEL_COL[k + 1], lw=2.6, head=18)
for p in col(0):
    c.node(p, R, lw=4.5)
for k in range(1, 7):
    for p in col(k):
        c.node(p, R, icon="sigmoid", icon_color=ACT, lw=4.5)
for p in col(0):
    c.ax.add_patch(Rectangle((p[0] - 15, p[1] - 15), 30, 30, fc="#9a9a9a", ec="none", zorder=6))

# function labels between layers
for k, s in enumerate([rf"$f_{i}$" for i in range(1, 7)]):
    c.text((XS[k] + XS[k + 1]) / 2, YC - 2.5 * SP - 15, s, fs=38, color=LEVEL_COL[k + 1])

# ---------- glyphs ----------
ax = c.ax
rng = np.random.default_rng(3)
g, n = 26, 6                                   # pixels: a small grid of grey intensities
for i in range(n):
    for j in range(n):
        v = rng.uniform(0.25, 0.9)
        ax.add_patch(Rectangle((XS[0] - n * g / 2 + j * g, GY - n * g / 2 + i * g), g - 2, g - 2,
                               fc=str(1 - v * 0.75), ec="none"))
for (dx, dy, a) in [(-60, -45, 0), (10, -55, 45), (60, -20, 90), (-50, 25, 135), (15, 30, 20), (65, 50, 120)]:
    t = np.deg2rad(a)                          # edges: short oriented strokes
    ax.plot([XS[1] + dx - 28 * np.cos(t), XS[1] + dx + 28 * np.cos(t)],
            [GY + dy - 28 * np.sin(t), GY + dy + 28 * np.sin(t)], color=BLUE, lw=6, solid_capstyle="round")
x2 = XS[4]                                     # parts: an ear, an eye, whiskers
ax.add_patch(Polygon([(x2 - 85, GY + 10), (x2 - 55, GY - 60), (x2 - 25, GY + 10)], closed=True,
                     fc="none", ec=LEVEL_COL[4], lw=6, joinstyle="round"))
ax.add_patch(Circle((x2 + 40, GY - 25), 26, fc="none", ec=LEVEL_COL[4], lw=6))
ax.add_patch(Circle((x2 + 40, GY - 25), 8, fc=LEVEL_COL[4], ec="none"))
for dy, ang in [(35, -8), (55, 0), (75, 8)]:
    t = np.deg2rad(ang)
    ax.plot([x2 + 5, x2 + 85], [GY + dy, GY + dy + 80 * np.tan(t)], color=LEVEL_COL[4], lw=5, solid_capstyle="round")
x3 = XS[5]                                     # object: a simple cat face assembled from the parts
ax.add_patch(Circle((x3, GY + 10), 62, fc="none", ec=LEVEL_COL[5], lw=6))
for s in (-1, 1):
    ax.add_patch(Polygon([(x3 + s * 58, GY - 20), (x3 + s * 52, GY - 95), (x3 + s * 18, GY - 52)],
                         closed=True, fc="white", ec=LEVEL_COL[5], lw=6, joinstyle="round", zorder=3))
    ax.add_patch(Circle((x3 + s * 22, GY - 2), 8, fc=LEVEL_COL[5], ec="none", zorder=4))
    for dy in (24, 40):
        ax.plot([x3 + s * 20, x3 + s * 95], [GY + dy, GY + dy + (dy - 32) * 0.8], color=LEVEL_COL[5], lw=4,
                solid_capstyle="round", zorder=4)

from matplotlib.patches import FancyBboxPatch
x = XS[2]                                      # textures: fur-like hatching, short strokes repeated with jitter
for i in range(5):
    for j in range(5):
        cx, cy = x - 80 + j * 40, GY - 80 + i * 40
        a = np.deg2rad(60 + rng.normal(0, 8))
        ax.plot([cx - 14 * np.cos(a), cx + 14 * np.cos(a)], [cy - 14 * np.sin(a), cy + 14 * np.sin(a)],
                color=LEVEL_COL[2], lw=4, solid_capstyle="round")
x = XS[3]                                      # patterns: a repeated motif (stripes and spots)
for k in range(3):
    ax.plot([x - 95, x - 15], [GY - 70 + k * 30, GY - 40 + k * 30], color=LEVEL_COL[3], lw=6, solid_capstyle="round")
for i in range(2):
    for j in range(2):
        ax.add_patch(Circle((x + 30 + j * 50, GY - 50 + i * 50), 15, fc="none", ec=LEVEL_COL[3], lw=5))
for k in range(3):
    ax.plot([x - 95 + k * 45, x - 95 + k * 45 + 25], [GY + 95, GY + 45], color=LEVEL_COL[3], lw=6, solid_capstyle="round")
x = XS[6]                                      # the answer: a label
ax.add_patch(FancyBboxPatch((x - 90, GY - 50), 180, 100, boxstyle="round,pad=6,rounding_size=22", fc="none", ec=LEVEL_COL[6], lw=5))
c.text(x, GY - 4, r"$\mathrm{cat}$", fs=44, color=LEVEL_COL[6])

# level names
for x, s, colr in zip(XS, ["pixels", "edges", "textures", "patterns", "parts", "objects", "cat"], LEVEL_COL):
    c.text(x, 1085, rf"$\mathrm{{{s}}}$", fs=28, color=colr)
c.save("s1-representation-ladder-v3", OUT)
print("wrote", OUT)
