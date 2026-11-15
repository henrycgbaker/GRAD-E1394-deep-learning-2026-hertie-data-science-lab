"""
s1-feature-hierarchy (house style): pixels -> edges -> textures -> parts -> objects -> head -> "cat".
Each layer in its own colour (arrows into it share that colour, as in the network figures);
the head is a unit with its activation in red; muted labels, Computer Modern text.
Run:  python gen_feature_hierarchy.py [outdir]
"""
import sys
import numpy as np
from matplotlib.patches import Rectangle, Circle, Polygon, Ellipse, FancyBboxPatch
from nn_style import Canvas, MUTED, BLUE, TEAL, PLUM, OCHRE

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
ACT = "#b3302f"
GRID = "#c9c9c9"
COLS = [BLUE, TEAL, PLUM, OCHRE]

c = Canvas(2120, 500)
ax = c.ax
S, G = 104, 14                       # cell size, gap
YC = 330                             # vertical centre of the grids
XC = [120, 430, 760, 1090, 1420]     # pixels, layer 1..4
XH, XO = 1700, 1950                  # head, output
LW = 6


def cells(xc):
    """Centres of the 2x2 cells of a layer column, drawn as thin grey squares."""
    out = []
    for r in (-1, 1):
        for q in (-1, 1):
            cx, cy = xc + q * (S + G) / 2, YC + r * (S + G) / 2
            ax.add_patch(FancyBboxPatch((cx - S / 2, cy - S / 2), S, S, boxstyle="round,pad=0,rounding_size=10",
                                        fc="white", ec=GRID, lw=2.2, zorder=2))
            out.append((cx, cy))
    return out


def line(p, q, col, lw=LW):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=lw, solid_capstyle="round", zorder=4)


# ---- column titles
titles = [(r"$\mathrm{input}$", r"$\mathrm{pixels}$", "#777777")] + \
         [(rf"$\mathrm{{layer\ {k + 1}}}$", rf"$\mathrm{{{w}}}$", COLS[k])
          for k, w in enumerate(["edges", "textures", "parts", "objects"])]
for x, (t, w, col) in zip(XC, titles):
    c.text(x, 72, t, fs=22, color=MUTED)
    c.text(x, 140, w, fs=30, color=col)
c.text(XH, 72, r"$\mathrm{head}$", fs=22, color=MUTED)
c.text(XO, 72, r"$\mathrm{prediction}$", fs=22, color=MUTED)

# ---- arrows between columns, coloured by the layer they feed (as in the network figures)
half = S + G / 2 + 8
for k in range(4):
    x0 = XC[k] + (60 if k == 0 else half)
    x1 = XC[k + 1] - half
    c.arrow((x0, YC), (x1, YC), 0, 0, color=COLS[k], lw=4, head=24)
c.arrow((XC[4] + half, YC), (XH - 62, YC), 0, 0, color="#808080", lw=4, head=24)
c.arrow((XH + 62, YC), (XO - 60, YC), 0, 0, color="#808080", lw=4, head=24)

# ---- input: a small grid of grey pixels
rng = np.random.default_rng(7)
n, g = 5, 20
for i in range(n):
    for j in range(n):
        v = rng.uniform(0.2, 0.85)
        ax.add_patch(Rectangle((XC[0] - n * g / 2 + j * g, YC - n * g / 2 + i * g), g - 2, g - 2,
                               fc=str(round(1 - 0.7 * v, 2)), ec="none", zorder=3))

# ---- layer 1: oriented edges
for (cx, cy), a in zip(cells(XC[1]), (0, 45, 90, 135)):
    t = np.deg2rad(a)
    d = 34 * np.array([np.cos(t), -np.sin(t)])
    line((cx - d[0], cy - d[1]), (cx + d[0], cy + d[1]), BLUE, lw=7)

# ---- layer 2: textures
(c1, c2, c3, c4) = cells(XC[2])
for k in range(4):                                   # stripes
    x = c1[0] - 33 + k * 20
    line((x, c1[1] + 34), (x + 18, c1[1] - 34), TEAL, lw=5)
for i in range(4):                                   # dots
    for j in range(4):
        ax.add_patch(Circle((c2[0] - 33 + j * 22, c2[1] - 33 + i * 22), 5.5, fc=TEAL, ec="none", zorder=4))
for i in range(4):                                   # checker
    for j in range(4):
        if (i + j) % 2 == 0:
            ax.add_patch(Rectangle((c3[0] - 40 + j * 20, c3[1] - 40 + i * 20), 20, 20, fc=TEAL, ec="none", zorder=4))
xx = np.linspace(-38, 38, 60)                         # waves
for dy in (-22, 0, 22):
    ax.plot(c4[0] + xx, c4[1] + dy + 7 * np.sin(xx / 7), color=TEAL, lw=4.5, zorder=4, solid_capstyle="round")

# ---- layer 3: parts (eye, ear, wheel, window)
(p1, p2, p3, p4) = cells(XC[3])
ax.add_patch(Ellipse(p1, 76, 42, fc="none", ec=PLUM, lw=5, zorder=4))
ax.add_patch(Circle(p1, 12, fc=PLUM, ec="none", zorder=5))
ax.add_patch(Polygon([(p2[0] - 32, p2[1] + 32), (p2[0], p2[1] - 36), (p2[0] + 32, p2[1] + 32)], closed=True,
                     fc="none", ec=PLUM, lw=5, joinstyle="round", zorder=4))
ax.add_patch(Circle(p3, 36, fc="none", ec=PLUM, lw=5, zorder=4))
for a in range(0, 180, 45):
    t = np.deg2rad(a)
    d = 36 * np.array([np.cos(t), np.sin(t)])
    line((p3[0] - d[0], p3[1] - d[1]), (p3[0] + d[0], p3[1] + d[1]), PLUM, lw=3.5)
ax.add_patch(Rectangle((p4[0] - 32, p4[1] - 32), 64, 64, fc="none", ec=PLUM, lw=5, zorder=4))
line((p4[0], p4[1] - 32), (p4[0], p4[1] + 32), PLUM, lw=4)
line((p4[0] - 32, p4[1]), (p4[0] + 32, p4[1]), PLUM, lw=4)

# ---- layer 4: objects (cat, car, house, bird), outlines
(o1, o2, o3, o4) = cells(XC[4])
cx, cy = o1                                          # cat face
ax.add_patch(Circle((cx, cy + 6), 28, fc="none", ec=OCHRE, lw=5, zorder=4))
for s in (-1, 1):
    ax.add_patch(Polygon([(cx + s * 26, cy - 6), (cx + s * 24, cy - 40), (cx + s * 8, cy - 22)], closed=True,
                         fc="white", ec=OCHRE, lw=5, joinstyle="round", zorder=5))
    ax.add_patch(Circle((cx + s * 10, cy + 2), 4, fc=OCHRE, ec="none", zorder=6))
cx, cy = o2                                          # car
ax.add_patch(Polygon([(cx - 40, cy + 14), (cx - 40, cy - 2), (cx - 22, cy - 4), (cx - 12, cy - 22), (cx + 16, cy - 22),
                      (cx + 26, cy - 4), (cx + 40, cy - 2), (cx + 40, cy + 14)], closed=True,
                     fc="none", ec=OCHRE, lw=5, joinstyle="round", zorder=4))
for s in (-1, 1):
    ax.add_patch(Circle((cx + s * 22, cy + 18), 10, fc="white", ec=OCHRE, lw=5, zorder=5))
cx, cy = o3                                          # house
ax.add_patch(Polygon([(cx - 34, cy - 4), (cx, cy - 36), (cx + 34, cy - 4)], closed=True, fc="none", ec=OCHRE, lw=5,
                     joinstyle="round", zorder=4))
ax.add_patch(Rectangle((cx - 26, cy - 4), 52, 40, fc="none", ec=OCHRE, lw=5, zorder=4))
ax.add_patch(Rectangle((cx - 8, cy + 14), 16, 22, fc=OCHRE, ec="none", zorder=5))
cx, cy = o4                                          # bird
ax.add_patch(Ellipse((cx - 4, cy + 8), 56, 32, fc="none", ec=OCHRE, lw=5, zorder=4))
ax.add_patch(Circle((cx + 24, cy - 14), 13, fc="white", ec=OCHRE, lw=5, zorder=5))
ax.add_patch(Polygon([(cx + 36, cy - 18), (cx + 48, cy - 12), (cx + 36, cy - 8)], closed=True, fc=OCHRE, ec="none",
                     zorder=5))
ax.add_patch(Polygon([(cx - 32, cy + 8), (cx - 46, cy - 6), (cx - 46, cy + 20)], closed=True, fc="none", ec=OCHRE,
                     lw=5, joinstyle="round", zorder=4))

# ---- head (a unit with its activation in red) and the prediction
c.node((XH, YC), 62, icon="sigmoid", icon_color=ACT)
c.text(XO + 10, YC, r"$\mathrm{cat}$", fs=36)
c.save("s1-feature-hierarchy", OUT)
print("wrote", OUT)
