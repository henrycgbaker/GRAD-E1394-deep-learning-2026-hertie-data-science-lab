"""d2-s5-flatten-build: Problem #1 of S5 as a click-through build (replaces the single-frame
d2-s5-flatten-sequence-dims-1 on the slide 'Can you even feed a sentence to an MLP?').
'the court overturned the ban', d = 10 (cells shaded, no numbers), and a dense layer of H = 3 hidden units.
  -1  X (T x d, square cells; name on top, dims below) and three hidden units, not yet connected
  -2  + flatten: X read row by row into one row x of T*d numbers, in T blocks (one per position)
  -3  + the first unit connects: one weight per number, T*d weights
  -4  + all three connect: W is (T*d) x H, so the weight count grows with T (Problem #2)
  -5  a sixth token: x has 6 blocks, the sixth has no weights (ringed red): a shape error
  -court  Problem #2 (a): 'court' at position 2 here and at position 4 in 'today the high court ruled' meets
          weight block 2 in one sentence and block 4 in the other (those wires dark, the rest faded): learned twice
d2-s5-flatten-build.gif plays 1-4 (the slide's clicks); d2-s5-flatten-build-ring.gif fades the red ring in and out
on frame 5 (the slide's next click). Colours: data grey, layer-1 weights blue, the unit's non-linearity red,
'wrong' red."""
import io
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, MUTED, INK, tint

NAME = "d2-s5-flatten-build"
SENT = ["the", "court", "overturned", "the", "ban"]
SENT6 = SENT + ["yesterday"]
SENTB = ["today", "the", "high", "court", "ruled"]
D, H = 10, 3
rng = np.random.default_rng(21)
EMB = {w: rng.uniform(-0.9, 0.9, D) for w in dict.fromkeys(SENT6)}
EMB.update({w: rng.uniform(-0.9, 0.9, D) for w in ("today", "high", "ruled")})
RED = "#b3302f"

CW, CH = 2440, 900
SX = 40                                   # X cells (square)
XM, YM = 250, 430                         # X top-left
S, GB = 23, 22                            # x-row cells, gap between blocks
XB = 820
PITCH = D * S + GB
YX, YTOK, YPOS = 560, 640, 680
UY, UR = 150, 50
UXS = [XB + (5 * PITCH - GB) / 2 + o for o in (-330, 0, 330)]


def grey(v):
    g = 0.95 - 0.55 * (v + 0.9) / 1.8
    return (g, g, g)


def bx(t):
    return XB + t * PITCH


def matrix(c):
    for i, w in enumerate(SENT):
        for j, v in enumerate(EMB[w]):
            c.ax.add_patch(Rectangle((XM + j * SX, YM + i * SX), SX, SX, fc=grey(v), ec="#8a8a8a", lw=1.2, zorder=3))
        c.text(XM - 14, YM + (i + 0.5) * SX, rf"$\mathrm{{{w}}}$", fs=20, ha="right", color=INK)
    c.ax.add_patch(Rectangle((XM, YM), D * SX, 5 * SX, fc="none", ec=INK, lw=2.8, zorder=4))
    c.text(XM + D * SX / 2, YM - 36, r"$\mathbf{X}$", fs=28, color=INK)
    c.text(XM + D * SX / 2, YM + 5 * SX + 34, r"$T \times d$", fs=20, color=MUTED)


def xrow(c, words):
    for t, w in enumerate(words):
        for j, v in enumerate(EMB[w]):
            c.ax.add_patch(Rectangle((bx(t) + j * S, YX), S, S, fc=grey(v), ec="#8a8a8a", lw=1.1, zorder=3))
        c.ax.add_patch(Rectangle((bx(t), YX), D * S, S, fc="none", ec=INK, lw=1.8, zorder=4))
        c.text(bx(t) + D * S / 2, YTOK, rf"$\mathrm{{{w}}}$", fs=19, color=INK)
        c.text(bx(t) + D * S / 2, YPOS, rf"${t + 1}$", fs=17, color=MUTED)
    c.text(XB - 24, YPOS, r"$\mathrm{position}$", fs=17, ha="right", color=MUTED)


def wires(c, u, n_blocks=5, strong=True, only=None):
    ux = UXS[u]
    for t in (range(n_blocks) if only is None else only):
        for j in range(D):
            p = np.array([bx(t) + (j + 0.5) * S, YX])
            q = np.array([ux, UY])
            q = q + (p - q) / np.linalg.norm(p - q) * (UR + 4)
            c.ax.plot([p[0], q[0]], [p[1], q[1]], color=BLUE if strong else tint(BLUE, 0.55),
                      lw=1.1 if strong else 0.9, zorder=1, solid_capstyle="round")


def units(c):
    for ux in UXS:
        c.node((ux, UY), UR, icon="sigmoid", icon_color=ACT)
    c.text(UXS[-1] + UR + 30, UY - 16, r"$H = 3\ \mathrm{hidden\ units}$", fs=20, ha="left", color=INK)


def draw(k, ring=None):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    matrix(c)
    units(c)
    words = SENT6 if k == 5 else SENT
    if k >= 2:
        c.ax.add_patch(FancyArrowPatch((XM + D * SX + 18, YX + S / 2), (XB - 18, YX + S / 2), arrowstyle="-|>",
                                       mutation_scale=24, lw=3.2, color="#808080", shrinkA=0, shrinkB=0, zorder=2))
        c.text((XM + D * SX + XB) / 2, YX - 28, r"$\mathrm{flatten}$", fs=20, color=INK)
        c.text(XB + 5 * PITCH - GB + 24, YX + S / 2, r"$\mathbf{x}\ \ 1 \times T d$", fs=20, ha="left",
               color=INK) if k < 5 else c.text(XB - 24, YTOK, r"$\mathbf{x}$", fs=20, ha="right", color=INK)
        xrow(c, words)
    if k == 3:
        wires(c, 0)
        c.text(UXS[0] - UR - 30, UY - 16, r"$T \cdot d\ \mathrm{weights}$", fs=20, ha="right", color=BLUE)
    if k >= 4:
        for u in range(H):
            wires(c, u)
        c.text(UXS[-1] + UR + 30, UY + 30, r"$\mathbf{W}:\ (T \cdot d) \times H\ \mathrm{weights}$", fs=20,
               ha="left", color=BLUE)
    if k == 5:
        x6 = bx(5)
        c.text(x6 + D * S / 2, YX - 40, r"$\mathrm{no\ weights}$", fs=20, color=RED)
        a, g = ring if ring is not None else (1.0, 0)
        pad = 14 + g
        c.ax.add_patch(FancyBboxPatch((x6 - pad, YX - pad), D * S + 2 * pad, S + 2 * pad,
                                      boxstyle="round,pad=0,rounding_size=12", fc="none", ec=RED, lw=4, alpha=a,
                                      zorder=9))
        c.text(UXS[1], 800, r"$\mathrm{shape\ error:}\ 6d\ \mathrm{numbers\ in,\ weights\ for\ only}\ 5d$",
               fs=22, color=RED)
    return c


YB, YBTOK = 780, 850


def draw_court():
    c = Canvas(CW, 1000)
    c.fig.canvas.draw()
    units(c)
    for t in (1, 3):                                  # the two positions, as bands through both sentences
        c.ax.add_patch(Rectangle((bx(t) - 12, YX - 14), D * S + 24, YBTOK + 26 - (YX - 14), fc=tint(BLUE, 0.10),
                                 ec="none", zorder=0))
    for u in range(H):
        wires(c, u, strong=False, only=(0, 2, 4))
        wires(c, u, strong=True, only=(1, 3))
    c.text(UXS[-1] + UR + 30, UY + 30, r"$\mathbf{W}:\ \mathrm{one\ block\ per\ position}$", fs=20, ha="left",
           color=BLUE)
    xrow(c, SENT)
    for t, w in enumerate(SENTB):                     # the second sentence, same columns
        for j, v in enumerate(EMB[w]):
            c.ax.add_patch(Rectangle((bx(t) + j * S, YB), S, S, fc=grey(v), ec="#8a8a8a", lw=1.1, zorder=3))
        c.ax.add_patch(Rectangle((bx(t), YB), D * S, S, fc="none", ec=INK, lw=1.8, zorder=4))
        c.text(bx(t) + D * S / 2, YBTOK, rf"$\mathrm{{{w}}}$", fs=19, color=INK)
    for t, y in ((1, YX), (3, YB)):                   # court, outlined in both
        c.ax.add_patch(Rectangle((bx(t) - 5, y - 5), D * S + 10, S + 10, fc="none", ec=INK, lw=4, zorder=5))
    c.text(XB - 24, YX + S / 2, r"$\mathrm{sentence\ 1}$", fs=18, ha="right", color=MUTED)
    c.text(XB - 24, YB + S / 2, r"$\mathrm{sentence\ 2}$", fs=18, ha="right", color=MUTED)
    c.text(UXS[1], 950, r"$\mathit{court}\ \mathrm{meets\ block\ 2\ here,\ block\ 4\ there:\ }"
                         r"\mathbf{the\ same\ word,\ learned\ twice}$", fs=22, color=INK)
    return c


def small(c, dpi=90):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def gif(frames, durs, name):
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{name}.gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)


if __name__ == "__main__":
    fr = []
    for k in range(1, 6):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        fr.append(small(c))
    draw(4).save(NAME, OUT)
    gif(fr[:4], [2600, 2600, 2600, 4000], NAME)
    rf = []
    durs = []
    for a, g in [(0.0, 0)] + [(t, 12 * t) for t in np.linspace(0.15, 1, 7)] + [(1 - t, 12) for t in np.linspace(0, .85, 6)]:
        rf.append(small(draw(5, ring=(a, g))))
        durs.append(110)
    durs[0] = 900
    durs[7] = 900
    gif(rf, durs, f"{NAME}-ring")
    draw_court().fig.savefig(f"{OUT}/{NAME}-court.png", dpi=250, facecolor="white")
    im = Image.open(f"{OUT}/{NAME}-court.png").convert("RGB")      # trim the empty left margin (no X here)
    from PIL import ImageChops
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    pad = 60
    im.crop((max(box[0] - pad, 0), 0, min(box[2] + pad, im.width), im.height)).save(f"{OUT}/{NAME}-court.png")
