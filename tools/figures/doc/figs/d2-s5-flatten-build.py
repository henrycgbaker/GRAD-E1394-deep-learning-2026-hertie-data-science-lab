"""d2-s5-flatten-build: Problem #1 of S5 as a click-through build (replaces the single-frame
d2-s5-flatten-sequence-dims-1 on the slide 'Can you even feed a sentence to an MLP?').
'the court overturned the ban', d = 10 (cells shaded, no numbers), and a dense layer of H = 3 hidden units (labelled
symbolically, 'H hidden units').
  -1  X (T x d, square cells; name on top, dims below) and three hidden units, not yet connected; one large muted
      ??? centred in the open space between them (the slide asks how to feed X in)
  -2  + flatten: X read row by row into one row x of T*d numbers, in T blocks (one per position)
  -3  + the first unit connects: one weight per number, T*d weights
  -4  + all three connect: W is (T*d) x H, so the weight count grows with T (Problem #2)
  -5  a sixth token: x has 6 blocks, the sixth has no weights (ringed red): a shape error
  -grow  Problem #2 (b): the same sixth token, but now given its own block of weights (red, d x H new ones):
         the fix for the shape error makes the model grow with T
  -court  Problem #1: positions on top (the weights wire into them), 'the court overturned the ban' and
          'today the high court ruled' below; only position 4 highlighted (its wires blue, the rest light grey):
          block 4 meets 'the' in one sentence and 'court' in the other
  -court-1unit  the same with one hidden unit (the single-unit view the slide clicks through to)
d2-s5-flatten-build.gif plays 1-4 (the setup slide's clicks); -4-nox, -ring-nox and -grow drop X (already
flattened on the setup slide) for the problem slides (-5-nox: the ring still, for the reminder) and, like -court, put the positions on top (the weights wire
into them) with the sentence below; d2-s5-flatten-build-ring.gif fades the red ring in and out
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
# problem figures (nox, court): a 'position' strip on top that the weights wire into, the sentence(s) below it
YP, PH = 500, 34                          # position strip top, height
YX2, YTOK2 = 590, 650                     # the sentence row under the strip, its words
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


def xrow(c, words, y=YX, ytok=YTOK, pos=True):
    for t, w in enumerate(words):
        for j, v in enumerate(EMB[w]):
            c.ax.add_patch(Rectangle((bx(t) + j * S, y), S, S, fc=grey(v), ec="#8a8a8a", lw=1.1, zorder=3))
        c.ax.add_patch(Rectangle((bx(t), y), D * S, S, fc="none", ec=INK, lw=1.8, zorder=4))
        c.text(bx(t) + D * S / 2, ytok, rf"$\mathrm{{{w}}}$", fs=19, color=INK)
        if pos:
            c.text(bx(t) + D * S / 2, YPOS, rf"${t + 1}$", fs=17, color=MUTED)
    if pos:
        c.text(XB - 24, YPOS, r"$\mathrm{position}$", fs=17, ha="right", color=MUTED)


def posstrip(c, n, hi=None):
    """the positions, on top: one box per position (what the weights belong to); hi = one to outline in blue"""
    for t in range(n):
        c.ax.add_patch(Rectangle((bx(t), YP), D * S, PH, fc="#f1f1f1", ec=INK, lw=1.6, zorder=4))
        c.text(bx(t) + D * S / 2, YP + PH / 2, rf"${t + 1}$", fs=19, color=INK)
    if hi is not None:
        c.ax.add_patch(Rectangle((bx(hi) - 5, YP - 5), D * S + 10, PH + 10, fc="none", ec=BLUE, lw=4, zorder=5))
    c.text(XB - 24, YP + PH / 2, r"$\mathrm{position}$", fs=18, ha="right", color=INK)


def wires(c, u, n_blocks=5, strong=True, only=None, col=None, y=YX):
    ux = UXS[u]
    for t in (range(n_blocks) if only is None else only):
        for j in range(D):
            p = np.array([bx(t) + (j + 0.5) * S, y])
            q = np.array([ux, UY])
            q = q + (p - q) / np.linalg.norm(p - q) * (UR + 4)
            c.ax.plot([p[0], q[0]], [p[1], q[1]], color=col if col else (BLUE if strong else "#cfcfcf"),
                      lw=1.1 if strong else 0.9, zorder=1, solid_capstyle="round")


def units(c, n=H):
    us = UXS if n == H else [UXS[1]]
    for ux in us:
        c.node((ux, UY), UR, icon="sigmoid", icon_color=ACT)
    lab = r"$H\ \mathrm{hidden\ units}$" if n == H else r"$\mathrm{one\ hidden\ unit}$"   # symbolic: no '= 3'
    c.text(us[-1] + UR + 30, UY - 16, lab, fs=20, ha="left", color=INK)
    return us


def draw(k, ring=None, nox=False):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    if not nox:                                        # nox: the problem slides, where X was already flattened
        matrix(c)
    units(c)
    words = SENT6 if k in (5, 6) else SENT
    yw = YP if nox else YX                             # where the wires land: the positions (nox) or the row x
    yx, ytok = (YX2, YTOK2) if nox else (YX, YTOK)
    if k == 1:                                         # the open question: how does X get into the units?
        c.text(UXS[1], YM + 2.5 * SX, r"$???$", fs=72,
               color=MUTED)                            # one large ???: under the middle unit, level with X
    if k >= 2 and not nox:
        c.ax.add_patch(FancyArrowPatch((XM + D * SX + 18, YX + S / 2), (XB - 18, YX + S / 2), arrowstyle="-|>",
                                       mutation_scale=24, lw=3.2, color="#808080", shrinkA=0, shrinkB=0, zorder=2))
        c.text((XM + D * SX + XB) / 2, YX - 28, r"$\mathrm{flatten}$", fs=20, color=INK)
    if k >= 2:
        if k < 5:
            c.text(XB + 5 * PITCH - GB + 24, yx + S / 2, r"$\mathbf{x}\ \ 1 \times T d$", fs=20, ha="left", color=INK)
        else:
            c.text(XB - 24, (yx + S / 2) if nox else ytok, r"$\mathbf{x}$", fs=20, ha="right", color=INK)
        if nox:
            posstrip(c, len(words))
        xrow(c, words, yx, ytok, pos=not nox)
    if k == 3:
        wires(c, 0, y=yw)
        c.text(UXS[0] - UR - 30, UY - 16, r"$T \cdot d\ \mathrm{weights}$", fs=20, ha="right", color=BLUE)
    if k >= 4:
        for u in range(H):
            wires(c, u, y=yw)
        c.text(UXS[-1] + UR + 30, UY + 30, r"$\mathbf{W}:\ (T \cdot d) \times H\ \mathrm{weights}$", fs=20,
               ha="left", color=BLUE)
    if k == 6:                                         # Problem #3: the fix grows the model
        for u in range(H):
            wires(c, u, only=(5,), col=RED, y=yw)
        c.text(bx(5) + D * S / 2, (ytok + 56) if nox else (YPOS + 46), r"$+\,d \cdot H\ \mathrm{new\ weights}$",
               fs=20, color=RED)
        # (the takeaway 'one more token, more weights: the model grows with T' goes in the doc's caption)
    if k == 5:
        x6 = bx(5)
        top = yw                                       # ring the sixth position (and its block of x, with nox)
        c.text(x6 + D * S / 2, top - 40, r"$\mathrm{no\ weights}$", fs=20, color=RED)
        a, g = ring if ring is not None else (1.0, 0)
        pad = 14 + g
        bot = (ytok + 22) if nox else (yx + S)          # with nox, the ring takes in the word too
        c.ax.add_patch(FancyBboxPatch((x6 - pad, top - pad), D * S + 2 * pad, bot - top + 2 * pad,
                                      boxstyle="round,pad=0,rounding_size=12", fc="none", ec=RED, lw=4, alpha=a,
                                      zorder=9))
        c.text(UXS[1], (ytok + 100) if nox else 800, r"$\mathrm{shape\ error:}\ 6d\ \mathrm{numbers\ in,\ weights\ for\ only}\ 5d$",
               fs=22, color=RED)
    return c


YB, YBTOK = 720, 780


def draw_court(n=H):
    """Problem #1: positions on top (the weights wire into them), the two sentences below; only position 4 is
    highlighted: block 4 meets 'the' in sentence 1 and 'court' in sentence 2"""
    HI = 3
    c = Canvas(CW, 900)
    c.fig.canvas.draw()
    us = units(c, n)
    c.ax.add_patch(Rectangle((bx(HI) - 12, YP - 14), D * S + 24, YBTOK + 26 - (YP - 14), fc=tint(BLUE, 0.10),
                             ec="none", zorder=0))     # position 4, as a band down through both sentences
    for u in (range(H) if n == H else [1]):
        wires(c, u, strong=False, only=[t for t in range(5) if t != HI], y=YP)
        wires(c, u, strong=True, only=(HI,), y=YP)
    c.text(us[-1] + UR + 30, UY + 30, (r"$\mathbf{W}:\ \mathrm{one\ block\ per\ position}$" if n == H else r"$\mathbf{w}:\ \mathrm{one\ block\ per\ position}$"), fs=20, ha="left",
           color=BLUE)
    posstrip(c, 5, hi=HI)
    xrow(c, SENT, YX2, YTOK2, pos=False)
    xrow(c, SENTB, YB, YBTOK, pos=False)
    for y in (YX2, YB):                               # the word at position 4, outlined in both
        c.ax.add_patch(Rectangle((bx(HI) - 5, y - 5), D * S + 10, S + 10, fc="none", ec=INK, lw=4, zorder=5))
    c.text(XB - 24, YX2 + S / 2, r"$\mathrm{sentence\ 1}$", fs=18, ha="right", color=MUTED)
    c.text(XB - 24, YB + S / 2, r"$\mathrm{sentence\ 2}$", fs=18, ha="right", color=MUTED)
    # (caption 'block 4 meets the here, court there' lives in the doc's [caption: ...], not in the figure)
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
    # the problem slides (#2, #3): no X, the row x only, the empty left margin cropped away
    def cropx(im):
        return im.crop((int(im.width * 600 / CW), 0, im.width, int(im.height * (YTOK2 + 140) / CH)))
    c = draw(4, nox=True)
    c.fig.savefig(f"{OUT}/{NAME}-4-nox.png", dpi=250, facecolor="white")
    cropx(Image.open(f"{OUT}/{NAME}-4-nox.png")).save(f"{OUT}/{NAME}-4-nox.png")
    rf = [cropx(small(draw(5, ring=(a, g), nox=True)))
          for a, g in [(0.0, 0)] + [(t, 12 * t) for t in np.linspace(0.15, 1, 7)] +
          [(1 - t, 12) for t in np.linspace(0, .85, 6)]]
    gif(rf, durs, f"{NAME}-ring-nox")
    c = draw(5, nox=True)                              # the still (full ring), for the reminder on 'Why this beats the MLP'
    c.fig.savefig(f"{OUT}/{NAME}-5-nox.png", dpi=250, facecolor="white")
    cropx(Image.open(f"{OUT}/{NAME}-5-nox.png")).save(f"{OUT}/{NAME}-5-nox.png")
    draw(6, nox=True).fig.savefig(f"{OUT}/{NAME}-grow.png", dpi=250, facecolor="white")
    cropx(Image.open(f"{OUT}/{NAME}-grow.png")).save(f"{OUT}/{NAME}-grow.png")
    from PIL import ImageChops
    for n, tag in ((H, "court"), (1, "court-1unit")):
        draw_court(n).fig.savefig(f"{OUT}/{NAME}-{tag}.png", dpi=250, facecolor="white")
        im = Image.open(f"{OUT}/{NAME}-{tag}.png").convert("RGB")      # trim the empty left margin (no X here)
        box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        pad = 60
        im.crop((max(box[0] - pad, 0), 0, min(box[2] + pad, im.width), im.height)).save(f"{OUT}/{NAME}-{tag}.png")
