"""S8 E.3 "Images become tokens too": a second input lane into the d2-s6 pipeline.

Image lane (top): the Day 1 EuroSAT tile (s4-eurosat-highway-1.jpg, top-left 63 x 63 px, cut into 3 x 3 patches as
in s4-vit-v2) -> a vision encoder (a ViT, S7) gives one vector per patch -> a learned linear map W turns each into
a vector of the LLM's width d -> the 9 image tokens enter X as rows in front of the text tokens.
Text lane (bottom): the d2-s6-pipeline grammar (text -> tokens -> X -> blocks x N -> head), with the question
"What land use is shown?"; the same decoder then writes the answer, "A highway through fields." (illustrative).
Colours as in d2-s6: position terracotta, attention plum, feed-forward (FFN, the MLP) sage, head ochre; the image
tokens' labels teal. Data (the patch vectors, the image tokens, X) is greyscale and P terracotta, drawn with c3_style.block (C3); the learned W keeps blue. The block's MLP is labelled FFN, the term used inside a transformer block.
Real systems (e.g. LLaVA, Liu et al. 2023: a CLIP ViT vision encoder and a projection into the language model) cut
an image into hundreds of patches; no token count is printed here because none was verified from a primary source.
X's cell shades are seeded random numbers (illustrative, not values).

Frames: 1 the tile cut into patches; 2 the vision encoder: one vector per patch; 3 the projection to width d;
4 the image tokens spliced into X before the text; the decoder writes the answer.
Outputs d2-s8-image-tokens-1..4.png, .gif, .png/.svg (= frame 4)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, LIGHT, LIGHT_FILL, C_E, C_P, C_ATT, C_MLP, C_HEAD, TEAL, tint, W,
                          rbox, arr, line, plus, cells)
from d2_s8_figtools import render_trim
from c3_style import block
from c3_2b import SUF, pglow, ncol

NAME = "d2-s8-image-tokens" + SUF
TILE = np.array(Image.open(os.path.join(OUT, "s4-eurosat-highway-1.jpg")).convert("RGB"))[:63, :63]
TEXT = ["What", "land", "use", "is", "shown", "?"]
rng = np.random.default_rng(6)
XT = rng.uniform(0.15, 0.85, (6, 6))
XI = rng.uniform(0.15, 0.85, (9, 6))
VI = rng.uniform(0.15, 0.85, (9, 4))
PV = rng.normal(0, 1, (4, 6))                # P's cell shades (learned, illustrative)
CW, CH = 3060, 1300
YC = 860                                     # the text lane
YI = 250                                     # the image lane
S_X = 24                                     # X row height
XX0, XY0 = 960, YC - 7.5 * S_X               # X's old slot: 15 rows (9 image + 6 text), 240 wide
XC0 = XX0 + 120 - 3 * S_X                    # X's cells are square (S_X), centred in that slot
STEPS = ["cut into patches", "vision encoder", "project to width d", "splice into X"]


def patch(c, r, q, x0, y0, S):
    c.ax.imshow(TILE[21 * r:21 * (r + 1), 21 * q:21 * (q + 1)], extent=(x0, x0 + S, y0 + S, y0), origin="upper",
                interpolation="nearest", zorder=4)
    c.ax.add_patch(Rectangle((x0, y0), S, S, fc="none", ec=INK, lw=2.0, zorder=5))


def grey(v):
    """Data is greyscale: v in [0.15, 0.85] (illustrative) -> signed 2v - 1; 0 mid grey, negative lighter,
    positive darker."""
    g = 0.55 - 0.40 * float(np.clip(2 * v - 1, -1, 1))
    return (g, g, g)


def vec(c, x, y, vals, col=None, S=22, vertical=True):
    """One data vector in the C3 style (c3_style.block): greyscale, square cells, values v -> signed 2v - 1."""
    v = 2 * np.asarray(vals) - 1
    block(c, x, y, v[:, None] if vertical else v[None], S=S, scale=1.0)


def text_lane(c, on, splice):
    g = (lambda col: col) if on else (lambda col: LIGHT)               # noqa: E731
    ink = INK if on else LIGHT
    lab = MUTED if on else LIGHT
    # text box
    rbox(c, 190, YC, 320, 200, ec=g(INK), lw=4.0)
    c.text(190, YC - 28, W("What land use"), fs=22, color=ink)
    c.text(190, YC + 24, W("is shown?"), fs=22, color=ink)
    c.text(190, YC - 150, W("text"), fs=26, color=lab)
    arr(c, (360, YC), (560, YC), color=g("#4a4a4a"), lw=4, head=28)
    c.text(460, YC - 36, W("tokenise"), fs=22, color=lab)
    for k, t in enumerate(TEXT):
        y = XY0 + (9 + k + 0.5) * S_X + (k - 2.5) * 6
        rbox(c, 660, YC - 2.5 * 52 + 52 * k, 150, 44, W(t) if t != "?" else r"$?$", ec=g("#9a9a9a"),
             fc="#f1f1f1" if on else LIGHT_FILL, lw=2.4, fs=22, r=8, color=ink)
    c.text(660, YC - 210, W("tokens"), fs=26, color=lab)
    arr(c, (750, YC), (XC0 - 12, YC), color=g("#4a4a4a"), lw=4, head=28)
    c.text(850, YC - 36, W("embed"), fs=22, color=lab)
    # X: 9 image slots on top, 6 text rows below (C3: data, greyscale)
    if on and splice:
        block(c, XC0, XY0, 2 * np.vstack([XI, XT]) - 1, S=S_X, scale=1.0)
    elif on:
        block(c, XC0, XY0, np.zeros((9, 6)), S=S_X, show=False)
        block(c, XC0, XY0 + 9 * S_X, 2 * XT - 1, S=S_X, scale=1.0)
    else:
        for i in range(9):
            for j in range(6):
                c.ax.add_patch(Rectangle((XC0 + j * S_X, XY0 + i * S_X), S_X, S_X, fc="#fbfbfb", ec="#dddddd",
                                         lw=1.4, zorder=3, ls=(0, (3, 3))))
        for i in range(6):
            for j in range(6):
                c.ax.add_patch(Rectangle((XC0 + j * S_X, XY0 + (9 + i) * S_X), S_X, S_X, fc=LIGHT_FILL, ec="white",
                                         lw=1.4, zorder=3))
        c.ax.add_patch(Rectangle((XC0, XY0), 6 * S_X, 15 * S_X, fc="none", ec=LIGHT, lw=3.2, zorder=5))
    c.text(XX0 + 70, XY0 + 15 * S_X + 40, W("vectors") + r"$\ X$", fs=26, color=lab)
    if splice:
        xbk = XC0 + 6 * S_X + 12                     # a teal bracket marks the 9 image rows (the cells are grey)
        c.ax.plot([xbk - 6, xbk, xbk, xbk - 6], [XY0 + 2, XY0 + 2, XY0 + 9 * S_X - 2, XY0 + 9 * S_X - 2],
                  color=TEAL, lw=3, zorder=5, solid_joinstyle="miter")
        c.text(xbk + 14, XY0 + 2.5 * S_X, W("image"), fs=22, color=TEAL, ha="left")
        c.text(xbk + 14, XY0 + 2.5 * S_X + 34, W("tokens"), fs=22, color=TEAL, ha="left")
    # + P, blocks, head
    xp = XX0 + 240 + 80
    line(c, (XC0 + 6 * S_X + 6, YC), (xp - 30, YC), color=g("#4a4a4a"), lw=4)
    plus(c, xp, YC, r=30, color=ink, lw=3.6)
    if on:                                       # P: learned, so it keeps its terracotta (C3 weight block)
        block(c, xp - 3 * 26, YC + 120, np.tanh(PV), weight=C_P, S=26)
    else:
        cells(c, xp - 3 * 26, YC + 120, (4, 6), 26, LIGHT_FILL, ec="white", lw=2)
    arr(c, (xp, YC + 114), (xp, YC + 34), color=g(C_P), lw=3.6, head=24)
    c.text(xp + 3 * 26 + 18, YC + 172, r"$P$", fs=28, color=ink, ha="left")
    xb0, xb1 = 1470, 2010
    arr(c, (xp + 32, YC), (xb0 - 6, YC), color=g("#4a4a4a"), lw=4, head=28)
    bw, bh = xb1 - xb0, 290
    for k in (2, 1):
        rbox(c, xb0 + bw / 2 + 22 * k, YC - 22 * k, bw, bh, ec=g("#9a9a9a"), fc="white", lw=3.0, r=20, z=1 + (2 - k))
    rbox(c, xb0 + bw / 2, YC, bw, bh, ec=g("#4a4a4a"), fc="white", lw=3.6, r=20, z=3)
    for cx, wbox, nm, col in ((xb0 + 150, 230, "attention", C_ATT), (xb0 + 400, 180, "FFN", C_MLP)):
        rbox(c, cx, YC - 20, wbox, 110, W(nm), ec=g(col), fc=tint(col, 0.16) if on else LIGHT_FILL, lw=3.6, fs=24,
             r=14, color=ink, z=6)
    c.text(xb0 + bw / 2, YC + bh / 2 + 48, r"$\times N$", fs=32, color=ink)
    c.text(xb0 + bw / 2 + 22, YC - 210, W("the same decoder"), fs=26, color=lab)
    arr(c, (xb1 + 50, YC), (xb1 + 150, YC), color=g("#4a4a4a"), lw=4, head=28)
    xh = xb1 + 255
    rbox(c, xh, YC, 200, 150, ec=g(C_HEAD), fc=tint(C_HEAD, 0.16) if on else LIGHT_FILL, lw=3.8, r=16)
    c.text(xh, YC - 26, W("linear"), fs=24, color=ink)
    c.text(xh, YC + 26, W("softmax"), fs=24, color=ink)
    c.text(xh, YC - 210, W("head"), fs=26, color=lab)
    arr(c, (xh + 110, YC), (xh + 200, YC), color=g("#4a4a4a"), lw=4, head=28)
    if splice:
        rbox(c, xh + 290, YC, 120, 60, W("A"), ec=C_HEAD, fc=tint(C_HEAD, 0.3), lw=3.2, fs=26, r=10)
        c.text(xh + 290, YC - 210, W("next token"), fs=26, color=MUTED)
        c.text(xh - 110, YC + 200, W("writes: A highway through fields."), fs=26, color=INK, ha="left")


def image_lane(c, f):
    # the tile, cut 3 x 3
    T, tx, ty = 270, 60, YI - 135
    c.ax.imshow(TILE, extent=(tx, tx + T, ty + T, ty), origin="upper", interpolation="nearest", zorder=2)
    for k in (1, 2):
        c.ax.plot([tx + k * T / 3] * 2, [ty, ty + T], color="white", lw=4, zorder=6)
        c.ax.plot([tx, tx + T], [ty + k * T / 3] * 2, color="white", lw=4, zorder=6)
    c.ax.add_patch(Rectangle((tx, ty), T, T, fc="none", ec=INK, lw=3, zorder=7))
    c.text(tx + T / 2, ty + T + 36, W("the Day 1 tile"), fs=22, color=MUTED)
    arr(c, (tx + T + 16, YI), (430, YI), color="#4a4a4a", lw=4, head=26)
    xs = [450 + 74 * k for k in range(9)]
    for k, x in enumerate(xs):
        patch(c, *divmod(k, 3), x, YI - 32, 64)
    c.text((xs[0] + xs[-1]) / 2 + 32, YI - 70, W("9 patches, in reading order"), fs=22, color=MUTED)
    if f >= 2:
        arr(c, (xs[-1] + 76, YI), (1150, YI), color="#4a4a4a", lw=4, head=26)
        rbox(c, 1320, YI, 320, 170, ec=TEAL, fc=tint(TEAL, 0.12), lw=4, r=18)
        c.text(1320, YI - 25, W("vision encoder"), fs=24)
        c.text(1320, YI + 28, W("a ViT (S7)"), fs=22, color=MUTED)
        arr(c, (1488, YI), (1560, YI), color="#4a4a4a", lw=4, head=26)
        block(c, 1575, YI - 52, (2 * VI - 1).T, S=26, scale=1.0)       # one column per patch (C3, data)
        c.text(1575 + 126, YI + 92, W("one vector per patch"), fs=22, color=MUTED)
    if f >= 3:
        arr(c, (1840, YI), (1885, YI), color="#4a4a4a", lw=4, head=26)
        rbox(c, 2010, YI, 230, 130, ec=C_E, fc=tint(C_E, 0.15), lw=4, r=16)
        c.text(2010, YI - 22, W("linear") + r"$\ W$", fs=24)
        c.text(2010, YI + 26, W("to width") + r"$\ d$", fs=21, color=MUTED)
        arr(c, (2128, YI), (2180, YI), color="#4a4a4a", lw=4, head=26)
        pglow(c, 2190, YI - 78, 9 * 26, 6 * 26, C_E)                    # 2b: the image tokens are the product of the projection W
        block(c, 2190, YI - 78, (2 * XI - 1).T, S=26, scale=1.0)       # one column per image token
        c.text(2190 + 126, YI + 112 + (10 if SUF else 0), W("9 image tokens, width") + r"$\ d$", fs=22, color=ncol(C_E, TEAL))
    if f >= 4:                                       # into X, in front of the text rows
        xe = 2190 + 126
        c.ax.plot([xe, xe, XX0 + 120], [YI + 175, 500, 500], color=TEAL, lw=4, zorder=2, solid_joinstyle="miter")
        arr(c, (XX0 + 120, 498), (XX0 + 120, XY0 - 10), color=TEAL, lw=4, head=28)
        c.text(1500, 470, W("spliced in before the question"), fs=23, color=TEAL)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    image_lane(c, f)
    text_lane(c, on=f >= 4, splice=f >= 4)
    # no step strip: the slide carries the steps
    return c


if __name__ == "__main__":
    render_trim(NAME, draw, [1, 2, 3, 4], [2600, 2600, 2600, 5000])
