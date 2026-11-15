"""Shared drawing code for the five small 'how to go deeper' architecture figures
(s4-arch-lenet, s4-arch-alexnet, s4-arch-vgg, s4-arch-resnet, s4-arch-vit).
Colour = layer type: conv BLUE, pool TEAL, dense PLUM, input grey; skip TERRA; tokens OCHRE.
Block height ~ spatial size, block depth ~ number of channels (both compressed)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import (Canvas, slab, rect, box, harrow, tint, BLUE, TEAL, PLUM, OCHRE, TERRA, MUTED,
                        EDGE, ARROW, ARROW_DARK, RED, OUT)

GREYC = "#8a8f96"
CW, CH = 1300, 520
YM = 250                      # vertical centre line


def legend(c, items, y=470):
    x = 70
    for col, s in items:
        rect(c, x, y - 18, 36, 36, fc=tint(col, 0.35), ec=col, lw=2.6)
        c.text(x + 52, y, rf"$\mathrm{{{s}}}$", fs=24, color=MUTED, ha="left")
        x += 52 + 30 * len(s) * 0.62 + 70


def chain(stem, layers):
    """layers: list of (kind, spatial, channels); kind in input/conv/pool/dense."""
    c = Canvas(CW, CH)
    col = {"input": GREYC, "conv": BLUE, "pool": TEAL, "dense": PLUM}
    blocks = []
    for kind, sp, ch in layers:
        if kind == "dense":
            h, w, d = 30 + 26 * np.log2(ch), 22, 0
        else:
            h = 50 + 26 * np.log2(sp)
            w = 6 + 3.2 * np.sqrt(ch)
            d = 0.28 * h
        blocks.append((kind, h, w, d))
    gap = 46
    total = sum(w + d for _, h, w, d in blocks) + gap * (len(blocks) - 1)
    sc = min(1.0, (CW - 140) / total)              # squeeze horizontally if it does not fit
    blocks = [(k, h, w * sc, d * sc) for k, h, w, d in blocks]
    gap *= sc
    total *= sc
    x = (CW - total) / 2
    prev = None
    for kind, h, w, d in blocks:
        y = YM - h / 2 + d / 2
        if prev is not None:
            harrow(c, (prev + 6, YM), (x - 6, YM), color=ARROW_DARK, lw=2.6, head=18)
        cc = col[kind]
        if d > 0:
            slab(c, x, y, w, h, d, fc=tint(cc, 0.3), ec=cc, lw=2.4)
        else:
            rect(c, x, YM - h / 2, w, h, fc=tint(cc, 0.3), ec=cc, lw=2.4)
        prev = x + w + d
        x = prev + gap
    legend(c, [(BLUE, "conv"), (TEAL, "pool"), (PLUM, "dense")])
    c.save(stem, OUT)


def lenet():
    chain("s4-arch-lenet", [("input", 32, 1), ("conv", 28, 6), ("pool", 14, 6), ("conv", 10, 16),
                            ("pool", 5, 16), ("dense", 0, 120), ("dense", 0, 84), ("dense", 0, 10)])


def alexnet():
    chain("s4-arch-alexnet", [("input", 227, 3), ("conv", 55, 96), ("pool", 27, 96), ("conv", 27, 256),
                              ("pool", 13, 256), ("conv", 13, 384), ("conv", 13, 384), ("conv", 13, 256),
                              ("pool", 6, 256), ("dense", 0, 4096), ("dense", 0, 4096), ("dense", 0, 1000)])


def vgg():
    """VGG-16: five blocks of [3x3 conv] x n then 2x2 pool; maps halve, channels double."""
    c = Canvas(CW, CH)
    spec = [(2, 224, 64), (2, 112, 128), (3, 56, 256), (3, 28, 512), (3, 14, 512)]
    items = []
    for n, sp, ch in spec:
        items += [("conv", sp, ch)] * n + [("pool", sp // 2, ch)]
    items += [("dense", 0, 4096)] * 2 + [("dense", 0, 1000)]
    gap, inner = 26, 7
    widths = []
    for kind, sp, ch in items:
        widths.append(16 if kind == "dense" else 6 + 0.75 * np.sqrt(ch))
    x = (CW - sum(widths) - inner * len(items) - gap * 6) / 2
    for k, ((kind, sp, ch), w) in enumerate(zip(items, widths)):
        h = (30 + 26 * np.log2(ch)) if kind == "dense" else 40 + 34 * np.log2(sp)
        cc = {"conv": BLUE, "pool": TEAL, "dense": PLUM}[kind]
        rect(c, x, YM - h / 2, w, h, fc=tint(cc, 0.3), ec=cc, lw=2.2)
        x += w + inner
        if kind == "pool" or (kind == "dense" and k == len(items) - 4):
            x += gap
    legend(c, [(BLUE, r"3\times3\ conv"), (TEAL, "pool"), (PLUM, "dense")])
    c.save("s4-arch-vgg", OUT)


def resnet():
    c = Canvas(CW, CH)
    y, H, W = YM + 30, 120, 230
    xs = [330, 680]
    harrow(c, (110, y), (xs[0] - 8, y), color=ARROW_DARK, lw=3.2, head=24)
    for x in xs:
        box(c, x, y - H / 2, W, H, fc=tint(BLUE, 0.3), ec=BLUE, lw=3.2)
        c.text(x + W / 2, y, r"$\mathrm{conv}$", fs=32, z=9)
    harrow(c, (xs[0] + W + 8, y), (xs[1] - 8, y), color=ARROW_DARK, lw=3.2, head=24)
    xp = 1060
    harrow(c, (xs[1] + W + 8, y), (xp - 46, y), color=TEAL, lw=4.2, head=28)
    c.node((xp, y), 40, label=r"$+$", fs=32, lw=4)
    harrow(c, (xp + 46, y), (1230, y), color=ARROW_DARK, lw=3.2, head=24)
    YS = y - 150                                   # identity skip over the top
    c.ax.plot([230, 230, xp], [y, YS, YS], color=TERRA, lw=4.6, zorder=2, solid_joinstyle="round")
    harrow(c, (xp, YS), (xp, y - 44), color=TERRA, lw=4.6, head=30, z=2)
    c.text(150, y - 40, r"$x$", fs=34)
    c.text((xs[0] + xs[1] + W) / 2, y + H / 2 + 50, r"$F(x)$", fs=32, color=TEAL)
    c.text(645, y - 190, r"$x$", fs=32, color=TERRA)
    c.text(1150, y + 60, r"$x + F(x)$", fs=26)
    c.save("s4-arch-resnet", OUT)


def vit():
    c = Canvas(CW, CH)
    # a 2 x 2-patch image
    P, x0, y0 = 70, 70, 125 - 74
    pc = [[tint(BLUE, 0.35), tint(TERRA, 0.45)], [tint(SAGE_, 0.6), tint(OCHRE, 0.6)]]
    for i in range(2):
        for j in range(2):
            rect(c, x0 + j * (P + 8), y0 + i * (P + 8), P, P, fc=pc[i][j], ec="white", lw=0)
    harrow(c, (x0 + 2 * P + 30, 125), (385, 125), color=ARROW_DARK, lw=3.2, head=24)
    # tokens: [CLS] + one per patch
    tx = [450 + k * 160 for k in range(5)]
    TY, TW, TH = 70, 90, 110
    for k, x in enumerate(tx):
        if k == 0:
            box(c, x - TW / 2, TY, TW, TH, fc=tint(PLUM, 0.3), ec=PLUM, lw=3.2)
        else:
            box(c, x - TW / 2, TY, TW, TH, fc=pc[(k - 1) // 2][(k - 1) % 2], ec=EDGE, lw=2.6)
        c.ax.plot([x, x], [TY + TH, 290], color=ARROW_DARK, lw=2.4, zorder=1)
    # encoder with all-to-all attention
    box(c, 400, 290, 740, 150, fc=tint(TEAL, 0.12), ec=TEAL, lw=3.6)
    for a in tx:
        for b in tx:
            c.ax.plot([a, b], [315, 415], color=TEAL, lw=1.4, alpha=0.7, zorder=3)
    for x in tx:
        c.ax.plot([x, x], [315, 415], "o", ms=7, color=TEAL, zorder=4)
    legend(c, [(PLUM, r"[CLS]\ token"), (TEAL, "attention")])
    c.save("s4-arch-vit", OUT)


from s34_common import SAGE as SAGE_  # noqa: E402
