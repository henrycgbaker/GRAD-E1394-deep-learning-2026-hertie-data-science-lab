"""d2-s6-heads: from vectors to an answer. One body output X_N (n x d, one contextual row per token), three small heads
(echo of Day 1's "big body, small head", s2-three-heads):
  classify   the [CLS] row (1 x d) x W (d x C) = 3 scores -> softmax -> class probabilities
  tag        every row (n x d) x W (d x T) = n x T scores -> one tag per token (the largest score)
  next token the last row (1 x d) x W_U (d x |V|) -> softmax over the whole vocabulary
Numbers: the class scores are the worked example in the S6 text (logits -1.2, 0.3, 2.1, softmax computed here);
the tags are the parts of speech of the sentence; the next-token probabilities are GPT-2 small's own for
"the court overturned the ban" (top 5 of 50,257, computed once with transformers and copied here).
X_N and the weight matrices are drawn as shaded glyphs (shape, not values). Frames -1..-4: X_N | + classify | + tag |
+ next token. Colours: data grey, head weights ochre (as W_hy, the output weights, in S5).
C3 style (c3_style.block): square cells, light shading, data grey, head weights ochre; the worked class scores keep
their numbers; dimensions symbolic only; more room round x and =."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_HEAD, LIGHT_FILL, tint, W, T, rbox, arr, cells,
                          outline, snap, write_gif, softmax, rows1, num)
from c3_style import block, ACT as C_ACT
from c3_2b import SUF, LIFT, pglow

TOK = ["[CLS]", "the", "court", "overturned", "the", "ban"]
n, d = 6, 8
rng = np.random.default_rng(3)
XN = rng.uniform(-1, 1, (n, d))
CLASSES = ["law", "economy", "health"]
LOGITS = np.array([2.1, 0.3, -1.2])
PCLS = rows1(softmax(LOGITS[None]))[0]
TAGS = ["", "DET", "NOUN", "VERB", "DET", "NOUN"]
NEXT = [("on", .258), (",", .196), (".", .135), ("and", .074), ("in", .054)]
S = 26
GREY = lambda i, j, v: "#%02x%02x%02x" % ((int(232 - 60 * abs(v)),) * 3)          # noqa: E731
OCH = lambda i, j, v: tint(C_HEAD, .2 + .55 * abs(v))                             # noqa: E731
CW, CH = 2700, 1280
XX, YX = 470, 610 - n * 48 / 2
SX = 48
YH = [290, 670, 1050]


def tok(w):
    return W(w.replace("[", "{[}").replace("]", "{]}")) if w.startswith("[") else rf"$\mathit{{{w}}}$"


def mat(c, x, y, rows, cols, weight=None, vals=None, s=S, scale=None):
    v = vals if vals is not None else rng_glyph(rows, cols)
    block(c, x, y, v, weight=weight, S=s, scale=scale)


_G = {}


def rng_glyph(r, k):
    if (r, k) not in _G:
        _G[(r, k)] = np.random.default_rng(r * 100 + k).uniform(-1, 1, (r, k))
    return _G[(r, k)]


def shape(c, x, y, s):
    c.text(x, y, s, fs=20, color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    # body and X_N
    rbox(c, 130, 610, 200, 300, ec="#9a9a9a", fc="#f6f6f6", lw=3, r=16)
    c.text(130, 575, W("body"), fs=24, color=DARK)
    c.text(130, 625, r"$N$" + W(" blocks"), fs=21, color=MUTED)
    arr(c, (235, 610), (290, 610), color="#7a7a7a", lw=3, head=22)
    block(c, XX, YX, XN, S=SX)
    for i, w in enumerate(TOK):
        c.text(XX - 14, YX + (i + .5) * 48, tok(w), fs=21, ha="right")
    c.text(XX + d * SX / 2, YX - 34, r"$X_N$", fs=26)
    shape(c, XX + d * SX / 2, YX + n * 48 + 32, r"$n \times d$")
    xin = 1000
    titles = [("classify", "encoder, the [CLS] row"), ("tag each token", "encoder, every row"),
              ("next token", "decoder, the last row")]
    rows_used = [[0], list(range(n)), [n - 1]]
    for h in range(min(k, 3)):
        y = YH[h]
        c.text(xin - 30, y - 150, W(titles[h][0], bf=True) + r"$\ \ $" + W(titles[h][1]), fs=22, ha="left")
        if h == k - 1:
            for i in rows_used[h]:
                outline(c, XX, YX + i * 48, 1, d, SX, color=INK, lw=3 if h == 1 else 4, Sy=48)
        ysrc = YX + (np.mean(rows_used[h]) + .5) * 48
        arr(c, (XX + d * SX + 12, ysrc), (xin - 16, y), color="#8a8a8a", lw=2.6, head=20)
        r = len(rows_used[h])
        mat(c, xin, y - r * S / 2, r, d, vals=XN[rows_used[h]], scale=float(np.abs(XN).max()))
        shape(c, xin + d * S / 2, y + r * S / 2 + 26, r"$1 \times d$" if r == 1 else r"$n \times d$")
        c.text(xin + d * S + 45, y, r"$\times$", fs=26, color=DARK)
        xw = xin + d * S + 90
        if h < 2:
            kcols = 3 if h == 0 else 4
            mat(c, xw, y - d * S / 2, d, kcols, weight=C_HEAD)
            c.text(xw + kcols * S / 2, y + d * S / 2 + 28, r"$W\ \ d \times C$" if h == 0 else r"$W\ \ d \times T$",
                   fs=20, color=C_HEAD)
            xo = xw + kcols * S + 95
        else:
            kcols = 24
            mat(c, xw, y - d * S / 2, d, kcols, weight=C_HEAD)
            c.text(xw + kcols * S + 30, y, r"$\cdots$", fs=26, color=C_HEAD)
            c.text(xw + kcols * S / 2, y + d * S / 2 + 28, r"$W_U\ \ d \times |\mathcal{V}|$",
                   fs=20, color=C_HEAD)
            xo = xw + kcols * S + 110
        if h == 0:                              # scores -> softmax -> probabilities
            c.text(xo - 48, y, r"$=$", fs=26, color=DARK)
            pglow(c, xo, y - 42, 3 * 84, 84, C_HEAD)                 # 2b: class scores = row x W (product of a head weight)
            block(c, xo, y - 42, LOGITS[None], S=84)
            for j, v in enumerate(LOGITS):
                c.text(xo + (j + .5) * 84, y, num(v, 1), fs=20, z=8)
            shape(c, xo + 126, y + 70 + LIFT // 2, r"$1 \times C$" + W(" scores"))
            arr(c, (xo + 272 + LIFT // 2, y), (xo + 392 + LIFT // 2, y), color=C_ACT, lw=3, head=22)      # an activation: red (C3)
            c.text(xo + 332 + LIFT // 2, y - 34, W("softmax"), fs=20, color=C_ACT)
            xb = xo + 610 + LIFT // 2
            for j, (lab, p) in enumerate(zip(CLASSES, PCLS)):
                yy = y - 60 + 60 * j
                c.text(xb - 16, yy, W(lab), fs=22, ha="right")
                c.ax.add_patch(Rectangle((xb, yy - 18), 360 * p, 36, fc=tint(C_HEAD, .75), ec="none", zorder=3))
                c.text(xb + 360 * p + 12, yy, num(p, 2), fs=20, color=DARK, ha="left")
        elif h == 1:                            # scores -> one tag per token
            c.text(xo - 48, y, r"$=$", fs=26, color=DARK)
            pglow(c, xo, y - n * S / 2, 4 * S, n * S, C_HEAD)        # 2b: tag scores = X_N W
            mat(c, xo, y - n * S / 2, n, 4)
            shape(c, xo + 2 * S, y + n * S / 2 + 26 + LIFT // 2, r"$n \times T$")
            arr(c, (xo + 4 * S + 20, y), (xo + 4 * S + 110, y), color="#7a7a7a", lw=2.6, head=20)
            c.text(xo + 4 * S + 65, y - 30, W("largest"), fs=19, color=MUTED)
            xt = xo + 4 * S + 150
            for i, (w, t) in enumerate(zip(TOK, TAGS)):
                yy = y - (n - 1) * 42 / 2 + 42 * i
                c.text(xt, yy, tok(w), fs=20, ha="left", color=MUTED)
                c.text(xt + 220, yy, W(t) if t else r"$-$", fs=20, ha="left")
        else:                                   # next-token distribution, GPT-2's own
            xb = xo + 130
            for j, (lab, p) in enumerate(NEXT):
                yy = y - 100 + 50 * j
                c.text(xb - 16, yy, W(lab), fs=22, ha="right")
                c.ax.add_patch(Rectangle((xb, yy - 15), 300 * p / .26, 30, fc=tint(C_HEAD, .75), ec="none", zorder=3))
                c.text(xb + 300 * p / .26 + 12, yy, num(p, 2), fs=19, color=DARK, ha="left")
            c.text(xb + 120, y + 160, W("GPT-2 small, top 5 of 50,257"), fs=19, color=MUTED)
    return c

def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


draw = _crop(draw, 110)


if __name__ == "__main__":
    name = "d2-s6-heads" + SUF
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(4)]
    draw(3).save(name, OUT)
    write_gif(frames, [2400, 2800, 2800, 5000], f"{name}.gif")
    print(name, "class probabilities", PCLS)
