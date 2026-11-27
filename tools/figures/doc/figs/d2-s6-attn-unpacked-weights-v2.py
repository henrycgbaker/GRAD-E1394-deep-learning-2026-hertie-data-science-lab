"""S7 (Henry, 2026-11-27): the 'weights' slide (scores -> / sqrt(d_k) -> softmax -> alpha), v2 of d2-s6-c-weights
(d2-s6-attn-unpacked.weights), in the visual language of the score figure v5 (d2-s6-attn-unpacked-score-v5):
generic indices (s_i, s_i / sqrt(d_k), alpha_i) with the worked instance named once as "i = it" (blue); every cell of
the score row labelled small "<word> x it" (word pale ochre, it blue) with a short pale arrow down into it; the
scaling sqrt(d_k) and the softmax written in the weights' purple (as in the doc's equations); an underbrace under
alpha_i: "weights of the query of token i (it) over every key: they sum to 1" (weights purple, query blue, key ochre).
Frames: 1 the scores; 2 + divided by sqrt(d_k); 3 + softmax into the weights, brace; 4 + (Henry) 'ban', the darkest weight, shaded and boxed
purple with a long thin dotted purple arrow from a small light-grey two-line note far right (Henry: final frames have nothing highlighted).
Writes d2-s6-c-weights-v2-1..3.png, d2-s6-c-weights-v2-final.png (= frame 3, static for the doc) and
d2-s6-c-weights-v2.gif. Numbers and helpers from d2-s6-attn-unpacked; the labelled chain and the brace from
d2-s6-attn-unpacked-score-v5 (both imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
v5 = load("v5", "d2-s6-attn-unpacked-score-v5.py")
n, IT, BAN = u.n, u.IT, u.BAN
PURPLE = "#8f739b"                                   # the doc equations' weights colour (softmax, sqrt(d_k))
PALE, GREYTXT = v5.PALE, v5.GREYTXT


def frame(stage):
    Sx = Sy = 126
    W_, H_ = 1800, 1240
    c = u.Canvas(W_, H_)
    x0 = 330
    y0 = 300
    ys = [y0, y0 + Sy + 150, y0 + 2 * (Sy + 150)]
    c.text(x0 - 38, 80, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="right")
    for j in range(n):                                   # "<word> x it" over each score, small arrow down
        xj = x0 + (j + .5) * Sx
        v5.chain(c, xj - 4, y0 - 50, [(u.it(u.SENT[j]), PALE), (r" $\times$ ", GREYTXT), (u.it("it"), u.BLUE)],
                 fs=17, rot=40)
        c.ax.add_patch(FancyArrowPatch((xj, y0 - 46), (xj, y0 - 6), arrowstyle="-|>", mutation_scale=13, lw=1.7,
                                       color=PALE, shrinkA=0, shrinkB=0, zorder=5))
    rows = [(u.S[IT], u.fS, r"$\mathbf{s}_{i}$", u.INK),
            (u.ST[IT], u.dg(u.ST), r"$\mathbf{s}_{i} / \sqrt{d_k}$", u.INK),
            (u.A[IT], u.fA, r"$\boldsymbol{\alpha}_{i}$", u.PLUM)]
    for k, (row, f, lab, col) in enumerate(rows):
        on = stage >= k + 1
        u.mat(c, x0, ys[k], row[None], Sx, f, show=on, dec=2, fs=20, Sy=Sy, glowc=u.PLUM if k == 2 else None)
        c.text(x0 - 38, ys[k] + Sy / 2, lab, fs=30, color=col if on else u.LIGHTTXT, ha="right")
    ops = (r"$\div \sqrt{d_k} = \div 2$", r"$\mathrm{softmax}_j$")
    for k, lab in enumerate(ops):
        on = stage >= k + 2
        xa = x0 + n * Sx / 2
        u.arrow(c, (xa, ys[k] + Sy + 12), (xa, ys[k + 1] - 12), color="#4a4a4a" if on else u.LIGHT, lw=3.4)
        c.text(xa + 25, (ys[k] + Sy + ys[k + 1]) / 2, lab, fs=28, color=PURPLE if on else u.LIGHTTXT, ha="left")
    if stage >= 4:                                       # the darkest weight: ban (as on the blend figure)
        xb = x0 + (BAN + .5) * Sx
        c.ax.add_patch(Rectangle((x0 + BAN * Sx, ys[2]), Sx, Sy, fc=u.PLUM, ec="none", alpha=0.22, zorder=5))
        u.box(c, x0 + BAN * Sx, ys[2], 1, 1, Sx, color=u.PLUM, lw=5, Sy=Sy)
        xt, yt = x0 + n * Sx - 220, ys[1] + Sy + 62          # overlay note (does not move the layout)
        c.ax.add_patch(FancyArrowPatch((xt - 10, yt + 6), (x0 + (BAN + 1) * Sx - 6, ys[2] + 12), arrowstyle="-|>",
                                       mutation_scale=16, lw=1.6, ls=(0, (2, 3)), color=PURPLE, alpha=0.8,
                                       shrinkA=0, shrinkB=0, connectionstyle="arc3,rad=-0.2", zorder=8))
        c.text(xt, yt - 14, "ban: the darkest cell,", fs=15, color="#a0a0a0", ha="left", va="center", z=8)
        c.text(xt, yt + 12, "by far the largest weight (0.52)", fs=15, color="#a0a0a0", ha="left", va="center", z=8)
    if stage >= 3:
        yb = ys[2] + Sy + 18
        v5.brace(c, x0 + 4, x0 + n * Sx - 4, yb, h=32)
        v5.chain(c, x0 + n * Sx / 2, yb + 82, [("weights", PURPLE), (" of the ", GREYTXT), ("query", u.BLUE),
                 (r" of token $i$ ($\mathit{it}$) over every ", GREYTXT), ("key", u.OCHRE),
                 (r": they sum to 1", GREYTXT)], fs=19, ha="center", va="center")
    u.save(c, f"d2-s6-c-weights-v2-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in (1, 2, 3, 4):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-weights-v2-{s}.png")).convert("RGB")
        im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-weights-v2-4.png"), os.path.join(HERE, "d2-s6-c-weights-v2-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-weights-v2.gif"), save_all=True, append_images=frames[1:],
                   duration=[2200, 2200, 3000, 5000], loop=0, optimize=True)
