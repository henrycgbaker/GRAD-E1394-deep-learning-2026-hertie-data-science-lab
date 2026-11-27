"""S7 (Henry, 2026-11-27): the 'blend' slide (alpha_i stood beside V; alpha_ij v_j; summed into z_i), v2 of
d2-s6-c-blend (d2-s6-attn-unpacked.blend), in the visual language of the score v5 and weights v2 figures:
generic indices (alpha_i, alpha_ij v_j, z_i) with the worked instance named once as "i = it" (blue); each weight
labelled small "<word> x it" (word pale ochre, it blue) with a short pale arrow into its cell; the weights' label in
purple and the values' parts (V, v_j, sum_j) in teal, as in the doc's equations; an underbrace under z_i on the
last frame: "every value, times its weight, summed: the contextual representation of token i (it)".
Frames: 1 alpha_i beside V; 2 + each row weighted, alpha_ij v_j; 3 + summed down the columns into z_i, brace, dims.
Writes d2-s6-c-blend-v2-1..3.png, d2-s6-c-blend-v2-final.png (= frame 3, static for the doc) and
d2-s6-c-blend-v2.gif. Numbers and helpers from d2-s6-attn-unpacked; chain and brace from
d2-s6-attn-unpacked-score-v5 (both imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyArrowPatch
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
v5 = load("v5", "d2-s6-attn-unpacked-score-v5.py")
n, dk, IT, BAN = u.n, u.dk, u.IT, u.BAN
PURPLE = "#9b3fb5"
PALE, GREYTXT = v5.PALE, v5.GREYTXT


def width(c, s, fs):
    t = c.ax.text(0, 0, s, fontsize=fs)
    w = t.get_window_extent(c.fig.canvas.get_renderer()).width
    t.remove()
    return w


def chain_right(c, x, y, parts, fs):
    """Pieces [(s, colour)] laid left to right so the chain ends at x, vertically centred on y."""
    x -= sum(width(c, s, fs) for s, _ in parts)
    for s, col in parts:
        c.ax.text(x, y, s, fontsize=fs, color=col, ha="left", va="center", zorder=7)
        x += width(c, s, fs)


def frame(stage):
    Sx = Sy = 80
    W_, H_ = 2000, 1330
    c = u.Canvas(W_, H_)
    y0 = 170
    xa = 400
    xv = xa + Sx + 120
    xw = xv + dk * Sx + 170
    c.text(xa - 110, 60, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="right")
    for j in range(n):                                   # "<word> x it" beside each weight, small arrow in
        yj = y0 + (j + .5) * Sy
        chain_right(c, xa - 62, yj, [(u.it(u.SENT[j]), PALE), (r" $\times$ ", GREYTXT), (u.it("it"), u.BLUE)], fs=17)
        c.ax.add_patch(FancyArrowPatch((xa - 52, yj), (xa - 6, yj), arrowstyle="-|>", mutation_scale=12, lw=1.6,
                                       color=PALE, shrinkA=0, shrinkB=0, zorder=5))
    u.mat(c, xa, y0, u.A[IT][:, None], Sx, u.fA, dec=2, fs=15, Sy=Sy, glowc=u.PLUM)
    u.name(c, xa + Sx / 2, y0 - 63, r"$\boldsymbol{\alpha}_{i}$", color=u.PLUM)
    c.text(xa + Sx + 60, y0 + n * Sy / 2, r"$\times$", fs=32, color=u.DARK)
    u.mat(c, xv, y0, u.V, Sx, u.fV, fs=15, Sy=Sy, glowc=u.TEAL)
    u.name(c, xv + dk * Sx / 2, y0 - 63, r"$\mathbf{V}$", color=u.TEAL)
    c.text(xv + dk * Sx + 85, y0 + n * Sy / 2, r"$\longrightarrow$", fs=32, color=u.DARK)
    WV_ = u.A[IT][:, None] * u.V
    u.mat(c, xw, y0, WV_, Sx, u.dg(WV_), show=stage >= 2, dec=2, fs=14, Sy=Sy)
    if stage >= 2:
        v5.chain(c, xw + dk * Sx / 2, y0 - 45, [(r"$\alpha_{ij}\,$", u.PLUM), (r"$\mathbf{v}_{j}$", u.TEAL)], fs=30,
                 ha="center", va="center")
    else:
        c.text(xw + dk * Sx / 2, y0 - 45, r"$\alpha_{ij}\,\mathbf{v}_{j}$", fs=30, color=u.LIGHTTXT)
    u.box(c, xa, y0 + BAN * Sy, 1, 1, Sx, color=u.INK, lw=4, Sy=Sy)
    u.box(c, xv, y0 + BAN * Sy, 1, dk, Sx, color=u.TEAL, lw=4, Sy=Sy)
    if stage >= 2:
        u.box(c, xw, y0 + BAN * Sy, 1, dk, Sx, color=u.TEAL, lw=4, Sy=Sy)
    yz = y0 + n * Sy + 120
    u.arrow(c, (xw + dk * Sx / 2, y0 + n * Sy + 12), (xw + dk * Sx / 2, yz - 12),
            color="#4a4a4a" if stage >= 3 else u.LIGHT, lw=3.4)
    c.text(xw + dk * Sx / 2 + 25, y0 + n * Sy + 62, r"$\Sigma_j$", fs=28, color=u.TEAL if stage >= 3 else u.LIGHTTXT,
           ha="left")
    u.mat(c, xw, yz, u.Z[IT][None], Sx, u.fZ, show=stage >= 3, dec=2, fs=14, Sy=Sy)
    c.text(xw - 22, yz + Sy / 2, r"$\mathbf{z}_{i}$", fs=30, color=u.INK if stage >= 3 else u.LIGHTTXT, ha="right")
    if stage >= 3:
        u.box(c, xw, yz, 1, dk, Sx, color=u.INK, lw=4.5, Sy=Sy)
        yd = y0 + n * Sy + 40
        u.dims(c, xa + Sx / 2, yd, r"$n \times 1$")
        u.dims(c, xv + dk * Sx / 2, yd, r"$n \times d_v$")
        u.dims(c, xw + dk * Sx + 90, yz + Sy / 2, r"$1 \times d_v$")
        yb = yz + Sy + 16
        v5.brace(c, xw + 4, xw + dk * Sx - 4, yb, h=28)
        xm = xw + dk * Sx / 2
        v5.chain(c, xm, yb + 70, [("every ", GREYTXT), ("value", u.TEAL), (", times its ", GREYTXT),
                 ("weight", PURPLE), (", summed:", GREYTXT)], fs=17, ha="center", va="center")
        v5.chain(c, xm, yb + 108, [(r"the contextual representation of token $i$ ($\mathit{it}$)", GREYTXT)],
                 fs=17, ha="center", va="center")
    u.save(c, f"d2-s6-c-blend-v2-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in (1, 2, 3):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-blend-v2-{s}.png")).convert("RGB")
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-blend-v2-3.png"), os.path.join(HERE, "d2-s6-c-blend-v2-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-blend-v2.gif"), save_all=True, append_images=frames[1:],
                   duration=[2200, 2200, 5000], loop=0, optimize=True)
