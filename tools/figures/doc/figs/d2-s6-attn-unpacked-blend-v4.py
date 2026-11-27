"""S7 (Henry, 2026-11-27): blend, v4 of d2-s6-c-blend: v3 (alpha_i a true 1 x n row times V) animated row by row,
as the score figure scans the columns of K^T: for j = 1..n the weight alpha_ij is boxed in the alpha_i row, row j of V
is boxed in teal with "v_j, j = .." beside it (the index in the key/token ochre), and row j of the output alpha_ij v_j
fills in, labelled "<word> x v" (word pale ochre, v teal) with a small arrow into the row, as the weights carry "<word> x it". Last frame: the rows summed down the columns into z_i, underbrace, dims.
Frames: 1 alpha_i and V; 2..10 rows j = 1..9; 11 the sum. Writes d2-s6-c-blend-v4-1..11.png,
d2-s6-c-blend-v4-final.png and d2-s6-c-blend-v4.gif.
---- v3 notes (kept) ----
S7 (Henry, 2026-11-27): blend, v3 of d2-s6-c-blend. As v2 (d2-s6-attn-unpacked-blend-v2), but every vector keeps
its true posture (Henry: alpha_i is a row, never stood up as a column): alpha_i is drawn as the 1 x n row it is,
times V (n x d_v), giving z_i (1 x d_v), with conformability shown in the dimensions. The "<word> x it" labels and
small arrows sit over the cells of the alpha_i row (as on the score and weights figures); frame 2 shows each row of V
weighted by its alpha_ij (alpha_ij v_j, rows labelled with their words), frame 3 sums them down the columns into z_i
with the underbrace. Writes d2-s6-c-blend-v4-1..3.png, d2-s6-c-blend-v4-final.png and d2-s6-c-blend-v4.gif."""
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
    W_, H_ = 2700, 1440
    c = u.Canvas(W_, H_)
    y0 = 260                                             # top of V
    yc = y0 + n * Sy / 2                                 # V's middle: the alpha row and z sit on it
    xa = 200
    xv = xa + n * Sx + 130
    xw = xv + dk * Sx + 330
    c.text(xa, 70, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="left")
    ya = yc - Sy / 2
    for j in range(n):                                   # "<word> x it" over each weight, small arrow down
        xj = xa + (j + .5) * Sx
        v5.chain(c, xj - 4, ya - 44, [(u.it(u.SENT[j]), PALE), (r" $\times$ ", GREYTXT), (u.it("it"), u.BLUE)],
                 fs=15, rot=40)
        c.ax.add_patch(FancyArrowPatch((xj, ya - 40), (xj, ya - 5), arrowstyle="-|>", mutation_scale=12, lw=1.6,
                                       color=PALE, shrinkA=0, shrinkB=0, zorder=5))
    u.mat(c, xa, ya, u.A[IT][None], Sx, u.fA, dec=2, fs=15, Sy=Sy, glowc=u.PLUM)
    c.text(xa - 22, yc, r"$\boldsymbol{\alpha}_{i}$", fs=30, color=u.PLUM, ha="right")
    c.text(xa + n * Sx + 65, yc, r"$\times$", fs=32, color=u.DARK)
    u.mat(c, xv, y0, u.V, Sx, u.fV, fs=15, Sy=Sy, glowc=u.TEAL)
    u.name(c, xv + dk * Sx / 2, y0 - 63, r"$\mathbf{V}$", color=u.TEAL)
    c.text(xv + dk * Sx + 165, y0 - 50, r"$\longrightarrow$", fs=32, color=u.DARK)
    WV_ = u.A[IT][:, None] * u.V
    last = n - 1 if stage > n else stage - 1
    u.mat(c, xw, y0, WV_, Sx, u.dg(WV_), show=lambda r, cc: r <= last, dec=2, fs=14, Sy=Sy)
    if stage >= 1:
        v5.chain(c, xw + dk * Sx / 2, y0 - 45, [(r"$\alpha_{ij}\,$", u.PLUM), (r"$\mathbf{v}_{j}$", u.TEAL)], fs=30,
                 ha="center", va="center")
        for j in range(last + 1):                        # which row is which word
            yj = y0 + (j + .5) * Sy
            v5.chain(c, xw + dk * Sx + 56, yj, [(u.it(u.SENT[j]), PALE), (r" $\times$ ", GREYTXT),
                     (r"$\mathbf{v}$", u.TEAL)], fs=17, va="center")
            c.ax.add_patch(FancyArrowPatch((xw + dk * Sx + 50, yj), (xw + dk * Sx + 6, yj), arrowstyle="-|>",
                                           mutation_scale=12, lw=1.6, color=PALE, shrinkA=0, shrinkB=0, zorder=5))
    else:
        c.text(xw + dk * Sx / 2, y0 - 45, r"$\alpha_{ij}\,\mathbf{v}_{j}$", fs=30, color=u.LIGHTTXT)
    if 1 <= stage <= n:                                  # the row being weighted
        j = stage - 1
        u.box(c, xa + j * Sx, ya, 1, 1, Sx, color=u.INK, lw=4, Sy=Sy)
        u.box(c, xv, y0 + j * Sy, 1, dk, Sx, color=u.TEAL, lw=4.5, Sy=Sy)
        u.box(c, xw, y0 + j * Sy, 1, dk, Sx, color=u.TEAL, lw=4.5, Sy=Sy)
        v5.chain(c, xv + dk * Sx + 20, y0 + (j + .5) * Sy, [(r"$\mathbf{v}_j,\ $", u.TEAL), (rf"$j = {j + 1}$", u.OCHRE)],
                 fs=22, va="center")
    if stage > n:
        u.box(c, xa + BAN * Sx, ya, 1, 1, Sx, color=u.INK, lw=4, Sy=Sy)
        u.box(c, xv, y0 + BAN * Sy, 1, dk, Sx, color=u.TEAL, lw=4, Sy=Sy)
        u.box(c, xw, y0 + BAN * Sy, 1, dk, Sx, color=u.TEAL, lw=4, Sy=Sy)
    yz = y0 + n * Sy + 120
    u.arrow(c, (xw + dk * Sx / 2, y0 + n * Sy + 12), (xw + dk * Sx / 2, yz - 12),
            color="#4a4a4a" if stage > n else u.LIGHT, lw=3.4)
    c.text(xw + dk * Sx / 2 + 25, y0 + n * Sy + 62, r"$\Sigma_j$", fs=28, color=u.TEAL if stage > n else u.LIGHTTXT,
           ha="left")
    u.mat(c, xw, yz, u.Z[IT][None], Sx, u.fZ, show=stage > n, dec=2, fs=14, Sy=Sy)
    c.text(xw - 22, yz + Sy / 2, r"$\mathbf{z}_{i}$", fs=30, color=u.INK if stage > n else u.LIGHTTXT, ha="right")
    if stage > n:
        u.box(c, xw, yz, 1, dk, Sx, color=u.INK, lw=4.5, Sy=Sy)
        u.dims(c, xa + n * Sx / 2, ya + Sy + 45, r"$1 \times n$")
        u.dims(c, xv + dk * Sx / 2, y0 + n * Sy + 40, r"$n \times d_v$")
        u.dims(c, xw + dk * Sx + 90, yz + Sy / 2, r"$1 \times d_v$")
        yb = yz + Sy + 16
        v5.brace(c, xw + 4, xw + dk * Sx - 4, yb, h=28)
        xm = xw + dk * Sx / 2
        v5.chain(c, xm, yb + 70, [("every ", GREYTXT), ("value", u.TEAL), (", times its ", GREYTXT),
                 ("weight", PURPLE), (", summed:", GREYTXT)], fs=17, ha="center", va="center")
        v5.chain(c, xm, yb + 108, [(r"the contextual representation of token $i$ ($\mathit{it}$)", GREYTXT)],
                 fs=17, ha="center", va="center")
    u.save(c, f"d2-s6-c-blend-v4-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in range(n + 2):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-blend-v4-{s}.png")).convert("RGB")
        im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, f"d2-s6-c-blend-v4-{n + 1}.png"), os.path.join(HERE, "d2-s6-c-blend-v4-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-blend-v4.gif"), save_all=True, append_images=frames[1:],
                   duration=[2000] + [1100] * n + [5000], loop=0, optimize=True)
