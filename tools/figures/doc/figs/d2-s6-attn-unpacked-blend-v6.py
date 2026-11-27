"""S7 (Henry, 2026-11-27; per-row frames carry a small top-right inset, blend_inset.py: alpha_ij x v_j = scaled row, then
so-far + scaled = new total; the rest of the layout unchanged; overbrace "contextual representation of token i" on z_i in the last frame): blend, v6 of d2-s6-c-blend: v5's layout (alpha_i 1 x n row times V n x d_v straight to
z_i 1 x d_v), walked twice in one animation, each part explained in the slide text beside it (Henry), not in the figure:
  part 1, as a sum: "weight each row of V by its alpha_ij and add the rows up" -- rows j = 1..n, alpha_ij shaded
  purple, row j of V shaded teal, z_i showing the running sum; ends with z_i = sum_j alpha_ij v_j.
  part 2, as a matrix product: "each entry of z_i is a dot product: alpha_i with one column of V" -- columns
  c = 1..d_v, the whole alpha_i shaded purple, column c of V shaded teal, z_i filling one cell per step (as the
  score figure fills s_i from the columns of K^T); ends with nothing highlighted, the underbrace, z_i = alpha_i V; then one more frame (Henry): alpha_ban and
  row ban of V highlighted, with a purple arrow and "ban: by far the largest weight (0.52), so z_i is mostly ban's value".
Frames: sum intro, 9 rows, sum done, product intro, 4 columns, final. Writes d2-s6-c-blend-v6-*.png,
d2-s6-c-blend-v6-final.png and d2-s6-c-blend-v6.gif. Helpers as v5.
---- v5 notes (kept) ----
S7 (Henry, 2026-11-27): blend, v5 of d2-s6-c-blend. No alpha_ij v_j matrix: alpha_i (1 x n row) times V (n x d_v)
goes straight to z_i (1 x d_v). Each entry of z_i is a dot product of alpha_i with a column of V (parallel dot
products); read by rows, the same product is the weighted sum of V's rows. The animation walks the rows j = 1..n (as
the score figure walks the columns of K^T): alpha_ij boxed and shaded in purple with "j = .." (ochre) below it, row j of V boxed and shaded in teal, and
z_i showing the running sum so far. Each weight is labelled "alpha(<word> x it)", the purple alpha( ) showing the
score was pushed through step 2 (scale + softmax) into a weight. Each row of V is labelled with its token in teal (as K^T's columns carry their tokens
in ochre on the score figure). Last frame: nothing highlighted; the full z_i,
the underbrace, dimensions. Frames: 1 alpha_i, V, empty z_i; 2..10 rows 1..9; 11 the result.
Writes d2-s6-c-blend-v5-0..10.png, d2-s6-c-blend-v5-final.png and d2-s6-c-blend-v5.gif.
Numbers and helpers from d2-s6-attn-unpacked; chain and brace from d2-s6-attn-unpacked-score-v5 (both imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
v5 = load("v5", "d2-s6-attn-unpacked-score-v5.py")
n, dk, IT, BAN = u.n, u.dk, u.IT, u.BAN
PURPLE = "#8f739b"
PALE, GREYTXT = v5.PALE, v5.GREYTXT
import blend_inset as BI
PART = np.cumsum(u.A[IT][:, None] * u.V, axis=0)       # running sums: PART[j] = sum_{j' <= j} alpha_ij' v_j'


def tint(c, x, y, w, h, col, a=0.22):
    """Shade a highlighted cell/row in its colour (under the box outline, over the cell fill)."""
    c.ax.add_patch(Rectangle((x, y), w, h, fc=col, ec="none", alpha=a, zorder=5))


def frame(kind, step=0, name=""):
    Sx = Sy = 80
    W_, H_ = 2700, 1180
    c = u.Canvas(W_, H_)
    y0 = 260
    yc = y0 + n * Sy / 2
    xa = 200
    xv = xa + n * Sx + 130
    xz = xv + dk * Sx + 470
    c.text(xa, 70, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="left")
    part1 = kind in ("sum_intro", "row", "sum_done")
    # (Henry: the explanation of each part lives in the slide text, not in the figure)
    ya = yc - Sy / 2
    for j in range(n):                                   # "alpha(<word> x it)" over each weight
        xj = xa + (j + .5) * Sx
        v5.chain(c, xj - 4, ya - 44, [(r"$\alpha($", PURPLE), (u.it(u.SENT[j]), PALE), (r" $\times$ ", GREYTXT),
                                          (u.it("it"), u.BLUE), (r"$)$", PURPLE)], fs=15, rot=40)
        c.ax.add_patch(FancyArrowPatch((xj, ya - 40), (xj, ya - 5), arrowstyle="-|>", mutation_scale=12, lw=1.6,
                                       color=PALE, shrinkA=0, shrinkB=0, zorder=5))
    u.mat(c, xa, ya, u.A[IT][None], Sx, u.fA, dec=2, fs=15, Sy=Sy, glowc=u.PLUM)
    c.text(xa - 22, yc, r"$\boldsymbol{\alpha}_{i}$", fs=30, color=u.PLUM, ha="right")
    c.text(xa + n * Sx + 65, yc, r"$\times$", fs=32, color=u.DARK)
    u.mat(c, xv, y0, u.V, Sx, u.fV, fs=15, Sy=Sy, glowc=u.TEAL)
    u.name(c, xv + dk * Sx / 2, y0 - 63, r"$\mathbf{V}$", color=u.TEAL)
    for j in range(n):                                   # each row of V labelled with its token
        c.text(xv + dk * Sx + 22, y0 + (j + .5) * Sy, u.it(u.SENT[j]), fs=22, color=u.TEAL, ha="left")
    c.text(xz - 70, yc, r"$=$", fs=34, color=u.DARK)
    c.text(xz + dk * Sx / 2, ya - 50, r"$\mathbf{z}_{i}$", fs=30, color=u.INK)
    if kind in ("final", "ban"):                                    # overbrace on the result: what z_i is
        v5.brace(c, xz + 4, xz + dk * Sx - 4, ya - 92, h=-28)
        v5.chain(c, xz + dk * Sx / 2, ya - 150, [("contextual representation", u.INK),
                 (r" of token $i$ ($\mathit{it}$)", GREYTXT)], fs=18, ha="center", va="center")
    if kind == "row":                                    # part 1: one row of V, running sum
        j = step
        tint(c, xa + j * Sx, ya, Sx, Sy, u.PLUM)
        u.box(c, xa + j * Sx, ya, 1, 1, Sx, color=u.PLUM, lw=5, Sy=Sy)
        tint(c, xv, y0 + j * Sy, dk * Sx, Sy, u.TEAL)
        u.box(c, xv, y0 + j * Sy, 1, dk, Sx, color=u.TEAL, lw=5, Sy=Sy)
        c.text(xa + (j + .5) * Sx, ya + Sy + 40, rf"$j = {j + 1}$", fs=22, color=u.OCHRE)
        BI.inset(c, u, j, PART, PURPLE=PURPLE)              # top-right inset: this step of the sum
        u.mat(c, xz, ya, PART[j][None], Sx, u.dg(PART), dec=2, fs=14, Sy=Sy)
        c.text(xz + dk * Sx / 2, ya + Sy + 50, rf"so far: $\Sigma_{{j' \leq {j + 1}}}\, \alpha_{{ij'}}\,\mathbf{{v}}_{{j'}}$",
               fs=20, color=u.DARK)
    elif kind == "col":                                  # part 2: one column of V, one cell of z_i
        cc = step
        tint(c, xa, ya, n * Sx, Sy, u.PLUM)
        u.box(c, xa, ya, 1, n, Sx, color=u.PLUM, lw=5, Sy=Sy)
        tint(c, xv + cc * Sx, y0, Sx, n * Sy, u.TEAL)
        u.box(c, xv + cc * Sx, y0, n, 1, Sx, color=u.TEAL, lw=5, Sy=Sy)
        c.text(xv + (cc + .5) * Sx, y0 + n * Sy + 40, f"column {cc + 1}", fs=20, color=u.TEAL)
        u.mat(c, xz, ya, u.Z[IT][None], Sx, u.fZ, show=lambda r, k: k <= cc, dec=2, fs=14, Sy=Sy)
        u.box(c, xz + cc * Sx, ya, 1, 1, Sx, color=u.INK, lw=4.5, Sy=Sy)
        c.text(xz + (cc + .5) * Sx, ya + Sy + 45, rf"$\boldsymbol{{\alpha}}_i \cdot \mathbf{{V}}_{{:,{cc + 1}}}$",
               fs=20, color=u.DARK)
    else:
        full = kind in ("sum_done", "final", "ban")
        u.mat(c, xz, ya, u.Z[IT][None], Sx, u.fZ, show=full, dec=2, fs=14, Sy=Sy)
        if kind == "sum_done":
            c.text(xz + dk * Sx / 2, ya + Sy + 50, r"$\mathbf{z}_i = \Sigma_j\, \alpha_{ij}\,\mathbf{v}_j$", fs=24,
                   color=u.DARK)
    if kind == "ban":                                    # after both walk-throughs: why z_i is mostly ban
        tint(c, xa + BAN * Sx, ya, Sx, Sy, u.PLUM)
        u.box(c, xa + BAN * Sx, ya, 1, 1, Sx, color=u.PLUM, lw=5, Sy=Sy)
        tint(c, xv, y0 + BAN * Sy, dk * Sx, Sy, u.TEAL)
        u.box(c, xv, y0 + BAN * Sy, 1, dk, Sx, color=u.TEAL, lw=5, Sy=Sy)
        xb = xa + (BAN + .5) * Sx
        xt, yt = xa, ya + Sy + 200                          # small light-grey note, far below left, two lines
        c.ax.add_patch(FancyArrowPatch((xt + 300, yt - 34), (xb, ya + Sy + 8), arrowstyle="-|>", mutation_scale=16,
                                       lw=1.6, ls=(0, (2, 3)), color=PURPLE, alpha=0.8, shrinkA=0, shrinkB=0,
                                       connectionstyle="arc3,rad=0.15", zorder=6))
        c.text(xt, yt - 14, "ban: by far the largest weight (0.52),", fs=15, color="#a0a0a0", ha="left", va="center")
        c.text(xt, yt + 16, r"so $\mathbf{z}_i$ is mostly ban's value", fs=15, color="#a0a0a0", ha="left", va="center")
    if kind in ("final", "ban"):
        if kind == "final":
            u.dims(c, xa + n * Sx / 2, ya + Sy + 45, r"$1 \times n$")
        u.dims(c, xv + dk * Sx / 2, y0 + n * Sy + 40, r"$n \times d_v$")
        yb = ya + Sy + 16
        v5.brace(c, xz + 4, xz + dk * Sx - 4, yb, h=28)
        xm = xz + dk * Sx / 2
        v5.chain(c, xm, yb + 70, [("every ", GREYTXT), ("value", u.TEAL), (", times its ", GREYTXT),
                 ("weight", PURPLE), (", summed", GREYTXT)], fs=17, ha="center", va="center")
        u.dims(c, xm, yb + 112, r"$1 \times d_v$")
        c.text(xm, yb + 170, r"$\mathbf{z}_i = \boldsymbol{\alpha}_i\,\mathbf{V}$", fs=24, color=u.DARK)
    u.save(c, f"d2-s6-c-blend-v6-{name}", W_, H_)


if __name__ == "__main__":
    seq = ([("sum_intro", 0, 2600)] + [("row", j, 1100) for j in range(n)] + [("sum_done", 0, 2600),
           ("mat_intro", 0, 2600)] + [("col", k, 1800) for k in range(dk)] + [("final", 0, 3500), ("ban", 0, 6000)])
    frames, dur = [], []
    for t, (kind, step, ms) in enumerate(seq):
        nm = f"{t:02d}"
        frame(kind, step, nm)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-blend-v6-{nm}.png")).convert("RGB")
        im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        dur.append(ms)
    shutil.copy(os.path.join(HERE, f"d2-s6-c-blend-v6-{len(seq) - 1:02d}.png"),
                os.path.join(HERE, "d2-s6-c-blend-v6-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-blend-v6.gif"), save_all=True, append_images=frames[1:],
                   duration=dur, loop=0, optimize=True)
