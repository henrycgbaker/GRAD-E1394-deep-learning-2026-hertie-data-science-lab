"""S7 (Henry, 2026-11-27): three projections of one vector, v3 of d2-s6-c-proj (v2: d2-s6-attn-unpacked-projections-v2).
Aesthetic pass: one x_i (1 x d row, greyscale) on the left; a short shared stem leaves its right end and splits into
three smooth curves (S-shaped Bezier, no kinks) in the weights' colours, each landing on the left of a larger learned
matrix (W_Q blue, W_K ochre, W_V teal; d x d_k / d x d_v, stacked in one column), then a straight arrow on into the
row it produces (q_i, k_i, v_i; greyscale with the weight's glow). Layout pass (Henry): the branches leave around the centre of x_i (q up, k up with a slight loop into the middle,
v down from below the 1 x d label), weights close to x_i, short arrows on, names above the outputs,
dims below them, and each output's role (moved in from the doc table) under the dims in its own colour. Frames: 1 x_i; 2 + W_Q branch and q_i;
3 + W_K and k_i; 4 + W_V and v_i, with dimensions. Writes d2-s6-c-proj-v3-0..3.png, d2-s6-c-proj-v3-final.png
and d2-s6-c-proj-v3.gif. Numbers and helpers from d2-s6-attn-unpacked (imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch, PathPatch
from PIL import Image

spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
from c3_style import block

n, d, dk, IT = u.n, u.d, u.dk, u.IT
ROWS = [(u.WQ, u.Q, u.fQ, u.BLUE, r"$\mathbf{W}_Q$", r"$\mathbf{q}_i$", r"$d \times d_k$", r"$1 \times d_k$"),
        (u.WK, u.K, u.fK, u.OCHRE, r"$\mathbf{W}_K$", r"$\mathbf{k}_i$", r"$d \times d_k$", r"$1 \times d_k$"),
        (u.WV, u.V, u.fV, u.TEAL, r"$\mathbf{W}_V$", r"$\mathbf{v}_i$", r"$d \times d_v$", r"$1 \times d_v$")]
LW, AL = 5, 0.6
ROLE = [("What am I looking for?", "compared with every key"),
        ("What makes me relevant?", "matched against every query"),
        ("What do I contribute?", "blended into the output")]


def curve(c, verts, col):
    """Smooth cubic Bezier through 4 control points, arrowhead at the end."""
    path = Path(verts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    c.ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=28, lw=LW, color=col, alpha=AL,
                                   zorder=2, joinstyle="round", capstyle="round"))


def frame(stage):
    S, g = 40, 34                                          # data cell (x_i small), weight cell
    W_, H_ = 1700, 1300
    c = u.Canvas(W_, H_)
    yc = 640
    xX = 120
    xW = xX + d * S + 230                                  # weights close to x_i
    bw, bh = dk * g, d * g
    xO = xW + bw + 240                                     # short arrows on to the outputs
    ys = [yc - bh - 70, yc, yc + bh + 70]                  # centres of the three weights / outputs
    c.text(xX, 110, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="left")
    u.mat(c, xX, yc - S / 2, u.X[IT][None], S, u.fX, numbers=False, Sy=S)
    c.text(xX - 18, yc, r"$\mathbf{x}_i$", fs=32, color=u.INK, ha="right")
    if stage >= 3:
        u.dims(c, xX + d * S / 2, yc + S / 2 + 30, r"$1 \times d$", fs=20)
    top, bot = yc - S / 2, yc + S / 2
    xc = xX + d * S / 2                                    # branches leave around the centre of x_i
    starts = [
        lambda q: [(xc - 0.6 * S, top - 4), (xc - 0.6 * S, q[1] + 80), (xc + 1.5 * S, q[1]), q],
        lambda q: [(xc + 0.6 * S, top - 4), (xc + 0.8 * S, yc - 160), (xW - 160, yc - 10), q],
        lambda q: [(xc, bot + 62), (xc, q[1] - 80), (xc + 2.0 * S, q[1]), q]]   # from below the 1 x d label
    for k, (W, M, f, col, wn, on_, dW, dO) in enumerate(ROWS):
        if stage < k + 1:
            continue
        y = ys[k]
        curve(c, starts[k]((xW - 14, y)), col)
        block(c, xW, y - bh / 2, W, weight=col, S=g, grid_lw=0.9, frame_lw=2.0, z=5)
        c.text(xW + bw + 14, y - bh / 2 + 4, wn, fs=28, color=col, ha="left", va="top")
        if stage >= 3:
            c.text(xW + bw / 2, y + bh / 2 + 24, dW, fs=18, color="#888888", ha="center", va="center")
        c.ax.add_patch(FancyArrowPatch((xW + bw + 16, y), (xO - 16, y), arrowstyle="-|>", mutation_scale=28, lw=LW,
                                       color=col, alpha=AL, shrinkA=0, shrinkB=0, zorder=2))
        u.mat(c, xO, y - 26, M[IT][None], 52, f, numbers=False, Sy=52, glowc=col)
        xm = xO + dk * 52 / 2
        c.text(xm, y - 26 - 64, on_, fs=32, color=col)  # name above the vector
        yy = y + 26 + 44
        if stage >= 3:
            u.dims(c, xm, yy, dO, fs=20)
        q1, q2 = ROLE[k]                                     # its role, in its colour, under the dims
        c.text(xm, yy + 52, q1, fs=17, color=col, ha="center", va="center", style="italic")
        c.text(xm, yy + 80, q2, fs=15, color=col, ha="center", va="center", alpha=0.8)
    u.save(c, f"d2-s6-c-proj-v3-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in range(4):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-proj-v3-{s}.png")).convert("RGB")
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-proj-v3-3.png"), os.path.join(HERE, "d2-s6-c-proj-v3-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-proj-v3.gif"), save_all=True, append_images=frames[1:],
                   duration=[2000, 2200, 2200, 5000], loop=0, optimize=True)
