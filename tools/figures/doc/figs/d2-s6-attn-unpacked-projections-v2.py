"""S7 (Henry, 2026-11-27): three projections of one vector, v2 of d2-s6-c-proj (d2-s6-attn-unpacked-projections).
One x_i (1 x d row, greyscale) on the left; three arrows fan out from it in the weights' colours, each passing
through its learned matrix (W_Q blue, W_K ochre, W_V teal, drawn small on the arrow, d x d_k / d x d_v) and running
on into the row it produces (q_i, k_i, v_i; greyscale with the weight's glow). Frames: 1 x_i; 2 + the W_Q arrow
and q_i; 3 + W_K and k_i; 4 + W_V and v_i, with dimensions. Writes d2-s6-c-proj-v2-0..3.png,
d2-s6-c-proj-v2-final.png and d2-s6-c-proj-v2.gif. Numbers and helpers from d2-s6-attn-unpacked (imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
from c3_style import block

n, d, dk, IT = u.n, u.d, u.dk, u.IT
ROWS = [(u.WQ, u.Q, u.fQ, u.BLUE, r"$\mathbf{W}_Q$", r"$\mathbf{q}_i$", r"$d \times d_k$", r"$1 \times d_k$"),
        (u.WK, u.K, u.fK, u.OCHRE, r"$\mathbf{W}_K$", r"$\mathbf{k}_i$", r"$d \times d_k$", r"$1 \times d_k$"),
        (u.WV, u.V, u.fV, u.TEAL, r"$\mathbf{W}_V$", r"$\mathbf{v}_i$", r"$d \times d_v$", r"$1 \times d_v$")]


def frame(stage):
    S, g = 50, 20                                          # data cell, weight cell
    W_, H_ = 2000, 1100
    c = u.Canvas(W_, H_)
    yc = 560
    xX = 170
    xO = 1520
    ys = [190, 560, 930]
    c.text(xX, 110, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="left")
    u.mat(c, xX, yc - S / 2, u.X[IT][None], S, u.fX, numbers=False, Sy=S)
    c.text(xX + d * S / 2, yc - S / 2 - 40, r"$\mathbf{x}_i$", fs=30, color=u.INK)
    if stage >= 3:
        u.dims(c, xX + d * S / 2, yc + S / 2 + 38, r"$1 \times d$", fs=20)
    p = np.array([xX + d * S + 18, yc])
    for k, (W, M, f, col, wn, on_, dW, dO) in enumerate(ROWS):
        if stage < k + 1:
            continue
        q = np.array([xO - 22, ys[k]])
        u.arrow(c, tuple(p), tuple(q), color=col, lw=5, head=30, alpha=0.55, z=2)
        m = p + 0.66 * (q - p)                              # the weight sits on the arrow
        bw, bh = dk * g, d * g
        bx, by = m[0] - bw / 2, m[1] - bh / 2
        c.ax.add_patch(Rectangle((bx - 8, by - 8), bw + 16, bh + 16, fc="white", ec="none", zorder=4))
        block(c, bx, by, W, weight=col, S=g, grid_lw=0.7, frame_lw=1.4, z=5)
        c.text(bx + bw + 14, m[1] - bh / 2 + 6, wn, fs=24, color=col, ha="left", va="top")
        if stage >= 3:
            c.text(bx + bw + 14, m[1] + bh / 2 - 8, dW, fs=17, color="#888888", ha="left", va="bottom")
        u.mat(c, xO, ys[k] - S / 2, M[IT][None], S, f, numbers=False, Sy=S, glowc=col)
        c.text(xO + dk * S + 26, ys[k], on_, fs=30, color=col, ha="left")
        if stage >= 3:
            u.dims(c, xO + dk * S / 2, ys[k] + S / 2 + 34, dO, fs=19)
    u.save(c, f"d2-s6-c-proj-v2-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in range(4):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-proj-v2-{s}.png")).convert("RGB")
        im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-proj-v2-3.png"), os.path.join(HERE, "d2-s6-c-proj-v2-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-proj-v2.gif"), save_all=True, append_images=frames[1:],
                   duration=[2000, 2200, 2200, 5000], loop=0, optimize=True)
