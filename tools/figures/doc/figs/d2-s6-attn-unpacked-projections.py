"""S7 (Henry, 2026-11-27): 'three projections of one vector', the opening figure of the W_Q / W_K / W_V slide.
One token's vector x_i (a 1 x d row, greyscale data) is multiplied by three learned matrices (coloured: W_Q blue,
W_K ochre, W_V teal; d x d_k, d x d_k, d x d_v), giving its query q_i, key k_i and value v_i (1 x d_k / d_v rows,
greyscale data with the glow of the weight that made them; no numbers in the cells, the shading carries the values). True shapes and conformability throughout, generic
index i with the worked instance named once ("i = it"). Frames: 1 x_i; 2 + x_i W_Q = q_i; 3 + x_i W_K = k_i;
4 + x_i W_V = v_i, with dimensions. Writes d2-s6-c-proj-0..3.png, d2-s6-c-proj-final.png and d2-s6-c-proj.gif.
Numbers (X, W_Q, W_K, W_V and so Q, K, V) and helpers from d2-s6-attn-unpacked (imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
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
    S = 46
    W_, H_ = 1500, 1680
    c = u.Canvas(W_, H_)
    xX = 230
    xW = xX + d * S + 110
    xO = xW + dk * S + 120
    pitch = d * S + 140
    c.text(xX - 30, 60, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="left")
    for k, (W, M, f, col, wn, on_, dW, dO) in enumerate(ROWS):
        y0 = 150 + k * pitch                              # top of W
        yc = y0 + d * S / 2
        if not (stage >= k + 1 or (k == 0 and stage == 0)):
            continue
        u.mat(c, xX, yc - S / 2, u.X[IT][None], S, u.fX, numbers=False, Sy=S)
        c.text(xX - 18, yc, r"$\mathbf{x}_i$", fs=28, color=u.INK, ha="right")
        if stage < k + 1:
            continue
        c.text(xX + d * S + 55, yc, r"$\times$", fs=30, color=u.DARK)
        block(c, xW, y0, W, weight=col, S=S, grid_lw=1.0, frame_lw=1.8, z=3)
        c.text(xW + dk * S / 2, y0 - 32, wn, fs=26, color=col)
        c.text(xW + dk * S + 60, yc, r"$=$", fs=30, color=u.DARK)
        u.mat(c, xO, yc - S / 2, M[IT][None], S, f, numbers=False, Sy=S, glowc=col)
        c.text(xO + dk * S / 2, yc - S / 2 - 58, on_, fs=28, color=col)
        if stage >= 3:
            u.dims(c, xX + d * S / 2, yc + S / 2 + 34, r"$1 \times d$", fs=20)
            u.dims(c, xW + dk * S / 2, y0 + d * S + 30, dW, fs=20)
            u.dims(c, xO + dk * S / 2, yc + S / 2 + 34, dO, fs=20)
    u.save(c, f"d2-s6-c-proj-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in range(4):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-proj-{s}.png")).convert("RGB")
        im = im.resize((1100, round(im.height * 1100 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-proj-3.png"), os.path.join(HERE, "d2-s6-c-proj-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-proj.gif"), save_all=True, append_images=frames[1:],
                   duration=[2000, 2200, 2200, 5000], loop=0, optimize=True)
