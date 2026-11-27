"""S7 part E, cross-attention, v2 (Henry, 2026-11-27: "why have you suddenly got smaller matrices than before?" ->
option a): the three cross-attention figures rebuilt at the running example's sizes (d = 8, d_k = d_v = 4; numbers
from d2_s6_xattn_nums_v2) and in the current visual language (C3 cells with numbers; X grey; W_Q blue, W_K ochre,
W_V teal with every cell numbered; Q, K, V grey with their weight's glow; A on the prob scale with the plum glow; names
above, symbolic dims below on the last frame; highlight template = shaded in its colour + boxed lw 5, X's live row
boxed in ink; final frames with nothing highlighted). v1: d2-s6-cross-xattn (xq, xkv) and d2-s6-cross-steps.
  xq    X_target (6 x 8) and W_Q (8 x 4) -> Q (6 x 4): 1 Q empty; 2..7 one row per click (das .. auf); 8 dims, final
  xkv   X_source (5 x 8), W_K and W_V -> K and V (5 x 4 each): 1 empty; 2..6 one row per click; 7 dims, final
  heat  A (6 x 5), German words down (blue), English across (ochre): 1 empty; 2..7 one German word's row per click,
        shaded and boxed in plum; 8 every row, nothing highlighted (hob and auf both on overturned)
(Henry, 2026-11-27: the matrices are named X_decoder (asks: the German being written) and X_encoder
(is read: the English), not X_target / X_source.)
Writes d2-s6-cross-v2-{xq,xkv,heat}-N.png, -final.png and .gif."""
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
from d2_s6_xattn_nums_v2 import SRC, TGT, XS, XT, WQ_X, WK_X, WV_X, Q_X, K_X, V_X, A_X

S = 58
X0, YT = 300, 110                  # X's left edge; top of the W row
YB = YT + 8 * S + 130             # top of X and of the products
XW = X0 + 8 * S + 130             # first W / product column
XW2 = XW + 4 * S + 120            # second (V)


def weight(c, x, y, W, col, name):
    block(c, x, y, W, weight=col, S=S, z=5)
    for r in range(W.shape[0]):
        for q in range(W.shape[1]):
            c.text(x + (q + .5) * S, y + (r + .5) * S, u.fmt(W[r, q], 1), fs=12, color=u.INK, z=8)
    u.name(c, x + W.shape[1] * S / 2, y - 40, name, color=col, fs=28)


def hl_row(c, x, y, r, cols, col):
    c.ax.add_patch(Rectangle((x, y + r * S), cols * S, S, fc=col, ec="none", alpha=0.22, zorder=5))
    u.box(c, x, y + r * S, 1, cols, S, color=col, lw=5)


def side(c, X, words, xname, blocks, f, nrows):
    """blocks: (W, P, colour, W name, P name, x). Frame 1 empty; 2..nrows+1 row f-2 live; nrows+2 final with dims."""
    n = X.shape[0]
    live = f - 2 if 2 <= f <= nrows + 1 else None
    done = min(max(f - 1, 0), n)
    final = f == nrows + 2
    for i, w in enumerate(words):
        c.text(X0 - 16, YB + (i + .5) * S, u.it(w), fs=22, color=u.INK, ha="right")
    u.mat(c, X0, YB, X, S, u.dg(X), dec=1, fs=12)
    u.name(c, X0 + 4 * S, YB - 40, xname, fs=28)
    if live is not None:
        u.box(c, X0, YB + live * S, 1, 8, S, color=u.INK, lw=5)
    for W, P, col, wn, pn, x in blocks:
        weight(c, x, YT, W, col, wn)
        u.mat(c, x, YB, P, S, u.dg(P), show=lambda i, j: i < done, dec=1, fs=12, glowc=col)
        u.name(c, x + 2 * S, YB - 40, pn, color=col, fs=28)
        if live is not None:
            hl_row(c, x, YB, live, 4, col)
        if final:
            u.dims(c, x + 4 * S + 50, YT + 4 * S, r"$d \times d_k$" if pn != r"$\mathbf{V}$" else r"$d \times d_v$",
                   fs=20)
            u.dims(c, x + 2 * S, YB + n * S + 34, (r"$n \times d_k$" if n == 6 else r"$m \times d_k$")
                   if pn != r"$\mathbf{V}$" else r"$m \times d_v$", fs=20)
    if final:
        u.dims(c, X0 + 4 * S, YB + n * S + 34, r"$n \times d$" if n == 6 else r"$m \times d$", fs=20)


def heat(c, f):
    Sc = 78
    x0, y0 = 300, 230
    live = f - 2 if 2 <= f <= 7 else None
    done = min(max(f - 1, 0), 6)
    for i, w in enumerate(TGT):
        c.text(x0 - 22, y0 + (i + .5) * Sc, u.it(w), fs=26, color=u.BLUE, ha="right")
    for j, w in enumerate(SRC):
        c.ax.text(x0 + (j + .5) * Sc, y0 - 20, u.it(w), fontsize=26, color=u.OCHRE, ha="left", va="bottom",
                  rotation=40, rotation_mode="anchor", zorder=7)
    u.mat(c, x0, y0, A_X, Sc, u.fA, show=lambda i, j: i < done, dec=2, fs=16, glowc=u.PLUM if done else None)
    if live is not None:
        c.ax.add_patch(Rectangle((x0, y0 + live * Sc), 5 * Sc, Sc, fc=u.PLUM, ec="none", alpha=0.22, zorder=5))
        u.box(c, x0, y0 + live * Sc, 1, 5, Sc, color=u.PLUM, lw=5)
    u.name(c, x0 + 2.5 * Sc, y0 + 6 * Sc + 50, r"$\mathbf{A}$", color=u.PLUM, fs=30)
    if f == 8:
        u.dims(c, x0 + 2.5 * Sc, y0 + 6 * Sc + 100, r"$n \times m$", fs=22)


def run(stem, nf, W_, H_, draw):
    frames = []
    for f in range(1, nf + 1):
        c = u.Canvas(W_, H_)
        draw(c, f)
        u.save(c, f"d2-s6-cross-v2-{stem}-{f}", W_, H_)
        im = Image.open(os.path.join(HERE, f"d2-s6-cross-v2-{stem}-{f}.png")).convert("RGB")
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, f"d2-s6-cross-v2-{stem}-{nf}.png"),
                os.path.join(HERE, f"d2-s6-cross-v2-{stem}-final.png"))
    frames[0].save(os.path.join(HERE, f"d2-s6-cross-v2-{stem}.gif"), save_all=True, append_images=frames[1:],
                   duration=[1800] * (nf - 1) + [5000], loop=0, optimize=True)


if __name__ == "__main__":
    H = YB + 6 * S + 110
    run("xq", 8, XW + 4 * S + 260, H, lambda c, f: side(
        c, XT, TGT, r"$\mathbf{X}_{\mathrm{decoder}}$",
        [(WQ_X, Q_X, u.BLUE, r"$\mathbf{W}_Q$", r"$\mathbf{Q}$", XW)], f, 6))
    run("xkv", 7, XW2 + 4 * S + 260, H, lambda c, f: side(
        c, XS, SRC, r"$\mathbf{X}_{\mathrm{encoder}}$",
        [(WK_X, K_X, u.OCHRE, r"$\mathbf{W}_K$", r"$\mathbf{K}$", XW),
         (WV_X, V_X, u.TEAL, r"$\mathbf{W}_V$", r"$\mathbf{V}$", XW2)], f, 5))
    run("heat", 8, 800, 830, heat)
    print("cross v2 written")
