"""S7 (Henry, 2026-11-27): the 'score' slide (q_it x K^T = s_it) as a scan. v2 (d2-s6-attn-unpacked-score-v2) put the
word *it* left of the query row; v3 keeps that and animates the key side: an ochre box slides along K^T one column
k_j at a time, the index written in ochre below the column (j = 1 ... 9, with its word), and the matching cell of
s_it fills in (black box) as each key is scored. Frames: 1 empty; 2..10 the scan, j = 1..9; 11 every key scored,
'ban' outlined, the dimensions. Same numbers and helpers as d2-s6-attn-unpacked (imported).
Writes d2-s6-c-score-v3-1..11.png and d2-s6-c-score-v3.gif."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from PIL import Image

spec = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
n, dk, IT, BAN = u.n, u.dk, u.IT, u.BAN


def frame(f):
    """f = 0: empty; 1..n: key j = f-1 being scored (cells 0..j filled); n+1: all scored + dims."""
    Sx = Sy = 92
    W_, H_ = 2700, 860
    c = u.Canvas(W_, H_)
    yK, yN = 300, 70
    yc = yK + dk * Sy / 2
    xq = 260
    xK = xq + dk * Sx + 130
    xs = xK + n * Sx + 130
    u.mat(c, xq, yc - Sy / 2, u.Q[IT:IT + 1], Sx, u.fQ, fs=18, Sy=Sy, glowc=u.BLUE)
    u.name(c, xq + dk * Sx / 2, yN, r"$\mathbf{q}_{it}$", color=u.BLUE)
    c.text(xq - 28, yc, u.it("it"), fs=30, color=u.BLUE, ha="right")
    c.text(xq + dk * Sx + 65, yc, r"$\times$", fs=34, color=u.DARK)
    u.mat(c, xK, yK, u.K.T, Sx, u.fK, fs=18, Sy=Sy, glowc=u.OCHRE)
    u.words_top(c, xK, yK - 22, Sx, color=u.OCHRE)
    u.name(c, xK + n * Sx / 2, yN, r"$\mathbf{K}^{\top}$", color=u.OCHRE)
    c.text(xK + n * Sx + 65, yc, r"$=$", fs=34, color=u.DARK)
    last = n - 1 if f > n else f - 1                    # last key scored so far (-1: none)
    u.mat(c, xs, yc - Sy / 2, u.S[IT:IT + 1], Sx, u.fS, show=lambda i, j: j <= last, dec=2, fs=15, Sy=Sy)
    u.words_top(c, xs, yc - Sy / 2 - 10, Sx, color=u.OCHRE)
    u.name(c, xs + n * Sx / 2, yN, r"$\mathbf{s}_{it}$")
    yb = yK + dk * Sy + 50
    if 1 <= f <= n:
        j = f - 1
        u.box(c, xK + j * Sx, yK, dk, 1, Sx, color=u.OCHRE, lw=5, Sy=Sy)
        u.box(c, xs + j * Sx, yc - Sy / 2, 1, 1, Sx, color=u.INK, lw=4.5, Sy=Sy)
        c.text(xK + (j + .5) * Sx, yb, rf"$\mathbf{{k}}_{{j}},\ j = {j + 1}$", fs=24, color=u.OCHRE)
        c.text(xs + (j + .5) * Sx, yc + Sy / 2 + 40, rf"$s_{{{j + 1}}}$", fs=22, color=u.INK)
    if f > n:
        u.box(c, xK + BAN * Sx, yK, dk, 1, Sx, color=u.OCHRE, lw=5, Sy=Sy)
        u.box(c, xs + BAN * Sx, yc - Sy / 2, 1, 1, Sx, color=u.INK, lw=4.5, Sy=Sy)
        u.dims(c, xq + dk * Sx / 2, yb, r"$1 \times d_k$")
        u.dims(c, xK + n * Sx / 2, yb + 50, r"$d_k \times n$")
        u.dims(c, xs + n * Sx / 2, yb, r"$1 \times n$")
        c.text(xK + n * Sx / 2, yb, r"$j = 1, \dots, n$", fs=24, color=u.OCHRE)
    u.save(c, f"d2-s6-c-score-v3-{f + 1}", W_, H_)


if __name__ == "__main__":
    frames = []
    for f in range(n + 2):
        frame(f)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-score-v3-{f + 1}.png")).convert("RGB")
        im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    dur = [2000] + [1100] * n + [5000]
    frames[0].save(os.path.join(HERE, "d2-s6-c-score-v3.gif"), save_all=True, append_images=frames[1:], duration=dur,
                   loop=0, optimize=True)
