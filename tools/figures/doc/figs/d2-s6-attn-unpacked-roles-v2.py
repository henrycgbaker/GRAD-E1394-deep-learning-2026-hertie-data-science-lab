"""S7 (Henry, 2026-11-27): 'why three roles', v2 of d2-s6-c-roles (d2-s6-attn-unpacked.roles). Same two rows
(raw scores x_i X^T, where 'it' matches itself best; projected scores q_i K^T, where 'ban' wins), now with generic
indices, the worked instance named once top left ("i = it", blue), and the projected row's label coloured as in the
other attention figures: q_i blue, K^T ochre. Frames: 1 raw row; 2 + 'it' boxed; 3 + projected row, 'ban' boxed.
Writes d2-s6-c-roles-v2-1..3.png, d2-s6-c-roles-v2-final.png and d2-s6-c-roles-v2.gif. Numbers and helpers from
d2-s6-attn-unpacked; chain from d2-s6-attn-unpacked-score-v5 (both imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
v5 = load("v5", "d2-s6-attn-unpacked-score-v5.py")
IT, BAN = u.IT, u.BAN


def width(c, s, fs):
    t = c.ax.text(0, 0, s, fontsize=fs)
    w = t.get_window_extent(c.fig.canvas.get_renderer()).width
    t.remove()
    return w


def label_right(c, x, y, parts, fs):
    x -= sum(width(c, s, fs) for s, _ in parts)
    for s, col in parts:
        c.ax.text(x, y, s, fontsize=fs, color=col, ha="left", va="center", zorder=7)
        x += width(c, s, fs)


def frame(stage):
    Sx = Sy = 126
    W_, H_ = 1800, 720
    c = u.Canvas(W_, H_)
    x0 = 330
    ys = [260, 260 + Sy + 140]
    c.text(x0 - 25, 60, r"$i = \mathit{it}$", fs=28, color=u.BLUE, ha="right")
    u.words_top(c, x0, ys[0] - 12, Sx, fs=24)
    u.mat(c, x0, ys[0], u.RAW[None], Sx, u.dg(u.RAW), dec=2, fs=20, Sy=Sy)
    label_right(c, x0 - 25, ys[0] + Sy / 2, [(r"$\mathbf{x}_{i}\,\mathbf{X}^{\top}$", u.INK)], fs=30)
    if stage >= 2:
        u.box(c, x0 + IT * Sx, ys[0], 1, 1, Sx, color=u.INK, lw=4.5, Sy=Sy)
    on = stage >= 3
    u.mat(c, x0, ys[1], u.S[IT][None], Sx, u.fS, show=on, dec=2, fs=20, Sy=Sy)
    label_right(c, x0 - 25, ys[1] + Sy / 2, [(r"$\mathbf{q}_{i}$", u.BLUE if on else u.LIGHTTXT),
                (r"$\,\mathbf{K}^{\top}$", u.OCHRE if on else u.LIGHTTXT)], fs=30)
    if on:
        u.box(c, x0 + BAN * Sx, ys[1], 1, 1, Sx, color=u.INK, lw=4.5, Sy=Sy)
    u.save(c, f"d2-s6-c-roles-v2-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in (1, 2, 3):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-roles-v2-{s}.png")).convert("RGB")
        im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-roles-v2-3.png"), os.path.join(HERE, "d2-s6-c-roles-v2-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-roles-v2.gif"), save_all=True, append_images=frames[1:],
                   duration=[2200, 2200, 5000], loop=0, optimize=True)
