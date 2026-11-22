"""Shared helpers for the Day 2 LLM figures (d2-s7-llm-*): one visual grammar for the session.

Grammar (continues d2-s5-seq2seq-run and the d2-s6 pipeline):
  * the transformer is ONE box, "the model" (TEAL edge, three faint stacked blocks inside);
    tokens go in underneath, a next-token distribution comes out
  * tokens are small rounded boxes; prompt / context tokens grey-edged, tokens the model produced
    (or the training targets) OCHRE, as in d2-s6-next-token-prediction
  * distributions are horizontal bars: grey, the sampled token dark (#3a3a3a), the true target OCHRE
  * weights coloured (trained: BLUE, frozen: grey); data grey/black; red only for activations (unused here)
  * plain words in Computer Modern (cmr10), literal strings / chat templates in CM typewriter (cmtt10)
  * a progress bar at the bottom for step-by-step builds; frames share one canvas so nothing jumps

This module only defines helpers: build.py runs it as a script too, which is a no-op.
"""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image
from d2_common import Canvas, OUT, BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE, MUTED, INK, GREY, tint  # noqa: F401

RM = "cmr10"           # plain words
TT = "cmtt10"          # literal strings, chat templates, code
BF = "cmb10"           # bold words
DARK = "#3a3a3a"       # the sampled / chosen bar
BAR = "#cfcfcf"        # other bars
EDGE_G = "#9a9a9a"     # token-box edge
GHOST = "#c4c4c4"      # not-yet / de-emphasised
FAINT = "#e6e6e6"
SANS = "DejaVu Sans"


# ---------------------------------------------------------------- text
def txt(c, x, y, s, fs=26, color=INK, ha="center", va="center", fam=RM, z=7, **kw):
    """Plain text in Computer Modern (or typewriter with fam=TT). $...$ segments are maths."""
    return c.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, zorder=z, family=fam, **kw)


def tokstr(w):
    """Token label: <eos>, <bos> as maths angle brackets, everything else as given."""
    if w.startswith("<") and w.endswith(">") and "|" not in w:
        return rf"$\langle\mathrm{{{w[1:-1]}}}\rangle$"
    return w


def width(c, s, fs, fam=RM):
    """Width of a string in data units."""
    r = c.fig.canvas.get_renderer()
    t = c.ax.text(0, 0, s, fontsize=fs, family=fam)
    bb = t.get_window_extent(r)
    inv = c.ax.transData.inverted()
    (a, _), (b, _) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
    t.remove()
    return abs(b - a)


# ---------------------------------------------------------------- shapes
def rbox(c, x0, y0, w, h, ec=EDGE_G, fc="white", lw=3.0, r=16, z=3, ls="-"):
    c.ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                  fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def token(c, x, y, w, s, kind="ctx", fs=24, h=58, fam=RM):
    """Token box centred at (x, y). kind: ctx (grey edge), out (ochre: produced / target), ghost, dark, special."""
    ec, fc, col, lw = EDGE_G, "white", INK, 2.6
    if kind == "out":
        ec, fc = OCHRE, tint(OCHRE, 0.18)
        lw = 3.2
    elif kind == "ghost":
        ec, fc, col = "#dcdcdc", "white", "#b8b8b8"
    elif kind == "now":
        ec, fc, lw = INK, tint(OCHRE, 0.18), 4.2
    rbox(c, x - w / 2, y - h / 2, w, h, ec=ec, fc=fc, lw=lw, r=12, z=4)
    txt(c, x, y + 1, tokstr(s), fs=fs, color=col, fam=fam, z=6)


def model_box(c, x0, y0, w, h, label="model", sub=None, fs=34, alpha=1.0, z=3):
    """The transformer as one box: TEAL edge, three faint blocks stacked inside."""
    col = TEAL if alpha >= 1 else tint(TEAL, alpha)
    rbox(c, x0, y0, w, h, ec=col, fc=tint(TEAL, 0.10 * alpha), lw=4.5, r=22, z=z)
    for k in range(3):                                   # the stacked blocks, drawn as faint offset outlines
        off = 10 * k
        rbox(c, x0 + 22 + off, y0 + 18 + off, w - 44 - 30, h - 36 - 30, ec=tint(TEAL, 0.28 * alpha),
             fc="none", lw=2.0, r=14, z=z + 0.1)
    ty = y0 + h / 2 - (14 if sub else 0)
    txt(c, x0 + w / 2, ty, label, fs=fs, color=INK if alpha >= 1 else GHOST, z=z + 3)
    if sub:
        txt(c, x0 + w / 2, ty + fs * 1.35, sub, fs=fs * 0.62, color=MUTED if alpha >= 1 else GHOST, z=z + 3,
            bbox=dict(fc=tint(TEAL, 0.10 * alpha), ec="none", pad=3))


def arr(c, p, q, color="#808080", lw=3.4, head=24, z=2, ls="-", rad=0.0):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter",
                                   connectionstyle=f"arc3,rad={rad}"))


def hbars(c, x0, y0, labels, probs, L=420, rh=50, bh=32, hot=None, hot_color=DARK, fs=22, vfs=19,
          label_w=170, fmt="{:.2f}", ghost=None, mark=None, mark_color=OCHRE, values=True, lab_fam=RM):
    """Horizontal bar chart. Labels end at x0 + label_w - 14; bars start at x0 + label_w.
    hot: index drawn dark (the sampled token). mark: index drawn in mark_color (the true target).
    ghost: set of indices drawn as faint outlines (cut off by top-k / top-p)."""
    ghost = ghost or set()
    xb = x0 + label_w
    for i, (w, p) in enumerate(zip(labels, probs)):
        yy = y0 + i * rh
        if i in ghost:
            fc, tc, vc = "white", "#bdbdbd", "#c8c8c8"
            c.ax.add_patch(Rectangle((xb, yy - bh / 2), max(L * p, 2), bh, fc="white", ec="#cfcfcf", lw=1.6,
                                     ls=(0, (3, 2)), zorder=3))
        else:
            fc = hot_color if i == hot else (mark_color if i == mark else BAR)
            tc = INK if i in (hot, mark) else "#555555"
            vc = INK if i in (hot, mark) else "#8a8a8a"
            c.ax.add_patch(Rectangle((xb, yy - bh / 2), max(L * p, 1.5), bh, fc=fc, ec="none", zorder=3))
        bold = i in (hot, mark) and i not in ghost
        s = tokstr(w)
        if bold and s.startswith("$"):
            s = s.replace(r"\mathrm", r"\mathbf")
        txt(c, xb - 14, yy, s, fs=fs, ha="right", color=tc, fam=(BF if bold and lab_fam == RM else lab_fam))
        if values:
            txt(c, xb + L * p + 12, yy, fmt.format(p), fs=vfs, ha="left", color=vc)
    return xb


def progress(c, k, steps, CW, CH, w=None, y=None, fs=17):
    """Step bar at the bottom: done steps mid-grey, current dark and bold, future light."""
    n = len(steps)
    w = w or min(420, (CW - 200) / n)
    x0, y = CW / 2 - n * w / 2, (y if y is not None else CH - 95)
    for i, lab in enumerate(steps):
        on, done = i == k, i < k
        col = "#4a4a4a" if on else ("#9a9a9a" if done else "#d9d9d9")
        c.ax.add_patch(Rectangle((x0 + i * w + 8, y), w - 16, 14, fc=col, ec="none", zorder=2))
        c.ax.text(x0 + i * w + w / 2, y + 50, f"{i + 1}  {lab}", fontsize=fs, ha="center", va="center",
                  color=INK if on else "#9a9a9a", fontweight="bold" if on else "normal", family=SANS)


# ---------------------------------------------------------------- output
def _png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render(name, draw, states, durs, hold=4500, gif_dpi=100):
    """Numbered frames NAME-1.png ... -N.png (one canvas), NAME.gif, and the static NAME.png/.svg (= last)."""
    frames = []
    for i, st in enumerate(states, 1):
        c = draw(st)
        c.fig.savefig(f"{OUT}/{name}-{i}.png", dpi=250, facecolor="white")
        frames.append(_png(c, gif_dpi))
    draw(states[-1]).save(name, OUT)
    durs = list(durs) if not np.isscalar(durs) else [durs] * len(frames)
    durs[-1] = hold
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{name}.gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print(name, "frames", len(frames))


def softmax(z, T=1.0):
    z = np.asarray(z, float) / T
    e = np.exp(z - z.max())
    return e / e.sum()


if __name__ == "__main__":
    pass
