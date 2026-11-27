"""Shared helpers for the S6 (transformers) figures, on top of d2_common.py (house style: nn_style.py).

One visual grammar for the whole session:
  * data and activations (X, scores, outputs) are grey cells with black numbers;
  * learned weights are coloured, one colour per part of the model, the same in every figure:
      E (embedding) navy   P (position) TERRA   attention PLUM   FFN BLUE   head / unembedding OCHRE
      residual stream dark ink (C_RES), drawn thick; red is only for non-linearities, softmax and 'wrong'
    and inside attention, as in the S5 attention figures: W^Q / Q BLUE, W^K / K OCHRE, W^V / V TEAL,
    attention weights A PLUM tints (queries are rows, keys run along the top);
  * a greyed-out part is drawn in LIGHT ink so the part under discussion stands out;
  * matrices carry their name above (bold) and their shape below (muted).
No module-level side effects: build.py runs every .py in this folder, and running this one does nothing."""
import base64
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Circle
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE, MUTED, INK, tint  # noqa: F401

C_NAVY = "#2b4a73"      # E (embeddings), and Q wherever the FFN (BLUE) sits in the same figure
C_E, C_P, C_ATT, C_MLP, C_HEAD = C_NAVY, TERRA, PLUM, BLUE, OCHRE
C_RES = "#3a3a3a"        # the residual stream / skip paths: dark ink, thick line (LW_RES)
LW_RES = 8
C_Q, C_K, C_V, C_A = BLUE, OCHRE, TEAL, PLUM
DARK = "#555555"
LIGHT = "#c9c9c9"        # greyed-out outlines and text
LIGHT_FILL = "#f4f4f4"
DATA = "#d9d9d9"         # a data cell (grey)
DATA_LT = "#ececec"
GHOST_FC, GHOST_EC = "#fbfbfb", "#dddddd"


def W(s, bf=False, it=False):
    """Plain words in Computer Modern (mathrm / mathbf / mathit)."""
    f = "mathbf" if bf else ("mathit" if it else "mathrm")
    s = (s.replace(",", "{,}").replace(" ", r"\ ").replace("-", "}\\text{-}\\" + f + "{")
         .replace("&", "}\\text{&}\\" + f + "{").replace("#", r"\#").replace("%", r"\%"))
    return rf"$\{f}{{{s}}}$"


def num(v, dec=2):
    s = f"{v:.{dec}f}"
    if s.startswith("-") and float(s) == 0:
        s = s[1:]
    return f"${s}$"


def r2(v, dec=2):
    return np.round(np.asarray(v, float), dec) + 0.0


def rbox(c, cx, cy, w, h, label=None, ec=INK, fc="white", lw=4.0, fs=28, r=18, color=INK, ls="-", z=3):
    c.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                  fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))
    if label:
        c.text(cx, cy, label, fs=fs, z=z + 3, color=color)


def arr(c, p, q, color="#808080", lw=3.4, head=24, rad=0.0, z=2, ls="-"):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter",
                                   connectionstyle=f"arc3,rad={rad}"))


def line(c, p, q, color="#808080", lw=3.4, z=1, ls="-"):
    c.ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, zorder=z, solid_capstyle="butt", ls=ls)


def plus(c, x, y, r=30, color=INK, lw=3.6, fs=28, z=5):
    c.ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=lw, zorder=z))
    c.ax.plot([x - r * .5, x + r * .5], [y, y], color=color, lw=lw * .8, zorder=z + 1, solid_capstyle="butt")
    c.ax.plot([x, x], [y - r * .5, y + r * .5], color=color, lw=lw * .8, zorder=z + 1, solid_capstyle="butt")


def outline(c, x0, y0, rows, cols, S, color=INK, lw=4.5, z=6, Sy=None):
    Sy = Sy or S
    c.ax.add_patch(Rectangle((x0, y0), cols * S, rows * Sy, fc="none", ec=color, lw=lw, zorder=z))


def cells(c, x0, y0, vals, S, fc, dec=2, fs=17, show=None, ec="#8a8a8a", lw=1.6, color=INK, Sy=None,
          numbers=True, fmt=None, z=2):
    """vals: 2-D array (or (rows, cols) tuple for blank cells). fc: colour or f(i, j, v) -> colour.
    show(i, j) False -> ghost cell. fmt(v) -> label string overrides num()."""
    Sy = Sy or S
    if isinstance(vals, tuple):
        vals, numbers = np.zeros(vals), False
    vals = np.atleast_2d(vals)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if show is not None and not show(i, j):
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * Sy), S, Sy, fc=GHOST_FC, ec=GHOST_EC, lw=1.2,
                                         ls=(0, (3, 3)), zorder=z))
                continue
            f = fc(i, j, vals[i, j]) if callable(fc) else fc
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * Sy), S, Sy, fc=f, ec=ec, lw=lw, zorder=z))
            if numbers:
                lab = fmt(vals[i, j]) if fmt else num(vals[i, j], dec)
                col = color(i, j, vals[i, j]) if callable(color) else color
                c.text(x0 + (j + .5) * S, y0 + (i + .5) * Sy, lab, fs=fs, color=col, z=z + 4)


def heat(base, v, vmax=1.0, lo=0.12, hi=0.85):
    """Fill colour for a value: tint of `base` by |v| (diverging callers pass two bases)."""
    return tint(base, lo + (hi - lo) * min(1.0, abs(v) / vmax))


def snap(c, stem=None, dpi_gif=90, dpi=250):
    """Write the numbered still (fixed canvas) and return a small copy for the GIF."""
    if stem:
        c.fig.savefig(f"{OUT}/{stem}.png", dpi=dpi, facecolor="white")
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi_gif, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


_KEYLIKE = re.compile(rb"AKIA[0-9A-Z]{16}|(sk|pk)_(test|live)_[a-zA-Z0-9]{24,}|AIza[0-9A-Za-z_-]{35}")


def write_gif(frames, durs, name):
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    out = []
    for f in frames:
        b = Image.new("RGB", (w, h), "white")
        b.paste(f, ((w - f.width) // 2, (h - f.height) // 2))
        out.append(b.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    path = f"{OUT}/{name}"
    # a GIF's base64 can match a secret-scanner pattern by chance: a comment block shifts the bytes
    # (the block adds len + 4 bytes; these lengths shift the base64 alignment by 1 and 2)
    for comment in (None, b"dl-workshop.", b"dl-workshop..", b"dl-workshop-2026-figure..", b"dl-workshop-2026-figures.."):
        kw = {} if comment is None else {"comment": comment}
        out[0].save(path, save_all=True, append_images=out[1:], duration=durs, loop=0, optimize=True, **kw)
        if not _KEYLIKE.search(base64.b64encode(open(path, "rb").read())):
            return
    raise SystemExit(f"{path}: every variant gives a key-like string in its base64")


def progress(c, steps, k, cx, y, w=330, fs=17):
    """Step bar as in the S2/S5 animations: done steps grey, current dark, future pale."""
    n = len(steps)
    x0 = cx - n * w / 2
    for i, lab in enumerate(steps):
        on, done = i == k, i < k
        col = "#4a4a4a" if on else ("#9a9a9a" if done else "#d9d9d9")
        c.ax.add_patch(Rectangle((x0 + i * w + 8, y), w - 16, 12, fc=col, ec="none", zorder=2))
        c.ax.text(x0 + i * w + w / 2, y + 44, f"{i + 1}  {lab}", fontsize=fs, ha="center", va="center",
                  color=INK if on else "#9a9a9a", fontweight="bold" if on else "normal", family="DejaVu Sans")


def softmax(z, axis=-1):
    z = np.asarray(z, float)
    m = np.max(np.where(np.isfinite(z), z, -np.inf), axis=axis, keepdims=True)
    e = np.exp(z - m)
    return e / e.sum(axis=axis, keepdims=True)


def T(s):
    """A caption in Computer Modern: plain words become \\mathrm{...}; $...$ parts stay maths. One mathtext string."""
    parts = s.split("$")
    out = []
    for k, p in enumerate(parts):
        if k % 2:
            out.append(p)
        elif p:
            out.append(r"\mathrm{" + p.replace(" ", r"\ ").replace(",", "{,}").replace(":", "{:}").replace("'", "}\\text{'}\\mathrm{")
                       .replace("-", "}\\text{-}\\mathrm{").replace("%", r"\%").replace("#", r"\#") + "}")
    return "$" + "".join(out) + "$"


# ---------------------------------------------------------------- the toy model shared by the S6 figures
# vocabulary of 8 tokens, d = 4; hand-picked embedding rows (1 decimal); sinusoidal P with the 2017 formula at d = 4.
VOCAB = ["the", "court", "overturned", "ban", "minister", "resigned", "river", "bank"]
E_TOY = np.array([[0.1, -0.3, 0.2, -0.4],
                  [0.8, 0.5, -0.2, 0.3],
                  [-0.4, 0.9, 0.6, -0.1],
                  [0.7, -0.6, 0.4, 0.5],
                  [0.6, 0.4, -0.5, 0.2],
                  [-0.3, 0.7, 0.5, -0.6],
                  [0.2, -0.1, -0.7, 0.8],
                  [0.5, -0.2, -0.6, 0.6]])
SENT = ["the", "court", "overturned", "the", "ban"]
IDS = [VOCAB.index(w) for w in SENT]


def sinusoid(n, d):
    pos = np.arange(n)[:, None]
    i = np.arange(d // 2)[None, :]
    ang = pos / 10000 ** (2 * i / d)
    P = np.zeros((n, d))
    P[:, 0::2], P[:, 1::2] = np.sin(ang), np.cos(ang)
    return P


P_TOY = r2(sinusoid(5, 4))
X0_TOY = r2(E_TOY[IDS] + P_TOY)          # the input to the first block for "the court overturned the ban"


def rows1(A, dec=2):
    """Round each row of a weight matrix to `dec` decimals so that it still sums to exactly 1 (largest remainder)."""
    A = np.asarray(A, float)
    out = np.zeros_like(A)
    u = 10 ** dec
    for i, row in enumerate(A):
        fl = np.floor(row * u)
        rest = int(round(u - fl.sum()))
        order = np.argsort(-(row * u - fl))
        fl[order[:rest]] += 1
        out[i] = fl / u
    return out + 0.0
