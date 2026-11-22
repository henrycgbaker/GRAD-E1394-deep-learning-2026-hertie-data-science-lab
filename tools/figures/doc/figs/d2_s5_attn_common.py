"""Shared helpers for the Day 2 S5 attention figure family (d2-s5-attention-*, d2-s5-sqrt-dk, d2-s5-cross-vs-self,
d2-s5-self-attention-it). One grammar for every attention figure:
  queries   BLUE   rows, on the left
  keys      OCHRE  along the top (one column per key)
  values    TEAL
  weights A PLUM tints (rows sum to 1)
  outputs   grey, on the right (data and activations stay grey)
Frames: every figure is drawn on one fixed canvas per frame, saved as numbered stills <name>-1.png ... -N.png
(nothing that persists moves) and played as <name>.gif.  Running this file does nothing."""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont
from d2_common import Canvas, OUT, BLUE, TEAL, PLUM, OCHRE, TERRA, SAGE, MUTED, EDGE, ARROW, GREY, INK, tint  # noqa: F401

QC, KC, VC, AC = BLUE, OCHRE, TEAL, PLUM
DARK = "#555555"
GHOST_FC, GHOST_EC = "#fbfbfb", "#dddddd"
CELL_EC = "#8a8a8a"
OUTG = "#d6d6d6"                     # output cells (activations: grey)
DIMTXT = "#b5b5b5"
REVIEW = "/private/tmp/claude-502/-Users-h-baker-Documents-repositories-dl-workshop-workspace/" \
         "bb0258ed-c39e-4a07-8682-7235d794cc15/scratchpad/fig-review"


# ---- the shared running example (numbers hand-tuned, rounded; everything shown is computed from these) ----
SRC = ["the", "court", "overturned", "the", "ban"]
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf"]
# encoder states h_1..h_5 and decoder states s_0..s_5 (row t' - 1 is the query for output word t'), d = 3.
# Keys = values = encoder states (no projections in the first attention figures).
ENC = np.array([[-0.1, 1.2, -0.3], [-1.0, -0.9, 0.1], [-1.5, -0.1, 1.2], [0.8, 0.9, 0.9], [-0.5, -0.6, 1.5]])
DEC = np.array([[-0.4, 1.1, -1.1], [-0.2, -1.3, -1.2], [-1.6, 0.2, 0.7], [1.3, 0.3, 0.8], [0.5, -1.3, 1.5],
                [-1.4, 0.3, 1.3]])
# self-attention example: "the court overturned the ban because it was unlawful", token vectors x_j (d = 4)
SENT = ["the", "court", "overturned", "the", "ban", "because", "it", "was", "unlawful"]
X9 = np.array([[0.2, 0.1, 0.1, 0.0], [1.0, 1.0, 0.2, 0.0], [0.1, 0.3, 0.6, 0.0], [0.2, 0.1, 0.1, 0.0],
               [1.0, 0.1, 1.0, 0.0], [0.0, 0.0, 0.1, 0.1], [0.3, 0.0, 0.0, 1.0], [0.0, 0.1, 0.1, 0.2],
               [0.1, 0.0, 1.0, 0.1]])
WQ = np.array([[0, 1], [0, 0], [2, 0], [2.5, 1.5]])      # d x d_k, d_k = 2
WK = np.array([[1, 0], [0, 0], [0, 1], [0, 0]])
WV = np.array([[0, 0.5], [1.5, 0], [1, 1.5], [0, 0]])    # d x d_v, d_v = 2 (shown sums add up exactly)


def softmax(z, axis=-1):
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def W(s):
    """Plain words in Computer Modern."""
    s = s.replace(",", "{,}").replace(" ", r"\ ").replace("-", r"}\text{-}\mathrm{")
    return rf"$\mathrm{{{s}}}$"


def it(s):
    """A word of the example sentence, italic."""
    return rf"$\mathit{{{s}}}$"


def num(v, nd=1):
    """A number as maths (proper minus sign); -0.0 shown as 0."""
    s = f"{v:.{nd}f}"
    if s.lstrip("-").strip("0.") == "":
        s = s.lstrip("-")
    return f"${s}$"


def tup(vals, nd=1):
    """A vector as a maths tuple, e.g. (-0.96, -0.18, 0.92), without binary-minus spacing."""
    return "(" + ", ".join(num(v, nd)[1:-1].replace("-", "{-}") for v in vals) + ")"


def pnum(v, nd=1):
    """A number for use inside a product: negatives in brackets."""
    s = num(v, nd)[1:-1]
    return f"({s})" if s.startswith("-") else s


def cell(c, x, y, w, h, fc, ec=CELL_EC, lw=1.6, z=2, ls="-", alpha=1.0):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls, alpha=alpha))


def ghost(c, x, y, w, h, z=2):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=GHOST_FC, ec=GHOST_EC, lw=1.2, ls=(0, (3, 3)), zorder=z))


def frame_box(c, x, y, w, h, color=INK, lw=4.5, z=6):
    c.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=color, lw=lw, zorder=z))


def matrix(c, x, y, M, cw, ch=None, color=GREY, t=0.3, nd=1, fs=17, shown=None, fills=None, dim=False,
           txtcol=INK, z=2):
    """Draw matrix M (rows down, columns across) with its numbers.
    shown: set of (i, j) drawn filled (others ghost); None = all.  fills: function (i, j) -> face colour."""
    ch = ch or cw
    M = np.atleast_2d(M)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            xx, yy = x + j * cw, y + i * ch
            if shown is not None and (i, j) not in shown:
                ghost(c, xx, yy, cw, ch, z=z)
                continue
            fc = fills(i, j) if fills else tint(color, t)
            if dim:
                fc = blend_white(fc, 0.55)
            cell(c, xx, yy, cw, ch, fc, ec="#c4c4c4" if dim else CELL_EC, z=z)
            if nd is not None:
                c.text(xx + cw / 2, yy + ch / 2, num(M[i, j], nd), fs=fs, color=DIMTXT if dim else txtcol, z=z + 4)


def blend_white(hexcol, t):
    """Mix an existing colour towards white by t (0 = unchanged)."""
    h = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((h + (255 - h) * t).astype(int))


def wfill(a, amax=1.0):
    """Face colour for an attention weight a (plum tint, never pure white)."""
    return tint(AC, 0.07 + 0.88 * min(a / amax, 1.0))


def wtext(a, amax=1.0):
    return "white" if a / amax > 0.55 else INK


def arr(c, p, q, color=ARROW, lw=3.4, head=24, rad=0.0, z=2, ls="-"):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter",
                                   connectionstyle=f"arc3,rad={rad}"))


def chip(c, cx, cy, w, h, label, ec="#9a9a9a", fc="#f2f2f2", fs=22, color=INK, lw=2.2, z=3):
    c.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=12",
                                  fc=fc, ec=ec, lw=lw, zorder=z))
    c.text(cx, cy, label, fs=fs, color=color, z=z + 3)


def progress(c, steps, cur, y, x0=None, w=None, fs=12.5):
    """Step bar in the house style of s2-collapse-matrix-anim (done = mid grey, current = dark)."""
    n = len(steps)
    w = w or min(300, (c.W - 120) / n)
    x0 = c.W / 2 - n * w / 2 if x0 is None else x0
    for i, lab in enumerate(steps):
        on, done = i == cur, i < cur
        col = "#4a4a4a" if on else ("#9a9a9a" if done else "#d9d9d9")
        c.ax.add_patch(Rectangle((x0 + i * w + 6, y), w - 12, 10, fc=col, ec="none", zorder=2))
        c.ax.text(x0 + i * w + w / 2, y + 36, f"{i + 1}  {lab}", fontsize=fs, ha="center", va="center",
                  family="DejaVu Sans", color="#111111" if on else "#9a9a9a",
                  fontweight="bold" if on else "normal")


class Anim:
    """Collects frames for one figure.  add(fn, ms) draws fn(c) on a fresh fixed canvas; key frames become
    numbered stills, every frame goes into the GIF."""

    def __init__(self, name, W, H, png_dpi=250, gif_dpi=95):
        self.name, self.W, self.H = name, W, H
        self.png_dpi, self.gif_dpi = png_dpi, gif_dpi
        self.gif, self.durs, self.stills = [], [], []

    def canvas(self):
        return Canvas(self.W, self.H)

    def add(self, fn, ms=1400, still=True):
        c = self.canvas()
        fn(c)
        if still:
            k = len(self.stills) + 1
            path = os.path.join(OUT, f"{self.name}-{k}.png")
            c.fig.savefig(path, dpi=self.png_dpi, facecolor="white")
            self.stills.append(path)
        buf = io.BytesIO()
        c.fig.savefig(buf, format="png", dpi=self.gif_dpi, facecolor="white")
        plt.close(c.fig)
        buf.seek(0)
        self.gif.append(Image.open(buf).convert("RGB"))
        self.durs.append(ms)

    def blend_to(self, fn, n=5, ms=70):
        """Cross-fade from the last GIF frame to fn's frame (GIF only)."""
        c = self.canvas()
        fn(c)
        buf = io.BytesIO()
        c.fig.savefig(buf, format="png", dpi=self.gif_dpi, facecolor="white")
        plt.close(c.fig)
        buf.seek(0)
        b = Image.open(buf).convert("RGB")
        a = self.gif[-1]
        for u in np.linspace(0, 1, n + 2)[1:-1]:
            self.gif.append(Image.blend(a, b, float(0.5 - 0.5 * np.cos(np.pi * u))))
            self.durs.append(ms)

    def static(self, fn, stem=None):
        c = self.canvas()
        fn(c)
        c.save(stem or self.name, OUT)

    def write_gif(self, name=None, frames=None, durs=None, last_hold=3200):
        frames = self.gif if frames is None else frames
        durs = list(self.durs if durs is None else durs)
        durs[-1] = max(durs[-1], last_hold)
        q = [f.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
        out = os.path.join(OUT, name or f"{self.name}.gif")
        q[0].save(out, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
        return out

    def sheet(self, cols=3, width=900):
        """Contact sheet of the stills, labelled with frame numbers (for review only)."""
        os.makedirs(REVIEW, exist_ok=True)
        ims = [Image.open(p).convert("RGB") for p in self.stills]
        s = width / ims[0].width
        tw, th = width, int(ims[0].height * s)
        rows = (len(ims) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (tw + 20) + 20, rows * (th + 60) + 20), "#e8e8e8")
        d = ImageDraw.Draw(sheet)
        try:
            f = ImageFont.truetype(os.path.join(__import__("matplotlib").get_data_path(), "fonts", "ttf",
                                                "DejaVuSans-Bold.ttf"), 30)
        except OSError:
            f = ImageFont.load_default()
        for k, im in enumerate(ims):
            r, q = divmod(k, cols)
            x, y = 20 + q * (tw + 20), 20 + r * (th + 60)
            sheet.paste(im.resize((tw, th), Image.LANCZOS), (x, y + 40))
            d.text((x, y), f"{self.name}-{k + 1}", fill="#333333", font=f)
        sheet.save(os.path.join(REVIEW, f"{self.name.replace('d2-s5-', '')}-sheet.png"))
