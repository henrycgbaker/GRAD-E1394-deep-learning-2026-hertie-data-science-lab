"""Local helpers for the S5 language-modelling figures (d2-s5-lm-*). Not shared with other sessions.
A toy corpus of three documents as one token stream, and a row-of-boxes drawing helper."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, LIGHT, LIGHT_FILL, BLUE, tint, rbox, arr, W, snap, write_gif  # noqa: F401

DOCS = [["the", "court", "overturned", "the", "ban"], ["the", "minister", "resigned"], ["the", "court", "ruled"]]
STREAM = [w for d in DOCS for w in d + ["<eos>"]]         # 14 tokens, documents joined by <eos>
T = 6                                                     # toy context length (128 to 2,048 in practice)
BW, GAP, X0 = 185, 12, 60                                 # token box width, gap, left edge
CW = 2 * X0 + len(STREAM) * BW + (len(STREAM) - 1) * GAP


def xc(i):
    """Centre x of token slot i."""
    return X0 + i * (BW + GAP) + BW / 2


def tok(w):
    return r"$\langle\mathrm{eos}\rangle$" if w == "<eos>" else W(w)


def token_box(c, i, y, word=None, ec=INK, fc="white", lw=3.2, color=INK, fs=17, ls="-", h=84):
    word = STREAM[i] if word is None else word
    rbox(c, xc(i), y, BW, h, tok(word) if word != "???" else r"$\mathbf{???}$", ec=ec,
         fc=LIGHT_FILL if word == "<eos>" and fc == "white" else fc, lw=lw, fs=fs, r=12, color=color, ls=ls)


def window(c, i0, i1, y, h=118, ec=BLUE, lw=5.0, fc="none", ls="-", z=2):
    """Outline around token slots i0..i1 (inclusive)."""
    from matplotlib.patches import FancyBboxPatch
    x0, x1 = xc(i0) - BW / 2 - 5, xc(i1) + BW / 2 + 5
    c.ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=18", fc=fc,
                                  ec=ec, lw=lw, zorder=z, ls=ls))
    return (x0 + x1) / 2
