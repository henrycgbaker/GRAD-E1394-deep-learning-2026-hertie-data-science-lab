"""d2-s7-three-masks: three things called a mask, side by side in one grammar.
Each panel shows the attention grid of one text (rows are queries, columns are keys; plum = may attend,
hatched = -inf before the softmax, so weight 0) and says where the mask acts, in which models, and when.
  padding mask   "the court overturned the ban [PAD]": the [PAD] key column is -inf in every row  (inside attention)
  causal mask    "the court overturned the ban": every key to the right of the diagonal is -inf     (inside attention)
  [MASK] token   "the court overturned the [MASK]": nothing in the grid is -inf, every token sees every
                 token; the input itself has a word hidden for the model to predict (ban)          (in the input)
The two left panels are patterns of -inf inside attention; the right one is a change to the input text.
Frames (one canvas): -1 padding mask, -2 + causal mask, -3 + [MASK] token (= the full figure).
Colours (S6 grammar): attention PLUM tints, masked cells hatched pale grey as in d2-s7-padding-mask, data grey."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, C_A, tint, W, T, rbox, snap, write_gif

MASKC = "#f0f0f0"
FAINT = "#b5b5b5"
CW, CH = 2840, 1250
S = 80                                   # grid cell
GY = 420                                 # grid top
CX = [470, 1400, 2410]                   # panel centres


def tok(w):
    if w.startswith("["):
        return W(w.replace("[", "{[}").replace("]", "{]}"))
    return rf"$\mathit{{{w}}}$"


def hatch(c, x, y, w, h, z=3):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=MASKC, ec="#d2d2d2", lw=0, hatch="//", zorder=z))
    c.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="white", lw=3, zorder=z + 1))


def panel(c, cx, toks, blocked, title, where, inside, cap, models, when, faint_rows=(), boxed=()):
    n = len(toks)
    x0 = cx - n * S / 2 + 70                 # leave room for the row labels on the left
    c.text(cx, 62, W(title, bf=True) if not title.startswith("[") else
           r"$\mathbf{[MASK]}\ \mathbf{token}$", fs=36)
    # where it acts: a pill
    col = C_A if inside else DARK
    rbox(c, cx, 140, 430, 66, ec=col, fc=tint(C_A, .12) if inside else "#f1f1f1", lw=3, r=30)
    c.text(cx, 140, W(where), fs=28, color=INK)
    for i in range(n):
        for j in range(n):
            x, y = x0 + j * S, GY + i * S
            if blocked[i, j]:
                hatch(c, x + 2, y + 2, S - 4, S - 4)
            else:
                fc = tint(C_A, .18) if i in faint_rows else tint(C_A, .42)
                c.ax.add_patch(Rectangle((x, y), S, S, fc=fc, ec="white", lw=3, zorder=2))
    for k, w in enumerate(toks):
        faint = k in faint_rows
        lab = r"$\mathbf{[MASK]}$" if k in boxed else tok(w)
        c.text(x0 - 26, GY + (k + .5) * S, lab, fs=27, ha="right", color=FAINT if faint else INK)
        c.ax.text(x0 + (k + .5) * S - 6, GY - 14, tok(w), fontsize=25, ha="left", va="bottom", rotation=55,
                  rotation_mode="anchor", color=FAINT if faint else MUTED, zorder=7)
    if not inside:                           # the input text is where it acts: outline the token column
        c.ax.add_patch(FancyBboxPatch((x0 - 316, GY - 6), 300, n * S + 12, boxstyle="round,pad=0,rounding_size=12",
                                      fc="none", ec=DARK, lw=4, zorder=8))
    if inside:                               # the grid is where it acts
        c.ax.add_patch(Rectangle((x0 - 6, GY - 6), n * S + 12, n * S + 12, fc="none", ec=C_A, lw=4, zorder=6))
    yb = GY + 6 * S + 60
    c.text(cx, yb, T(cap), fs=27, color=DARK)
    c.text(cx - 350, yb + 130, W("models"), fs=27, color=MUTED, ha="left")
    c.text(cx - 350, yb + 200, W("when"), fs=27, color=MUTED, ha="left")
    c.text(cx - 140, yb + 130, W(models), fs=27, ha="left")
    c.text(cx - 140, yb + 200, W(when), fs=27, ha="left")


def draw(k):
    c = Canvas(CW, CH)
    pad_t = ["the", "court", "overturned", "the", "ban", "[PAD]"]
    pad = np.zeros((6, 6), bool)
    pad[:, 5] = True
    panel(c, CX[0], pad_t, pad, "padding mask", "inside attention", True, "$-\\infty$ on the padding key",
          "every model", "always, when batched", faint_rows=(5,))
    if k >= 1:
        cau_t = ["the", "court", "overturned", "the", "ban"]
        cau = np.triu(np.ones((5, 5), bool), 1)
        panel(c, CX[1], cau_t, cau, "causal mask", "inside attention", True, "$-\\infty$ on future keys",
              "decoders", "always, training and use")
    if k >= 2:
        msk_t = ["the", "court", "overturned", "the", "[MASK]"]
        panel(c, CX[2], msk_t, np.zeros((5, 5), bool), "[MASK]", "in the input", False,
              "no $-\\infty$; $\\mathit{ban}$ hidden in the text", "encoders", "pretraining only", boxed=(4,))
        xd = 1900
        c.ax.plot([xd, xd], [40, CH - 40], color="#d6d6d6", lw=2.6, ls=(0, (6, 6)), zorder=0)
    return c


if __name__ == "__main__":
    name = "d2-s7-three-masks"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(3)]
    write_gif(frames, [2600, 2600, 4500], f"{name}.gif")
    draw(2).save(name, OUT)
