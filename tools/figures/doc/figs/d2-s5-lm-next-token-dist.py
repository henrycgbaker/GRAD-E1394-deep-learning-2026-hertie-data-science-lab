"""d2-s5-lm-next-token-dist: "A language model predicts the next token" (S5 part B).
  -1  the text so far, the court overturned the, then an empty slot (dashed box, ?) -> a plain box "language model"
  -2  + p over the vocabulary, a horizontal bar chart in the style of d2-s5-generation-loop's box: ban 0.41,
      ruling 0.22, decision 0.15, law 0.08, verdict 0.05, a vdots row (the rest of the vocabulary), banana 0.0001;
      a muted bracket beside it: V rows, one class per token
  -3  + the true next token: the slot shows ban (bold), the ban bar dark and the others light grey
  -4  + under the chart the loss, -log 0.41 = 0.89 (cross-entropy, label = the next token in the text)
The probabilities are hand-specified (an illustration, not a trained model); the five named words sum to 0.91, the
rest of the vocabulary shares 0.09. d2-s5-lm-next-token-dist.gif plays them; d2-s5-lm-next-token-dist.png = frame 4.
Colours: ink and greys only (the model is a plain box; the label's bar dark, as the picked bar in
d2-s5-generation-loop)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, W, T, rbox, arr, snap, write_gif

NAME = "d2-s5-lm-next-token-dist"
ROWS = [("ban", 0.41), ("ruling", 0.22), ("decision", 0.15), ("law", 0.08), ("verdict", 0.05), (None, None),
        ("banana", 0.0001)]
assert sum(v for _, v in ROWS if v) < 1
LOSS = -np.log(0.41)
assert f"{LOSS:.2f}" == "0.89"

CW, CH = 2760, 920
YC = 390                                      # centre line of the left part
X_TXT = 40
SLOT_X, SLOT_W, SLOT_H = 836, 190, 104
XM, WM, HM = 1335, 320, 172                   # language model box
BX0, BY0, BX1, BY1 = 1650, 40, 2400, 740      # the distribution box
XL = BX0 + 270                                # bars start (words right-aligned to its left)
L = 800                                       # bar length for p = 1
Y0, DY = BY0 + 150, 80
Y_LOSS = BY1 + 70


def Tc(s):
    """T() with properly spaced colons and semicolons."""
    return T(s).replace("{:}", r"}\text{:}\mathrm{").replace(";", r"}\text{;}\mathrm{")


def draw(k):
    c = Canvas(CW, CH)
    # the text so far, and the empty slot
    c.text(X_TXT, YC, W("the court overturned the"), fs=34, ha="left")
    c.ax.add_patch(FancyBboxPatch((SLOT_X, YC - SLOT_H / 2), SLOT_W, SLOT_H, boxstyle="round,pad=0,rounding_size=16",
                                  fc="white", ec="#8a8a8a", lw=2.8, ls=(0, (5, 4)), zorder=3))
    sx = SLOT_X + SLOT_W / 2
    if k >= 3:
        c.text(sx, YC, W("ban", bf=True), fs=34)
    else:
        c.text(sx, YC, r"$?$", fs=36, color=MUTED)
    arr(c, (SLOT_X + SLOT_W + 18, YC), (XM - WM / 2 - 14, YC), color="#8a8a8a", lw=3.4, head=26)
    rbox(c, XM, YC, WM, HM, None, ec=INK, lw=3.4, r=16)
    c.text(XM, YC - 31, W("language"), fs=31)
    c.text(XM, YC + 33, W("model"), fs=31)
    if k >= 2:
        arr(c, (XM + WM / 2 + 12, YC), (BX0 - 16, YC), color="#8a8a8a", lw=3.4, head=26)
        c.ax.add_patch(FancyBboxPatch((BX0, BY0), BX1 - BX0, BY1 - BY0, boxstyle="round,pad=0,rounding_size=22",
                                      fc="white", ec="#8a8a8a", lw=3, zorder=1))
        c.text((BX0 + BX1) / 2, BY0 + 64, r"$p$" + W(" over the vocabulary"), fs=30)
        for i, (w, v) in enumerate(ROWS):
            y = Y0 + i * DY
            if w is None:
                c.text(XL - 70, y - 4, r"$\vdots$", fs=28, color=DARK)
                continue
            lab = k >= 3 and i == 0
            fc = "#9a9a9a" if k < 3 else ("#3a3a3a" if lab else "#cfcfcf")
            c.text(XL - 22, y, W(w, bf=lab), fs=28, ha="right", color=INK if (k < 3 or lab) else DARK)
            c.ax.add_patch(Rectangle((XL, y - 22), max(v * L, 3), 44, fc=fc, ec="none", zorder=3))
            c.text(XL + max(v * L, 3) + 14, y, rf"${v:g}$" if v < 0.01 else rf"${v:.2f}$", fs=26, ha="left",
                   color=INK if (k < 3 or lab) else DARK)
        # V rows: a muted bracket beside the chart
        xb, ya, yb = BX1 + 30, Y0 - 30, Y0 + (len(ROWS) - 1) * DY + 30
        c.ax.plot([xb, xb + 16, xb + 16, xb], [ya, ya, yb, yb], color="#9a9a9a", lw=2.2, zorder=2,
                  solid_capstyle="butt")
        for j, s in enumerate(("$V$ rows:", "one class", "per token")):
            c.text(xb + 46, (ya + yb) / 2 + (j - 1) * 50, Tc(s), fs=25, color=MUTED, ha="left")
    if k >= 4:
        cx = (BX0 + BX1) / 2
        c.text(cx, Y_LOSS, rf"$\mathrm{{loss}} = -\log\,0.41 = {LOSS:.2f}$", fs=30)
        c.text(cx, Y_LOSS + 58, Tc("(cross-entropy; label: the next token in the text)"), fs=24, color=MUTED)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4)]
    draw(4).save(NAME, OUT)
    write_gif(frames, [2600, 2600, 2800, 4500], f"{NAME}.gif")
    print(NAME)
