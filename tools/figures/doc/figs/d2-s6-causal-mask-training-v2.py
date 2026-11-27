"""d2-s6-causal-mask-training v2 (Henry, 2026-11-27: "add this step by step with click throughs between each ... also
add 'tokens' to col of tokens on the LHS, perhaps each in some sort of box ... to visually correspond with the 'is
scored on'"). The masked weights A read as training data, built one row per click:
  1      A (lower-triangular, numbers), the tokens down the left in boxes under 'tokens', the targets column empty
         (dashed boxes) under 'is scored on'
  2..6   row i: its token box, its row of A and its target box shaded and boxed in plum (highlight template: alpha
         0.22 + lw 5), the arrow drawn, the target filled, 'after <tokens 1..i>' beside it; earlier rows stay
  7      every row, nothing highlighted (= final build)
A, the sentence and the layout from d2-s6-causal-mask (training()), loaded as a module.
Writes d2-s6-causal-mask-training-v2-1..7.png, -final.png and .gif."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import Rectangle

spec = importlib.util.spec_from_file_location("cm", os.path.join(HERE, "d2-s6-causal-mask.py"))
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)
from d2_s6_common import Canvas, OUT, MUTED, INK, W, arr, rbox, snap, write_gif, tint, PLUM

S, n, SENT, A = cm.S, cm.n, cm.SENT, cm.A
TGT = SENT[1:] + ["."]
BW, BH = 290, 66
X0, Y0 = 520, 340                 # A's top-left
XL = X0 - 40 - BW / 2             # centre of the token boxes
XT = X0 + n * S + 330             # centre of the target boxes


def box(c, cx, y, label, live, filled=True):
    if live:
        rbox(c, cx, y, BW, BH, label, ec=PLUM, fc=tint(PLUM, 0.22), lw=5, fs=24, r=10)
    elif filled:
        rbox(c, cx, y, BW, BH, label, ec="#8a8a8a", fc="#f4f4f4", lw=2.6, fs=24, r=10)
    else:
        rbox(c, cx, y, BW, BH, None, ec="#c9c9c9", fc="white", lw=1.6, r=10, ls=(0, (3, 3)))


def draw(f):
    c = Canvas(2400, 1080)
    done = 0 if f == 1 else (f - 1 if f <= 6 else n)
    live = f - 2 if 2 <= f <= 6 else None
    cm.a_block(c, X0, Y0, n)
    for j, w in enumerate(SENT):                              # keys along the top
        c.ax.text(X0 + (j + .5) * S - 8, Y0 - 32, cm.tok(w), fontsize=22, ha="left", va="bottom", rotation=50,
                  rotation_mode="anchor", color=MUTED, zorder=7)
    c.text(XL, Y0 - 40, W("tokens"), fs=23, color=MUTED)
    c.text(XT, Y0 - 40, W("is scored on"), fs=23, color=MUTED)
    c.text(X0 + n * S / 2, Y0 + n * S + 52, W("what each position may see"), fs=22, color=MUTED)
    for i in range(n):
        y = Y0 + (i + .5) * S
        box(c, XL, y, cm.tok(SENT[i]), live == i)
        on = i < done
        box(c, XT, y, cm.tok(TGT[i]), live == i, filled=on)
        if on:
            arr(c, (X0 + n * S + 25, y), (XT - BW / 2 - 12, y), color=PLUM if live == i else "#7a7a7a", lw=3,
                head=22)
            seen = " ".join(SENT[:i + 1])
            c.text(XT + BW / 2 + 22, y, W("after ") + rf"$\mathit{{{seen.replace(' ', chr(92) + ' ')}}}$", fs=20,
                   color=MUTED, ha="left")
    if live is not None:
        y = Y0 + live * S
        c.ax.add_patch(Rectangle((X0, y), n * S, S, fc=PLUM, ec="none", alpha=0.22, zorder=9))
        c.ax.add_patch(Rectangle((X0, y), n * S, S, fc="none", ec=PLUM, lw=5, zorder=10))
    c.ax.set_ylim(1000, 70)
    c.fig.set_size_inches(c.W / 150, 930 / 150)
    return c


if __name__ == "__main__":
    name = "d2-s6-causal-mask-training-v2"
    frames = [snap(draw(f), f"{name}-{f}") for f in range(1, 8)]
    shutil.copy(os.path.join(OUT, f"{name}-7.png"), os.path.join(OUT, f"{name}-final.png"))
    write_gif(frames, [2200] * 6 + [5000], f"{name}.gif")
