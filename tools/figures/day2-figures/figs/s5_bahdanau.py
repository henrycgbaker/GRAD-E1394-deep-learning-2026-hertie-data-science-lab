"""S5 · Bahdanau attention, first output step of "I love cats" -> "J'aime les chats".
1 score: the decoder state s_0 is scored against every encoder state h (e = 1.2, 2.8, 0.5);
2 softmax: scores become weights alpha that sum to 1 (0.15, 0.77, 0.08);
3 weighted sum: c_1 = sum alpha h, mostly h_love (line widths follow alpha).
Attention is TEAL; the column that wins ("love") carries the accent."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from dlstyle import *

fig, ax = canvas(10.0, 5.6)
xs = [4.0, 5.9, 7.8]
words = [r"\mathrm{I}", r"\mathrm{love}", r"\mathrm{cats}"]
e = [1.2, 2.8, 0.5]
a = np.exp(e) / np.exp(e).sum()           # 0.155, 0.768, 0.077
shown = ["0.15", "0.77", "0.08"]           # as in the text (rounded so they sum to 1)
win = 1
yH, yE, yS, yB, yC = 5.0, 3.9, 3.1, 1.7, 0.45

# step labels
for y, s in [(yE, r"1 $\cdot$ score"), (yS + 0.0, r"2 $\cdot$ softmax"),
             (yC, r"3 $\cdot$ weighted sum")]:
    ax.text(0.2, y, s, ha="left", va="center", fontsize=BASE, **BOLD)
label(ax, 0.2, yH, "encoder states", color=GREY, size=SMALL, ha="left")

# encoder states and scores
for k, (x, w) in enumerate(zip(xs, words)):
    on = k == win
    if on:
        accent_box(ax, x, yH, 1.2, 0.56, rf"$h_{{{w}}}$", color=TEAL, size=BASE + 2)
    else:
        box(ax, x, yH, 1.2, 0.56, rf"$h_{{{w}}}$", edge=INK, lw=1.8, size=BASE + 2)
    arrow(ax, (x, yH - 0.28), (x, yE + 0.22), color=TEAL if on else GREY,
          lw=2.2 if on else 1.4, head=12)
    box(ax, x, yE, 1.15, 0.42, rf"$e = {e[k]}$", edge=TEAL if on else GREY,
        fill=tint(TEAL, 0.12) if on else WHITE, lw=2.0 if on else 1.3, size=BASE,
        radius=0.2)
    arrow(ax, (x, yE - 0.21), (x, yS + 0.2), color=GREY, lw=1.4, head=12)

# decoder state s0 compared with every h (dashed)
box(ax, 2.2, yE, 1.15, 0.62, r"$s_0$", edge=INK, lw=1.8, size=BASE + 3)
yd = 4.45
line(ax, [2.2, 2.2], [yE + 0.31, yd], color=GREY, lw=1.2, ls=(0, (4, 3)))
line(ax, [2.2, xs[-1] - 0.45], [yd, yd], color=GREY, lw=1.2, ls=(0, (4, 3)))
for x in xs:
    arrow(ax, (x - 0.45, yd), (x - 0.45, yE + 0.21), color=GREY, lw=1.2, head=10,
          ls=(0, (4, 3)))

# softmax band
box(ax, 5.9, yS, 4.9, 0.38, r"softmax:  $\alpha_t = \exp(e_t)\, /\, \Sigma_s \exp(e_s)$", edge=RULE,
    fill=PANEL, lw=1.2, size=SMALL + 1)

# weight bars
base, scale = yB - 0.35, 1.1
line(ax, [3.2, 8.6], [base, base], color=RULE, lw=1.0)
for k, x in enumerate(xs):
    on = k == win
    hgt = a[k] * scale
    ax.add_patch(Rectangle((x - 0.32, base), 0.64, hgt, fc=TEAL if on else RULE,
                           ec="none", zorder=2))
    label(ax, x, base + hgt + 0.2, rf"$\alpha = {shown[k]}$",
          color=TEAL if on else GREY, size=SMALL + 1)

# weighted sum: line widths follow alpha
for k, x in enumerate(xs):
    on = k == win
    line(ax, [x, 5.9 + (x - 5.9) * 0.35], [base, yC + 0.3], color=TEAL if on else RULE,
         lw=1 + 10 * a[k])
accent_box(ax, 5.9, yC, 1.75, 0.6, r"$c_1 = \Sigma_t\, \alpha_t h_t$", color=TEAL,
           size=BASE + 1)
arrow(ax, (5.9 + 0.88, yC), (8.2, yC), color=GREY, lw=1.6, head=14)
box(ax, 9.0, yC, 1.45, 0.6, r"J'aime", edge=INK, lw=1.8, size=BASE + 2)

save(fig, "s5_bahdanau")
