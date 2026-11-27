"""S6.5 · New intuition figure: the SFT loss mask. One chat example as a token strip:
system and user tokens are fed in as context but carry no loss (label -100); only the
assistant's response tokens are scored by the next-token loss."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

toks = [("<system>", "p"), ("Classify", "p"), ("the", "p"), ("domain", "p"),
        ("<user>", "p"), ("Cut", "p"), ("taxes", "p"), ("now", "p"),
        ("<assistant>", "p"), ("economy", "r"), ("<end>", "r")]
w = [1.25, 1.0, 0.62, 0.9, 0.95, 0.62, 0.8, 0.66, 1.45, 1.1, 0.85]
gap = 0.08
total = sum(w) + gap * (len(w) - 1)
fig, ax = canvas(total + 2.3, 2.7)
x = 1.95
y_tok, y_lab = 1.75, 0.85
label(ax, 0.2, y_tok, "input", ha="left", size=BASE)
label(ax, 0.2, y_lab, "label", ha="left", size=BASE)
for (t, kind), wi in zip(toks, w):
    cx = x + wi / 2
    special = t.startswith("<")
    txt = t.replace("<", r"$\langle$").replace(">", r"$\rangle$")
    if kind == "p":
        box(ax, cx, y_tok, wi, 0.55, txt, edge="#a0a0a0", fill=PANEL, lw=1.4,
            size=SMALL, text=GREY if special else INK, radius=0.05)
        label(ax, cx, y_lab, r"$-100$", color=GREY, size=SMALL)
    else:
        accent_box(ax, cx, y_tok, wi, 0.55, txt, color=BLUE, size=SMALL, radius=0.05,
                   text=INK)
        label(ax, cx, y_lab, "scored", color=BLUE, size=SMALL)
    x += wi + gap

# brackets under the label row
xs = 1.95
xp_end = xs + sum(w[:9]) + gap * 8
xr0 = xp_end + gap
xr1 = xs + total
yb = 0.45
line(ax, [xs, xs, xp_end, xp_end], [yb + 0.1, yb, yb, yb + 0.1], color=GREY, lw=1.6)
label(ax, (xs + xp_end) / 2, yb - 0.25, "prompt: context only, no loss", color=GREY, size=SMALL)
line(ax, [xr0, xr0, xr1, xr1], [yb + 0.1, yb, yb, yb + 0.1], color=BLUE, lw=2.0)
label(ax, (xr0 + xr1) / 2, yb - 0.25, "response: loss", color=BLUE, size=SMALL)

save(fig, "s65_sft_mask")
