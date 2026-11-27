"""S6 · Multi-head attention: h narrow heads run side by side on the same X, each with its
own W^Q_i, W^K_i, W^V_i and so its own notion of 'relevant' (e.g. it -> amendment,
rejected -> committee); their n x d_k outputs are concatenated and mixed by W^O back to
n x d. BERT-base: d = 768, h = 12, d_k = 64. Attention in teal."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(12.2, 5.2)
cy = 2.5
hx, hw, hh = 4.45, 2.9, 0.85
heads = [(4.35, r"head$_1$", r"$n \times 64$", "it  $\\rightarrow$  amendment"),
         (3.05, r"head$_2$", r"$n \times 64$", "rejected  $\\rightarrow$  committee"),
         (0.75, r"head$_{12}$", r"$n \times 64$", r"own $W^Q_{12}, W^K_{12}, W^V_{12}$")]

box(ax, 1.05, cy, 1.6, 0.95, "", edge=INK, lw=2.0)
label(ax, 1.05, cy + 0.15, r"$X$", size=BASE + 3)
label(ax, 1.05, cy - 0.22, r"$n \times 768$", color=GREY, size=SMALL + 1)

for y, name, dims, link in heads:
    arrow(ax, (1.85, cy), (hx - hw / 2 - 0.05, y), color=GREY, lw=1.5)
    accent_box(ax, hx, y, hw, hh, "", color=TEAL)
    label(ax, hx, y + 0.17, f"{name}   {dims}", size=BASE)
    label(ax, hx, y - 0.2, link, color=GREY, size=SMALL)
    arrow(ax, (hx + hw / 2 + 0.05, y), (7.35, cy), color=GREY, lw=1.5)
label(ax, hx, 1.9, r"$\vdots$", color=GREY, size=BASE + 2)

box(ax, 8.25, cy, 1.8, 0.95, "", edge=INK, lw=2.0)
label(ax, 8.25, cy + 0.15, r"concat, $W^O$", size=BASE)
label(ax, 8.25, cy - 0.22, r"$12 \times 64 = 768$", color=GREY, size=SMALL)
arrow(ax, (9.2, cy), (9.95, cy), color=GREY, lw=1.8)
box(ax, 10.95, cy, 1.8, 0.95, "", edge=INK, lw=2.0)
label(ax, 10.95, cy + 0.15, r"MHA$(X)$", size=BASE + 1)
label(ax, 10.95, cy - 0.22, r"$n \times 768$", color=GREY, size=SMALL + 1)

save(fig, "s6_multihead")
