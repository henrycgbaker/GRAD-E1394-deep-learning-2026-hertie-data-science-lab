"""Workshop map (Day 1 style) with the 'sequences & text' column highlighted.
Shared by the Day 2 session tabs (S5, S6 ...): Row 1 is the training loop every model
shares, Row 2 the architectures as inductive biases by data type, Row 3 the practice
layer that sits on top of pretrained models. Everything is grey except the highlighted
column (BLUE accent border, light blue tint, blue bold title, black inner text)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

ITAL = {"fontfamily": "cmti10"}  # Computer Modern italic (cmr10 has no italic face)
DOT = r" $\cdot$ "

HL = BLUE
W, H = 11.6, 8.1
fig, ax = canvas(W, H)
x0, x1 = 0.25, W - 0.25
pw = x1 - x0


def panel(y0, y1, title, *, edge=RULE, fill=PANEL, tcolor=GREY, lw=1.6, x=x0, w=pw):
    box(ax, x + w / 2, (y0 + y1) / 2, w, y1 - y0, edge=edge, fill=fill, lw=lw, radius=0.12, z=1)
    ax.text(x + 0.2, y1 - 0.28, title, ha="left", va="center", fontsize=BASE, color=tcolor,
            zorder=3, **BOLD)


def inner(cx, cy, w, h, s, *, edge=RULE, size=BASE - 1, ls="-", style=None, color=INK):
    box(ax, cx, cy, w, h, edge=edge, fill=WHITE, lw=1.4, radius=0.08, ls=ls, z=3)
    ax.text(cx, cy, s, ha="center", va="center", fontsize=size, color=color, zorder=4,
            **(ITAL if style == "italic" else {}))


# ---------------- Row 3 · the practice layer (top) ----------------
r3a, r3b = 5.75, 7.95
panel(r3a, r3b, "Row 3" + DOT + "the practice layer")
names = ["fine-tune" + DOT + "prompt" + DOT + "RAG", "evaluation", "uncertainty", "interpretability",
         "responsible use"]
widths = [2.75, 1.65, 1.65, 1.95, 2.05]
gap = (pw - 0.4 - sum(widths)) / (len(widths) - 1)
cx = x0 + 0.2
for n, w in zip(names, widths):
    inner(cx + w / 2, 7.05, w, 0.5, n)
    cx += w + gap
# band: pretrained models
box(ax, x0 + pw / 2, 6.17, pw - 0.4, 0.46, edge=RULE, fill=CELL, lw=1.2, radius=0.06, z=2)
ax.text(x0 + pw / 2, 6.17, "pretrained models on top of all of these", ha="center",
        va="center", fontsize=BASE - 1, color=GREY, zorder=3, **ITAL)

# ---------------- Row 2 · architectures (middle) ----------------
r2a, r2b = 2.75, 5.5
panel(r2a, r2b, "Row 2" + DOT + "architectures as inductive biases, by data type")
cols = [("tabular", False), ("spatial data & images", False), ("sequences & text", True)]
cw = (pw - 0.4 - 2 * 0.25) / 3
ctop, cbot = r2b - 0.55, r2a + 0.2
for k, (title, hl) in enumerate(cols):
    cxl = x0 + 0.2 + k * (cw + 0.25)
    ccx = cxl + cw / 2
    if hl:
        box(ax, ccx, (ctop + cbot) / 2, cw, ctop - cbot, edge=HL, fill=tint(HL, 0.14),
            lw=2.6, radius=0.1, z=2)
        ax.text(ccx, ctop - 0.3, title, ha="center", va="center", fontsize=BASE,
                color=HL, zorder=3, **BOLD)
    else:
        box(ax, ccx, (ctop + cbot) / 2, cw, ctop - cbot, edge=RULE, fill=WHITE, lw=1.4,
            radius=0.1, z=2)
        ax.text(ccx, ctop - 0.3, title, ha="center", va="center", fontsize=BASE,
                color=GREY, zorder=3, **BOLD)
    ib_w = cw - 0.6
    if k == 0:
        inner(ccx, 3.95, ib_w, 0.5, "MLP")
        ax.text(ccx, 3.3, "often not DL at all", ha="center", va="center",
                fontsize=BASE - 2, color=GREY, zorder=4, **ITAL)
    elif k == 1:
        inner(ccx, 3.95, ib_w, 0.5, "CNN" + DOT + "ViT")
    else:
        inner(ccx, 3.95, ib_w, 0.5, "attention" + DOT + "transformers")
        inner(ccx, 3.25, ib_w, 0.46, "RNN/LSTM $-$ history", ls=(0, (4, 3)),
              size=BASE - 2)

# ---------------- Row 1 · one loop (bottom) ----------------
r1a, r1b = 0.2, 2.5
panel(r1a, r1b, "Row 1" + DOT + "one loop, shared by everything")
# the loop: forward -> loss -> backward -> update -> (forward)
lx, ly = 2.6, 1.12
pts = {"forward": (lx - 1.3, ly + 0.38), "loss": (lx + 1.3, ly + 0.38),
       "backward": (lx + 1.3, ly - 0.5), "update": (lx - 1.3, ly - 0.5)}
for n, (px, py) in pts.items():
    inner(px, py, 1.45, 0.44, n, size=BASE - 1)
kw = dict(color=GREY, lw=1.6, head=12)
arrow(ax, (lx - 0.55, ly + 0.38), (lx + 0.55, ly + 0.38), **kw)
arrow(ax, (lx + 1.3, ly + 0.15), (lx + 1.3, ly - 0.27), **kw)
arrow(ax, (lx + 0.55, ly - 0.5), (lx - 0.55, ly - 0.5), **kw)
arrow(ax, (lx - 1.3, ly - 0.27), (lx - 1.3, ly + 0.15), **kw)
inner(6.2, ly - 0.06, 2.3, 0.5, "generalisation")
inner(9.35, ly - 0.06, 3.6, 0.5, "optimisers" + DOT + "init" + DOT + "regularisation")

save(fig, "s0_map_sequences")
