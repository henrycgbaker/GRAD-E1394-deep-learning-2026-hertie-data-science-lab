"""S6 · Two training stages: pretraining on raw text gives one general model; downstream
training adapts it (fine-tuning -> classifier; instructions + feedback -> chat assistant)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.6, 3.9)
yc = 1.75
label(ax, 3.1, 3.55, "1. pretraining", color=BLUE, size=BASE, **BOLD)
box(ax, 1.25, yc, 2.2, 0.95, edge=RULE, fill=PANEL, lw=1.6)
label(ax, 1.25, yc + 0.17, "raw text", size=BASE + 1)
label(ax, 1.25, yc - 0.2, "huge, no labels", color=GREY, size=SMALL)
arrow(ax, (2.4, yc), (3.05, yc))
accent_box(ax, 4.2, yc, 2.2, 0.95, color=BLUE)
label(ax, 4.2, yc + 0.17, "pretrained model", size=BASE + 1)
label(ax, 4.2, yc - 0.2, "has learned language", color=GREY, size=SMALL)
label(ax, 8.85, 3.55, "2. downstream", color=GREY, size=BASE, **BOLD)
for y, title, sub, col in [(2.75, "fine-tune on labelled examples", "a classifier, e.g. sentiment", TEAL),
                           (0.75, "train on instructions + feedback", "a chat assistant", PURPLE)]:
    box(ax, 8.85, y, 3.9, 0.95, edge=col, fill=tint(col, 0.1), lw=1.8)
    label(ax, 8.85, y + 0.17, title, size=BASE + 1)
    label(ax, 8.85, y - 0.2, r"$\rightarrow$ " + sub, color=GREY, size=SMALL)
    ax.plot([5.3, 6.0, 6.0], [yc + (0.15 if y > yc else -0.15), yc + (0.15 if y > yc else -0.15), y],
            color=GREY, lw=1.8, zorder=1, solid_capstyle="butt")
    arrow(ax, (6.0, y), (6.88, y))
label(ax, 1.25, 0.55, "trillions of tokens", color=GREY, size=SMALL)
label(ax, 1.25, 0.25, "done once, by a lab", color=GREY, size=SMALL)
save(fig, "s6_two_stages")
