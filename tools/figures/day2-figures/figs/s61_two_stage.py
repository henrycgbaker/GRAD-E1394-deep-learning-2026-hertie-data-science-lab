"""S6.1 · The two-stage workflow: someone else pretrains once on a huge general corpus and
publishes a checkpoint; you adapt that checkpoint to your task. The four ways to adapt are
stacked from most to least change to the model's weights (fine-tune all, LoRA, prompt, RAG).
Pretraining (the expensive stage you skip) is greyed; the checkpoint is the hand-over (GOLD);
the adaptation options are the part you do (BLUE when weights change, grey outline when not)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(12.6, 5.0)

# stage labels
label(ax, 2.55, 4.7, "1. pretrain", size=BASE + 2, **BOLD)
label(ax, 2.55, 4.33, "someone else, once", size=SMALL, color=GREY)
label(ax, 10.05, 4.7, "2. adapt", size=BASE + 2, **BOLD)
label(ax, 10.05, 4.33, "you, on your data", size=SMALL, color=GREY)
ax.plot([5.55, 5.55], [0.55, 4.85], color=RULE, lw=1.0, ls=(0, (4, 3)))

# stage 1
yc = 2.45
box(ax, 1.25, yc, 1.9, 1.0, "general\ncorpus", edge="#a0a0a0", size=BASE + 1)
label(ax, 1.25, yc - 0.8, "trillions of tokens", size=SMALL, color=GREY)
arrow(ax, (2.2, yc), (2.95, yc), color=GREY)
box(ax, 3.9, yc, 1.9, 1.0, "pretrain", edge="#a0a0a0", size=BASE + 1)
label(ax, 3.9, yc - 0.8, "weeks, thousands\nof GPUs", size=SMALL, color=GREY)
arrow(ax, (4.85, yc), (5.85, yc), color=GREY)

# hand-over: the checkpoint
accent_box(ax, 6.85, yc, 1.9, 1.0, "checkpoint", color=GOLD, size=BASE + 1)
label(ax, 6.85, yc - 0.8, "download", size=SMALL, color=GREY)

# stage 2: the four options, most change at the top
opts = [
    ("fine-tune all weights", BLUE),
    ("LoRA: train a few added weights", BLUE),
    ("prompt: instructions + examples", None),
    ("RAG: retrieve documents, then prompt", None),
]
ox, OW, OH = 10.05, 3.9, 0.62
oys = [3.65, 2.9, 1.95, 1.2]
for (txt, col), oy in zip(opts, oys):
    if col:
        accent_box(ax, ox, oy, OW, OH, txt, color=col, size=BASE)
    else:
        box(ax, ox, oy, OW, OH, txt, edge="#a0a0a0", size=BASE)
    arrow(ax, (7.8, yc), (ox - OW / 2 - 0.05, oy), color=GREY, lw=1.4, head=11)

# brace for "weights change" / "weights frozen"
def side(y0, y1, text, color):
    x = ox + OW / 2 + 0.15
    ax.plot([x, x + 0.12, x + 0.12, x], [y0, y0, y1, y1], color=color, lw=1.6)
    label(ax, x + 0.25, (y0 + y1) / 2, text, size=SMALL, color=color, ha="left")

side(oys[0] + OH / 2, oys[1] - OH / 2, "weights\nchange", BLUE)
side(oys[2] + OH / 2, oys[3] - OH / 2, "weights\nfrozen", GREY)

save(fig, "s61_two_stage")
