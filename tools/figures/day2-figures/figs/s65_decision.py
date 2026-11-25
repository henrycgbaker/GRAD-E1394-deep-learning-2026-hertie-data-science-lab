"""S6.5 · Prompt, RAG or fine-tune: what each one changes. Prompting and RAG change the
input; only fine-tuning changes the weights. Cost in data, compute and effort rises
left to right. Redraw of the widget 'Prompting and RAG change the input; only
fine-tuning changes the weights'."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.0, 5.0)
W, H = 3.0, 1.0
xs = [1.7, 5.5, 9.3]
yi, yw = 3.55, 1.85
cols = [
    ("prompt", "instruction + 0 to 20 examples", "unchanged", "fixes: task format", "in"),
    ("RAG", "prompt + your document chunks", "unchanged", "fixes: missing knowledge", "in"),
    ("fine-tune", "the item", "trained on your labels", "fixes: consistency at scale", "w"),
]
ACC = BLUE
for x, (name, inp, wt, fixes, which) in zip(xs, cols):
    label(ax, x, 4.5, name, size=BASE + 4)
    # input
    if which == "in":
        accent_box(ax, x, yi, W, H, color=ACC, lw=2.6)
    else:
        box(ax, x, yi, W, H, edge="#a0a0a0", lw=1.8)
    label(ax, x, yi + 0.2, "input", size=BASE + 1)
    label(ax, x, yi - 0.2, inp, color=ACC if which == "in" else GREY, size=SMALL)
    arrow(ax, (x, yi - H / 2), (x, yw + H / 2), color=GREY)
    # weights
    if which == "w":
        accent_box(ax, x, yw, W, H, color=ACC, lw=2.6)
    else:
        box(ax, x, yw, W, H, edge="#a0a0a0", lw=1.8)
    label(ax, x, yw + 0.2, "weights", size=BASE + 1)
    label(ax, x, yw - 0.2, wt, color=ACC if which == "w" else GREY, size=SMALL)
    label(ax, x, 0.98, fixes, color=GREY, size=SMALL)

# cost arrow
arrow(ax, (0.2, 0.4), (10.8, 0.4), color=INK, lw=2.0)
label(ax, 5.5, 0.12, "cost in data, compute and effort", color=GREY, size=SMALL)

save(fig, "s65_decision")
