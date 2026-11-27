"""S6.5 · How a chat model is made: pretraining -> SFT -> preference tuning, and the
model each stage hands on (base, instruction-tuned, chat). Redraw of the widget
'A chat model is a base model plus two cheaper post-training stages'."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.0, 4.3)
W, Hs, Hm = 3.0, 1.45, 0.95
xs = [1.7, 5.5, 9.3]
ys, ym = 3.2, 0.75

stages = [
    (r"1 $\cdot$ pretraining", "predict the next token", "trillions of tokens, no labels"),
    (r"2 $\cdot$ supervised fine-tuning", "(prompt, response) pairs", "loss on the response only"),
    (r"3 $\cdot$ preference tuning", "better of two answers", r"RLHF or DPO; KL to SFT"),
]
models = [("base model", "continues text"),
          ("instruction-tuned", "follows instructions"),
          ("chat model", "what the apps expose")]

for i, (x, (t, a, b)) in enumerate(zip(xs, stages)):
    box(ax, x, ys, W, Hs, edge="#a0a0a0", lw=1.8)
    label(ax, x, ys + 0.42, t, size=BASE + 1)
    label(ax, x, ys - 0.08, a, color=GREY, size=SMALL)
    label(ax, x, ys - 0.42, b, color=GREY, size=SMALL)
    if i < 2:
        arrow(ax, (x + W / 2, ys), (xs[i + 1] - W / 2, ys), color=GREY)
    arrow(ax, (x, ys - Hs / 2), (x, ym + Hm / 2), color=GREY)
    name, line_ = models[i]
    if i == 2:
        accent_box(ax, x, ym, W, Hm, color=BLUE, lw=2.6)
    else:
        box(ax, x, ym, W, Hm, edge=INK, lw=2.6)
    label(ax, x, ym + 0.17, name, size=BASE + 2)
    label(ax, x, ym - 0.22, line_, color=GREY, size=SMALL)

# compute share, quietly, under the stage row
label(ax, xs[0], 4.2, "90 to 99% of the compute", color=RED, size=SMALL)
label(ax, (xs[1] + xs[2]) / 2, 4.2, "a small share of the compute", color=GREY, size=SMALL)

save(fig, "s65_post_training")
