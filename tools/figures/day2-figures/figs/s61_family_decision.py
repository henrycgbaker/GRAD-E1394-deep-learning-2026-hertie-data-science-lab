"""S6.1 · Which family for a thesis task: the rule of thumb as a three-question decision path.
Questions run down the left spine (grey outlines); each answer box on the right is the family
you pick. The encoder and decoder answers carry the accent; the 'not a transformer problem'
exit stays grey because it leaves the topic."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(9.6, 6.3)
qx, ax_ = 2.35, 7.0           # question column, answer column
QW, QH = 3.7, 0.78
AW, AH = 3.9, 0.78
ys = [5.5, 3.85, 2.2]          # question rows
final_y = 0.6

questions = [
    "text, or another sequence?",
    "labels and a fixed\nlabel set?",
    "output: a new text\nfrom a given input?",
]
answers = [
    ("no", "not a transformer problem\n(gradient boosting)", None),
    ("yes", "encoder: fine-tune\n(BERT family)", BLUE),
    ("yes", "encoder-decoder,\nor a decoder LLM", TEAL),
]
spine = ["yes", "no", "no"]

for k, (y, q) in enumerate(zip(ys, questions)):
    box(ax, qx, y, QW, QH, q, edge=INK, lw=1.8, size=BASE + 1)
    word, a, col = answers[k]
    if col:
        accent_box(ax, ax_, y, AW, AH, a, color=col, size=BASE + 1)
    else:
        box(ax, ax_, y, AW, AH, a, edge="#a0a0a0", lw=1.6, size=BASE + 1, text=GREY)
    arrow(ax, (qx + QW / 2, y), (ax_ - AW / 2, y), color=GREY)
    label(ax, (qx + QW / 2 + ax_ - AW / 2) / 2, y + 0.2, word, size=SMALL, color=GREY)
    y_next = ys[k + 1] if k + 1 < len(ys) else final_y
    h_next = QH if k + 1 < len(ys) else AH
    arrow(ax, (qx, y - QH / 2), (qx, y_next + h_next / 2), color=GREY)
    label(ax, qx + 0.14, (y - QH / 2 + y_next + h_next / 2) / 2, spine[k], size=SMALL,
          color=GREY, ha="left")

accent_box(ax, qx, final_y, QW, AH, "decoder: prompt an LLM,\nvalidate on a sample",
           color=PURPLE, size=BASE + 1)

save(fig, "s61_family_decision")
