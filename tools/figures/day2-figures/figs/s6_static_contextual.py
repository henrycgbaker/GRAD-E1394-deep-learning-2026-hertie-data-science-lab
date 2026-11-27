"""S6 · Static vs contextual embeddings, as a 2-D sketch of a 768-dimensional space.
Left: a row of E (static; blue) gives 'bank' one vector whatever the sentence, so it sits
between its two senses. Right: after the transformer blocks (attention; teal) 'bank' in
'river bank' lands near river and shore, and in 'bank loan' near money and loan.
Positions are illustrative."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.6, 4.9)
nbrs = {"river": (0.75, 3.05), "shore": (1.2, 2.45), "money": (3.4, 0.95), "loan": (3.75, 1.8)}


def panel(x0, title, sub):
    box(ax, x0 + 2.25, 2.0, 4.5, 3.2, edge=RULE, lw=1.4, radius=0.12, z=0)
    label(ax, x0 + 2.25, 4.45, title, size=BASE + 1)
    label(ax, x0 + 2.25, 4.0, sub, color=GREY, size=SMALL + 1)
    for w, (x, y) in nbrs.items():
        dot(ax, x0 + x, y, color=GREY, r=0.075)
        label(ax, x0 + x, y + 0.27, w, color=GREY, size=SMALL + 1)


panel(0.2, "static: one vector per word", r"a row of $E$ (word2vec, GloVe)")
dot(ax, 0.2 + 2.25, 2.1, color=BLUE, r=0.13)
label(ax, 0.2 + 2.25, 1.75, "bank", size=BASE + 1, **BOLD)
label(ax, 0.2 + 2.25, 1.42, "(both sentences)", color=GREY, size=SMALL)

arrow(ax, (4.95, 2.0), (6.55, 2.0), color=GREY, lw=1.8)
label(ax, 5.75, 2.3, "blocks", color=GREY, size=SMALL + 1)

x1 = 6.9
panel(x1, "contextual: one vector per use", "a row of the transformer's output")
for (x, y), sub, ha, dx in (((1.6, 3.05), "``river bank''", "left", 0.2),
                            ((2.85, 1.6), "``bank loan''", "right", -0.2)):
    dot(ax, x1 + x, y, color=TEAL, r=0.13)
    label(ax, x1 + x + dx, y + 0.12, "bank", size=BASE + 1, ha=ha, **BOLD)
    label(ax, x1 + x + dx, y - 0.22, sub, color=GREY, size=SMALL, ha=ha)

save(fig, "s6_static_contextual")
