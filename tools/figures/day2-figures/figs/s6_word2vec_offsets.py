"""S6 · The regularities word2vec made famous, in two (constructed) dimensions:
country -> capital is roughly the same offset for every pair (blue), and
man -> woman is roughly the same offset as king -> queen (purple), giving a
parallelogram. Coordinates are made up to show the pattern, not real vectors."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(9.0, 6.4)
off = (0.55, -2.25)                                     # the shared country -> capital offset
countries = {"Germany": (0.75, 4.75), "France": (1.85, 5.55), "Italy": (2.8, 4.45),
             "Spain": (3.95, 5.4)}
capitals = {"Germany": "Berlin", "France": "Paris", "Italy": "Rome", "Spain": "Madrid"}
for c, (x, y) in countries.items():
    x2, y2 = x + off[0], y + off[1]
    arrow(ax, (x, y), (x2, y2), color=BLUE, lw=2.2, head=16, shrinkA=6, shrinkB=8)
    dot(ax, x, y, color=BLUE, r=0.1)
    ax.add_patch(Circle((x2, y2), 0.1, fc=WHITE, ec=BLUE, lw=2.2, zorder=3))
    label(ax, x, y + 0.38, c, color=BLUE, size=BASE + 3)
    label(ax, x2, y2 - 0.38, capitals[c], color=BLUE, size=BASE + 3)

r = (1.1, -0.75)           # man -> king  (the "royalty" offset)
man = (6.1, 0.95)
woman = (man[0] + 0.5, man[1] + 1.55)   # man -> woman: the "gender" offset
king = (man[0] + r[0], man[1] + r[1])
queen = (woman[0] + r[0], woman[1] + r[1])
for a, b in ((man, woman), (king, queen)):
    arrow(ax, a, b, color=PURPLE, lw=2.2, head=16, shrinkA=7, shrinkB=8)
for a, b in ((man, king), (woman, queen)):
    arrow(ax, a, b, color=GREY, lw=1.8, head=14, ls=(0, (4, 3)), shrinkA=7, shrinkB=8)
for p in (man, woman, king, queen):
    dot(ax, *p, color=INK, r=0.1)
label(ax, man[0] - 0.18, man[1], "man", size=BASE + 3, ha="right")
label(ax, woman[0] - 0.18, woman[1], "woman", size=BASE + 3, ha="right")
label(ax, king[0] + 0.18, king[1], "king", size=BASE + 3, ha="left")
label(ax, queen[0] + 0.18, queen[1], "queen", size=BASE + 3, ha="left")

save(fig, "s6_word2vec_offsets")
