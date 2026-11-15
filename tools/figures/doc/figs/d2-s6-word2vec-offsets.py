"""S6: word2vec regularities in two (projected) dimensions, constructed for illustration.
Country -> capital is (roughly) the same offset each time (blue); man/woman/king/queen form a parallelogram:
the gender offset (plum) is the same for man->woman and king->queen; the royalty offset is grey dashed.
Coordinates read off the original constructed sketch."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matplotlib.pyplot as plt
from plot_style import save, GREY
from d2_common import OUT, BLUE, PLUM, MUTED

C = {"Germany": (1.0, 7.9), "France": (2.6, 9.1), "Italy": (4.2, 7.5), "Spain": (5.8, 8.9)}
off = (0.9, -3.7)
G = {"man": (9.2, 2.2), "woman": (10.05, 4.8), "king": (10.95, 1.0), "queen": (11.8, 3.6)}
cap = {"Germany": "Berlin", "France": "Paris", "Italy": "Rome", "Spain": "Madrid"}
akw = dict(arrowstyle="-|>", mutation_scale=22, shrinkA=9, shrinkB=9)
fig, ax = plt.subplots(figsize=(12, 6.4))
for k, (x, y) in C.items():
    xc, yc = x + off[0], y + off[1]
    ax.annotate("", (xc, yc), (x, y), arrowprops=dict(color=BLUE, lw=2.6, **akw))
    ax.plot(x, y, "o", ms=12, color=BLUE)
    ax.plot(xc, yc, "o", ms=12, mfc="white", mec=BLUE, mew=2.6)
    ax.text(x, y + 0.42, rf"$\mathrm{{{k}}}$", fontsize=21, ha="center", color=BLUE)
    ax.text(xc, yc - 0.62, rf"$\mathrm{{{cap[k]}}}$", fontsize=21, ha="center", color=BLUE)
for a, b in (("man", "woman"), ("king", "queen")):
    ax.annotate("", G[b], G[a], arrowprops=dict(color=PLUM, lw=2.8, **akw))
for a, b in (("man", "king"), ("woman", "queen")):
    ax.annotate("", G[b], G[a], arrowprops=dict(color=GREY, lw=2.4, ls=(0, (4, 3)), **akw))
for k, (x, y) in G.items():
    ax.plot(x, y, "o", ms=12, color="#111111")
    dx, ha = (-0.25, "right") if k in ("man", "woman") else (0.25, "left")
    ax.text(x + dx, y, rf"$\mathrm{{{k}}}$", fontsize=21, ha=ha, va="center")
ax.set_xlim(-0.2, 13.2)
ax.set_ylim(0.3, 10)
ax.set_aspect("equal")
ax.axis("off")
save(fig, "d2-s6-word2vec-offsets", OUT)
