"""S5: attention weights alpha_{t't} for a constructed German -> English example (not model output).
Rows = English output step t', columns = German source word t; each row sums to 1. Teal = attention.
Values copied from the original constructed example."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_common import Canvas, OUT, TEAL, MUTED, tint, cell

src = ["ich", "m\\ddot{o}chte", "Deutsch", "lernen", "."]
tgt = ["I", "would", "like", "to", "learn", "German", "."]
A = np.array([[.85, .08, .03, .02, .02],
              [.10, .78, .04, .06, .02],
              [.05, .80, .05, .08, .02],
              [.03, .25, .07, .62, .03],
              [.02, .06, .10, .80, .02],
              [.02, .04, .86, .06, .02],
              [.02, .02, .03, .05, .88]])
cw, ch = 240, 140
x0, y0 = 330, 130
c = Canvas(x0 + 5 * cw + 40, y0 + 7 * ch + 40)
for j, w in enumerate(src):
    c.text(x0 + (j + .5) * cw, y0 - 50, rf"$\mathit{{{w}}}$", fs=28, color=MUTED)
for i, w in enumerate(tgt):
    c.text(x0 - 35, y0 + (i + .5) * ch, rf"$\mathit{{{w}}}$", fs=30, ha="right")
    for j in range(5):
        a = A[i, j]
        cell(c, x0 + j * cw, y0 + i * ch, cw, ch, tint(TEAL, 0.06 + 0.94 * a / .9), ec="white", lw=4)
        c.text(x0 + (j + .5) * cw, y0 + (i + .5) * ch, f"${a:.2f}$", fs=24,
               color="white" if a > .45 else "#555555", z=8)
c.save("d2-s5-attention-heatmap", OUT)
