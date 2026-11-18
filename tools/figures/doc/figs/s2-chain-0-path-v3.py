"""s2-chain-0-path-v3: as v2, for the slide that does the chain for TWO weights: dotted links from L to both w1 (left)
and w2 (right). Both answers start with the same ochre factor dL/dy-hat (the dashed step they share).
v2 docstring follows.
s2-chain-0-path-v2: as s2-chain-0-path (one path coloured through the single-hidden network), plus the loss L
floating above y-hat (dashed ochre step, as in the s2-chain-* series) and a dotted link from L down to w1: the question
dL/dw1 that the chain rule on the next lines answers, one factor per step along the coloured path."""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.patches import FancyArrowPatch
from nn_style import Canvas, MUTED, BLUE, TEAL, OCHRE
import importlib.util
spec = importlib.util.spec_from_file_location("chain", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s2-chain-series.py"))
ch = importlib.util.module_from_spec(spec); spec.loader.exec_module(ch)

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, EDGE, GHOSTC, R = ch.ACT, ch.EDGE, ch.GHOSTC, ch.R

c = Canvas(1500, 1330)
X0 = 200                                           # network shifted right to leave room for the link
D = 270
rows = [900 + D, 540 + D, 170 + D]
xs_in, xs_h = [350 + X0, 650 + X0, 950 + X0], [350 + X0, 650 + X0, 950 + X0]
PI, PH = 0, 1
for i, xa in enumerate(xs_in):
    for j, xb in enumerate(xs_h):
        on = i == PI and j == PH
        c.arrow((xa, rows[0]), (xb, rows[1]), R, R, color=BLUE if on else GHOSTC, lw=4.2 if on else 2.4,
                head=26 if on else 18, z=3 if on else 1)
for j, xb in enumerate(xs_h):
    on = j == PH
    c.arrow((xb, rows[1]), (650 + X0, rows[2]), R, R, color=TEAL if on else GHOSTC, lw=4.2 if on else 2.4,
            head=26 if on else 18, z=3 if on else 1)
for i, xa in enumerate(xs_in):
    on = i == PI
    c.node((xa, rows[0]), R, label=[r"$x_1$", r"$x_j$", r"$x_d$"][i], fs=36, ec=EDGE if on else GHOSTC,
           label_color=EDGE if on else GHOSTC)
for j, xb in enumerate(xs_h):
    on = j == PH
    c.node((xb, rows[1]), R, icon="sigmoid", icon_color=ACT if on else GHOSTC, ec=EDGE if on else GHOSTC)
c.node((650 + X0, rows[2]), R, icon="identity", icon_color=ACT)
c.text(430 + X0, 720 + D, r"$w_1$", fs=34, color=BLUE)
c.text(650 + X0 - 30, 360 + D + 60, r"$w_2$", fs=34, color=TEAL, ha="right")
c.text(650 + X0 + R + 30, rows[1] - 70, r"$z \rightarrow h$", fs=28, ha="left")
c.text(650 + X0 + R + 30, rows[2], r"$\hat{y}$", fs=34, ha="left")
c.text(120, rows[0], r"$\mathrm{inputs}$", fs=24, color=MUTED, ha="left")
c.text(120, rows[1], r"$\mathrm{hidden}$", fs=24, color=MUTED, ha="left")
c.text(120, rows[2], r"$\mathrm{output}$", fs=24, color=MUTED, ha="left")
# the loss, floating above the output: a dashed ochre step (it is not part of the network)
LY = 120
c.arrow((650 + X0, rows[2]), (650 + X0, LY), R, R, color=OCHRE, lw=4.2, head=26, ls=(0, (6, 4)))
c.text(650 + X0 - 30, (rows[2] + LY) / 2, r"$(y - \hat{y})^2$", fs=26, color=OCHRE, ha="right")
ch.loss_node(c, (650 + X0, LY), ec=OCHRE)
# the question: how does L move when w1 moves? a dotted link from L down to w1
w1_mid = (500 + X0, 720 + D)
link = FancyArrowPatch((650 + X0 - R - 6, LY), w1_mid, connectionstyle="arc3,rad=0.5",
                       arrowstyle="-", lw=3.0, color=EDGE, linestyle=(0, (1.5, 3.5)), zorder=6)
c.ax.add_patch(link)
c.ax.plot([w1_mid[0]], [w1_mid[1]], "o", ms=9, color=EDGE, zorder=7)
c.text(330, 230, r"$\dfrac{\partial \mathcal{L}}{\partial w_1}\,?$", fs=36, color=EDGE)
w2_mid = (650 + X0, 540 + D - 180)
link2 = FancyArrowPatch((650 + X0 + R + 6, LY), (w2_mid[0] + 6, w2_mid[1]), connectionstyle="arc3,rad=-0.55",
                        arrowstyle="-", lw=3.0, color=EDGE, linestyle=(0, (1.5, 3.5)), zorder=6)
c.ax.add_patch(link2)
c.ax.plot([w2_mid[0] + 6], [w2_mid[1]], "o", ms=9, color=EDGE, zorder=7)
c.text(1270, 230, r"$\dfrac{\partial \mathcal{L}}{\partial w_2}\,?$", fs=36, color=EDGE)
c.save("s2-chain-0-path-v3", OUT)
print("wrote", OUT)
