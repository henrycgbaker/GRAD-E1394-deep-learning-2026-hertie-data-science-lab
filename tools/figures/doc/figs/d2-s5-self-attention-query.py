"""S5: self-attention for one query. The new representation of 'overturned' is a weighted blend of the four
value rows v_j (row vectors), weights = softmax(q k_j^T / sqrt(d_k)) (illustrative: .40 .25 .05 .30).
Each token has its own colour; arrow width and bar segment length = weight. The query token is outlined in plum."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_common import Canvas, OUT, BLUE, TEAL, PLUM, OCHRE, MUTED, EDGE, tint, box, cell

words = ["court", "overturned", "the", "ban"]
w = np.array([0.40, 0.25, 0.05, 0.30])
col = [BLUE, PLUM, "#9a9a9a", OCHRE]
c = Canvas(2000, 980)
xs = [280, 760, 1240, 1720]
YV, YO = 760, 330
for j, x in enumerate(xs):
    box(c, x, YV, 360, 110, rf"$v_{{\mathrm{{{words[j]}}}}}$", ec=col[j], fc=tint(col[j], 0.12),
        lw=6.5 if j == 1 else 4.0, fs=32)
    c.text(x, YV + 105, rf"$\mathit{{{words[j]}}}$", fs=26, color=MUTED)
# the output row, built from segments proportional to the weights
BX0, BW, BH = 520, 960, 90
acc = 0
for j in range(4):
    seg_w = BW * w[j]
    cell(c, BX0 + acc, YO - BH / 2, seg_w, BH, col[j], ec="white", lw=3, z=3)
    mid = BX0 + acc + seg_w / 2
    c.arrow((xs[j], YV - 55), (mid, YO + BH / 2), 0, 0, color=tint(col[j], 0.85), lw=2 + 22 * w[j],
            head=20 + 20 * w[j], gap=8, z=1)
    ya = YV - 55 - 0.62 * (YV - 55 - YO - BH / 2)          # label at ~60% up the arrow, beside it
    xa = xs[j] + 0.62 * (mid - xs[j])
    side = -1 if xs[j] < mid + 1 else 1
    c.text(xa + side * 60, ya, f"${w[j]:.2f}$", fs=28, color=col[j], ha="right" if side < 0 else "left")
    acc += seg_w
c.ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
    (BX0, YO - BH / 2), BW, BH, fill=False, ec=EDGE, lw=4, zorder=4))
c.text(BX0 - 30, YO, r"$z_{\mathrm{overturned}}$", fs=34, ha="right", color=PLUM)
c.text(1000, YO - 120, r"$z = \Sigma_j\, \alpha_j\, v_j$", fs=32)
c.save("d2-s5-self-attention-query", OUT)
