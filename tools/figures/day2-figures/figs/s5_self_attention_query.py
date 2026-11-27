"""S5 · Self-attention for one query. In "court overturned the ban", the new representation
of 'overturned' is a weighted blend of the value vectors of all four tokens, itself
included: weights 0.40, 0.25, 0.05, 0.30 (illustrative; each is a softmax of
q k^T / sqrt(d_k) for the query 'overturned'). Arrow widths and segment lengths follow
the weights; the output (an attention output) is outlined in TEAL."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

ITAL = {"fontfamily": "cmti10"}
toks = ["court", "overturned", "the", "ban"]
alpha = [0.40, 0.25, 0.05, 0.30]
cols = [BLUE, PURPLE, GREY, GOLD]
q = 1

fig, ax = canvas(10.4, 5.0)
xs = [1.4, 4.0, 6.5, 9.0]
yv, yb = 1.2, 3.75
bx0, bw, bh = 2.7, 5.0, 0.45

# output bar: segments proportional to the weights
x = bx0
mids = []
for a, c in zip(alpha, cols):
    ax.add_patch(Rectangle((x, yb - bh / 2), a * bw, bh, fc=c, ec=WHITE, lw=2.0, zorder=2))
    mids.append(x + a * bw / 2)
    x += a * bw
ax.add_patch(Rectangle((bx0, yb - bh / 2), bw, bh, fc="none", ec=TEAL, lw=3.0, zorder=3))
label(ax, bx0 + bw / 2, yb + 0.6,
      r"$\mathrm{Attn}(\mathbf{q}_{\mathrm{overturned}}) = \Sigma_j\, \alpha_j\, \mathbf{v}_j$",
      size=BASE + 3)
label(ax, bx0 - 0.2, yb, "new `overturned'", color=TEAL, size=BASE, ha="right")

for k, (xv, t, a, c, m) in enumerate(zip(xs, toks, alpha, cols, mids)):
    box(ax, xv, yv, 1.9, 0.62, rf"$\mathbf{{v}}_{{\mathrm{{{t}}}}}$", edge=c,
        fill=tint(c, 0.12), lw=3.2 if k == q else 2.2, size=BASE + 4)
    label(ax, xv, yv - 0.6, t, color=GREY, size=BASE, **ITAL)
    arrow(ax, (xv, yv + 0.31), (m, yb - bh / 2 - 0.04), color=c, lw=1 + 16 * a,
          head=8 + 22 * a)
    lx = (xv + m) / 2 + (-0.35 if xv < m else 0.35)
    label(ax, lx, (yv + yb) / 2, f"{a:.2f}", color=c, size=BASE + 2)
label(ax, xs[q], yv - 0.95, "(the query)", color=PURPLE, size=SMALL)

save(fig, "s5_self_attention_query")
