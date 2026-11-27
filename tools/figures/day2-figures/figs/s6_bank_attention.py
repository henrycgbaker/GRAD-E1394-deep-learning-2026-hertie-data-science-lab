"""S6 · How self-attention makes 'bank' contextual. In each sentence the query of 'bank'
(bold outline) is scored against every token's key; the softmax weights are the bars;
bank' is the weighted sum of the values. In 'the river bank' most weight goes to river,
in 'the bank loan' to loan. Attention in teal; weights are illustrative."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(11.6, 4.6)
W, H = 1.25, 0.5
xs = [3.0, 4.5, 6.0]
rows = [(3.35, "``the river bank''", ["the", "river", "bank"], [0.1, 0.6, 0.3], 2, "river"),
        (1.15, "``the bank loan''", ["the", "bank", "loan"], [0.1, 0.3, 0.6], 1, "loan")]

for y, sent, toks, ws, q, pull in rows:
    label(ax, 0.15, y, sent, size=BASE, ha="left", **BOLD)
    label(ax, 0.15, y - 0.62, "weights from bank", color=GREY, size=SMALL, ha="left")
    for k, (x, t, w) in enumerate(zip(xs, toks, ws)):
        if k == q:
            box(ax, x, y, W, H, t, edge=INK, lw=2.4, size=BASE + 1, **BOLD)
        else:
            box(ax, x, y, W, H, t, edge=GREY, lw=1.3, size=BASE + 1)
        yb = y - 0.62
        ax.add_patch(Rectangle((x - W / 2, yb - 0.07), W, 0.14, fc=CELL, ec="none", zorder=1))
        ax.add_patch(Rectangle((x - W / 2, yb - 0.07), W * w, 0.14, fc=TEAL, ec="none", zorder=2))
        top = w == max(ws)
        label(ax, x, yb - 0.32, f"{w:.1f}", size=SMALL + (1 if top else 0),
              color=INK if top else GREY, **(BOLD if top else {}))
    arrow(ax, (xs[-1] + W / 2 + 0.25, y), (8.75, y), color=TEAL, lw=2.0)
    accent_box(ax, 9.95, y - 0.05, 2.1, 0.85, "", color=TEAL)
    label(ax, 9.95, y + 0.12, r"bank$'$", size=BASE + 2, **BOLD)
    label(ax, 9.95, y - 0.22, f"pulled toward {pull}", color=GREY, size=SMALL)

label(ax, 8.1, 4.05, r"$\Sigma$ weight $\times$ value", color=GREY, size=SMALL + 1)
save(fig, "s6_bank_attention")
