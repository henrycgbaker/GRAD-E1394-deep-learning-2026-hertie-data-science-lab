"""S6.5 · The worked metrics example as a confusion matrix: 100 sentences, 10 truly about
the environment, the model flags 8 of which 6 are right. Precision reads down the
flagged column, recall across the true row; the 88 true negatives inflate accuracy.
Redraw of the widget 'Accuracy reads 0.94 while F1 is 0.67'."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

fig, ax = canvas(10.4, 3.75)
cw, ch = 1.9, 1.15
x0, y0 = 2.75, 0.55          # bottom-left of the 2 x 2 grid
cells = {  # (row, col): (count, name)   row 0 = truly environment (top)
    (0, 0): ("6", "true positive"), (0, 1): ("4", "false negative"),
    (1, 0): ("2", "false positive"), (1, 1): ("88", "true negative"),
}
for (r, c), (n, nm) in cells.items():
    cx = x0 + c * cw + cw / 2
    cy = y0 + (1 - r) * ch + ch / 2
    if (r, c) == (1, 1):
        box(ax, cx, cy, cw - 0.12, ch - 0.12, edge=RED, fill=tint(RED, 0.12), lw=2.4, radius=0.06)
    else:
        box(ax, cx, cy, cw - 0.12, ch - 0.12, edge="#a0a0a0", lw=1.6, radius=0.06)
    label(ax, cx, cy + 0.15, n, size=BASE + 6, color=RED if (r, c) == (1, 1) else INK)
    label(ax, cx, cy - 0.28, nm, color=GREY, size=SMALL)

# headers
label(ax, x0 + cw / 2, y0 + 2 * ch + 0.28, "model flags", size=BASE)
label(ax, x0 + 1.5 * cw, y0 + 2 * ch + 0.28, "model ignores", size=BASE)
label(ax, x0 - 0.18, y0 + 1.5 * ch, "truly environment", size=BASE, ha="right")
label(ax, x0 - 0.18, y0 + 0.5 * ch, "not environment", size=BASE, ha="right")

# precision: down the flagged column; recall: across the true row
yb = y0 - 0.12
line(ax, [x0 + 0.08, x0 + 0.08, x0 + cw - 0.08, x0 + cw - 0.08], [yb + 0.1, yb, yb, yb + 0.1],
     color=BLUE, lw=2.2)
label(ax, x0 + cw / 2, yb - 0.25, "precision", color=BLUE, size=SMALL)
xr = x0 + 2 * cw + 0.12
yr0, yr1 = y0 + ch + 0.08, y0 + 2 * ch - 0.08
line(ax, [xr - 0.1, xr, xr, xr - 0.1], [yr0, yr0, yr1, yr1], color=TEAL, lw=2.2)
label(ax, xr + 0.12, (yr0 + yr1) / 2, "recall", color=TEAL, size=SMALL, ha="left")

# metrics column
mx = 7.55
line(ax, [mx - 0.25, mx - 0.25], [y0 + 0.05, y0 + 2 * ch], color=RULE, lw=1.2)
label(ax, mx, 2.75, r"$\mathrm{precision} = 6/8 = 0.75$", color=BLUE, ha="left", size=BASE)
label(ax, mx, 2.3, r"$\mathrm{recall} = 6/10 = 0.60$", color=TEAL, ha="left", size=BASE)
label(ax, mx, 1.85, r"F$_1 \approx 0.67$", ha="left", size=BASE + 1)
label(ax, mx, 1.1, r"$\mathrm{accuracy} = 94/100 = 0.94$", color=RED, ha="left", size=BASE)
label(ax, mx, 0.75, "inflated by the 88", color=GREY, ha="left", size=SMALL)

save(fig, "s65_confusion")
