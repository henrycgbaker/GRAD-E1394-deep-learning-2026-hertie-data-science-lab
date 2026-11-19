"""s4-tabular-step1/2: the tabular half of s4-tabular-vs-spatial-v3 as two click-through frames on one canvas
(so nothing moves between clicks), without the 'tabular data: one row' title.
  step1: one row of a data table
  step2: + '=' and the same row with its columns reordered ('columns reordered')"""
import sys
sys.path.insert(0, "/mnt/user-data/outputs")
sys.path.insert(0, "/mnt/user-data/outputs/figs")
from s34_common import Canvas, rect, tint, OCHRE, MUTED, OUT

T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
cols = ["age", "income", "district", "household"]
vals = ["34", "52{,}000", "Mitte", "3"]
order = [2, 0, 3, 1]
CW, CH, X0 = 260, 90, 60
y1, y2 = 180, 520


def row(c, y, idx):
    for k, j in enumerate(idx):
        x = X0 + k * CW
        rect(c, x, y, CW, CH, fc=tint(OCHRE, 0.18), lw=2)
        rect(c, x, y + CH, CW, CH, fc="white", lw=2)
        c.text(x + CW / 2, y + CH / 2, T(cols[j]), fs=24)
        c.text(x + CW / 2, y + 1.5 * CH, T(vals[j]), fs=26)


for step in (1, 2):
    c = Canvas(1180, 880)
    row(c, y1, range(4))
    if step == 2:
        row(c, y2, order)
        c.text(X0 + 2 * CW, (y1 + 2 * CH + y2) / 2, r"$=$", fs=60)
        c.text(X0 + 2 * CW, y2 + 2 * CH + 70, T("columns reordered"), fs=24, color=MUTED)
    c.save(f"s4-tabular-step{step}", OUT)
