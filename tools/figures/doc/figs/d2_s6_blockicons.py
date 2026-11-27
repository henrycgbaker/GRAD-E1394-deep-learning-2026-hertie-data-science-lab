"""Shared helper (Henry, 2026-11-26): redraw the blocks box of d2-s6-pipeline (and its relatives) with the generic icons
of d2-s6-pipeline-icons.py (attention: four units, all-to-all arcs; FFN: four ReLU units, each on its own) in place of the
plain labelled 'attention' / 'FFN' boxes. Everything outside the box is left as the old figure drew it.
  icon_block(c, xb0, xb1, yc, ...) whites out the stack + front box and redraws them, the residual line with its two
  branches and plus signs, the labels, the icons and x N."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from matplotlib.patches import Rectangle
from d2_s6_common import INK, MUTED, LIGHT, LIGHT_FILL, C_ATT, C_MLP, C_RES, W, rbox, arr, line, plus

_spec = importlib.util.spec_from_file_location("pi", os.path.join(HERE, "d2-s6-pipeline-icons.py"))
pi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pi)

Z = 30
BH = 290


def white(c, x0, y0, x1, y1, z=Z - 1):
    c.ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="white", ec="none", zorder=z))


def icon_block(c, xb0=1470, xb1=2010, yc=400, bh=BH, a_on=True, m_on=True, body_on=True, resid=True, res_col=C_RES, white_box=True, g=48, r=19):
    """a_on / m_on false: that icon and its branch in LIGHT grey (as the old figure's greyed boxes)."""
    bw = xb1 - xb0
    z = Z + 8                                             # above everything block_p() / pipe.draw() put in the box
    if white_box:                                         # the inside of the front box only: its frame, the stack behind,
        white(c, xb0 + 8, yc - bh / 2 + 8, xb1 - 8, yc + bh / 2 - 8, z=z - 1)   # the labels and x N stay as drawn
    for t in c.ax.texts:                                  # the old boxes' labels sit above the white: hide them
        x, y = t.get_position()
        if xb0 < x < xb1 and yc - bh / 2 < y < yc + bh / 2 and any(k in t.get_text() for k in ("FFN", "attention")):
            t.set_visible(False)
    yr = yc + 100                                         # residual line
    if resid:
        line(c, (xb0 + 4, yr), (xb1 - 4, yr), color=res_col if body_on else LIGHT, lw=6, z=z + 4)
    xa, xf = xb0 + 135, xb1 - 135
    ya, yf = yc + 14, yc - 6
    for cx, name, col, ok, cy, ic in ((xa, "attention", C_ATT, a_on, ya, pi.icon_attention),
                                       (xf, "FFN", C_MLP, m_on, yf, pi.icon_ffn)):
        cc = col if ok else LIGHT
        c.text(cx, yc - 100, W(name), fs=24, color=INK if ok else LIGHT, z=z + 8)
        if ok:
            ic(c, cx, cy, gap=g, r=r, z=z + 6)
        else:
            _grey(c, ic, cx, cy, g, r, z + 6)
        if resid:
            tx, ex = cx - 1.5 * g - r - 22, cx + 1.5 * g + r + 22
            line(c, (tx, yr), (tx, cy), color=cc, lw=3, z=z + 4)
            arr(c, (tx, cy), (tx + 14, cy), color=cc, lw=3, head=14, z=z + 4)
            line(c, (cx + 1.5 * g + r + 4, cy), (ex, cy), color=cc, lw=3, z=z + 4)
            arr(c, (ex, cy), (ex, yr - 15), color=cc, lw=3, head=16, z=z + 4)
            plus(c, ex, yr, r=13, color=cc, lw=2.6, z=z + 5)


def _grey(c, ic, cx, cy, g, r, z):
    """Draw an icon, then recolour everything it added to light grey."""
    n0, l0 = len(c.ax.patches), len(c.ax.lines)
    ic(c, cx, cy, gap=g, r=r, z=z)
    from matplotlib.colors import to_rgba
    for p in c.ax.patches[n0:]:
        try:
            p.set_edgecolor(LIGHT)
            if p.get_facecolor()[3] > 0 and p.get_facecolor()[:3] != (1.0, 1.0, 1.0):
                p.set_facecolor(LIGHT_FILL)
        except Exception:
            pass
    for ln in c.ax.lines[l0:]:
        ln.set_color(LIGHT)
