"""S5 Limit #3 (Henry, 2026-11-26): 'even in training, the words are all there, the states are not'. The training
row of d2-s5-teacher-forcing (imported, same layout and words), stripped of notation: no labels, no loss, no
p_t bars, no s_t names. The words are drawn in full (inputs in black, the true targets in teal, the dashed shift
arrows between them); the states and outputs are greyed out, the states as empty cells ringed in dashed red:
not computed yet, each one waiting for the one before. Writes d2-s5-words-not-states.png/.svg."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import Rectangle

spec = importlib.util.spec_from_file_location("tf", os.path.join(HERE, "d2-s5-teacher-forcing.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAME = "d2-s5-words-not-states"
R = m.R1
RED = m.RED_C
FAINT = "#dcdcdc"


def empty_state(c, x, y, S=m.SC):
    for j in range(4):
        c.ax.add_patch(Rectangle((x - 2 * S + j * S, y - S / 2), S, S, fc="white", ec=FAINT, lw=1.6, zorder=3))
    c.ax.add_patch(Rectangle((x - 2 * S - 6, y - S / 2 - 6), 4 * S + 12, S + 12, fc="none", ec=RED, lw=2.6,
                             ls=(0, (4, 3)), zorder=5))


def draw():
    c = m.Canvas(m.CW, m.CH)
    c.fig.canvas.draw()
    # the words: all there
    for t in range(7):
        x = m.XS[t]
        inp = "<bos>" if t == 0 else m.TGT[t - 1]
        c.text(x, R["inp"], m.tok(inp), fs=25, color=m.INK)
        c.text(x, R["word"], m.tok(m.TGT[t]), fs=25, color=m.TRUE_C)
        if t < 6:
            m.shift_arrow(c, R, t, "#9a9a9a", 2.6, dashed=True)
    # the states and outputs: not yet
    m.strip(c, m.XC, R["s"], m.C, muted=True)
    prev, pr = m.XC, 2 * m.SC
    for t in range(7):
        x = m.XS[t]
        m.arr(c, (prev + pr + 4, R["s"]), (x - 2 * m.SC - 10, R["s"]), m.tint(m.TERRA, 0.3))
        empty_state(c, x, R["s"])
        m.arr(c, (x, R["inp"] - 30), (x, R["s"] + m.SC / 2 + 10), m.tint(m.BLUE, 0.3))
        m.arr(c, (x, R["s"] - m.SC / 2 - 10), (x, R["word"] + 40), m.tint(m.OCHRE, 0.3))
        prev, pr = x, 2 * m.SC
    top, bot = R["word"] - 60, R["inp"] + 50
    c.ax.set_xlim(m.XC - 120, m.XS[-1] + 150)
    c.ax.set_ylim(bot, top)
    c.fig.set_size_inches((m.XS[-1] + 270 - m.XC) / 150, (bot - top) / 150)
    return c


if __name__ == "__main__":
    draw().save(NAME, m.OUT, png_dpi=250)
