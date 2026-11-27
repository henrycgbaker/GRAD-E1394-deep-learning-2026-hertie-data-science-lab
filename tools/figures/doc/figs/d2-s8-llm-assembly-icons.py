"""d2-s8-llm-assembly-icons (Henry, 2026-11-26): d2-s8-llm-assembly (the five-frame build of the LLM from the sessions) with
the plain 'attention' / 'FFN' boxes of the blocks replaced by the generic icons (d2-s6-pipeline-icons). Imports
d2-s8-llm-assembly (unchanged), wraps its pipeline's draw() to redraw the inside of the front blocks box
(d2_s6_blockicons.icon_block), and moves the S6 chip from the old attention box's top to the box's top frame edge so it
does not cover the 'attention' label. The session chips are lifted above the box interior.
Writes d2-s8-llm-assembly-icons-{1..5}.png, d2-s8-llm-assembly-icons.gif and .png/.svg (the last frame).
The '-alt' variant of the old script is not redone."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_blockicons import icon_block

_spec = importlib.util.spec_from_file_location("lla", os.path.join(HERE, "d2-s8-llm-assembly.py"))
lla = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lla)

_pipe_draw = lla.PIPE.draw


def _draw(*a, **k):
    c = _pipe_draw(*a, **k)
    icon_block(c)
    return c


lla.PIPE.draw = _draw
lla.P_ATT = (1620, 255)                          # the S6 chip sits on the top frame edge of the block, not on the old box
_chip = lla.chip


def _lift_chip(c, x, y, s, fs=24):
    n = (len(c.ax.patches), len(c.ax.texts))
    _chip(c, x, y, s, fs)
    for art in list(c.ax.patches)[n[0]:] + list(c.ax.texts)[n[1]:]:
        art.set_zorder(art.get_zorder() + 40)


lla.chip = _lift_chip

if __name__ == "__main__":
    lla.render("d2-s8-llm-assembly-icons", lambda k: lla.draw(k), [1, 2, 3, 4, 5], [2000, 2600, 2600, 2600, 4000])
