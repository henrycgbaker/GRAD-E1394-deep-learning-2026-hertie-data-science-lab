"""d2-s9-decision-pipeline-icons (Henry, 2026-11-26): d2-s9-decision-pipeline (where each of the five options acts on the Day 2
pipeline; six frames) with the plain 'attention' / 'FFN' boxes of the blocks replaced by the generic icons
(d2-s6-pipeline-icons). Imports d2-s9-decision-pipeline (unchanged) and wraps its pipeline's draw(stage) to redraw the
inside of the front blocks box (d2_s6_blockicons.icon_block); icons are greyed on the frames where the body is greyed
(stage 'tokenise'). Writes d2-s9-decision-pipeline-icons-{1..6}.png, .gif, .svg (via render_cropped)."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_blockicons import icon_block

_spec = importlib.util.spec_from_file_location("dp", os.path.join(HERE, "d2-s9-decision-pipeline.py"))
dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dp)

_pipe_draw = dp.pipe.draw


def _draw(stage=None, *a, **k):
    c = _pipe_draw(stage, *a, **k)
    lit = stage in (None, "body")
    icon_block(c, a_on=lit, m_on=lit, body_on=lit)
    return c


dp.pipe.draw = _draw

if __name__ == "__main__":
    dp.render_cropped("d2-s9-decision-pipeline-icons", dp.draw, [1, 2, 3, 4, 5, 6], 2600, hold=5000)
