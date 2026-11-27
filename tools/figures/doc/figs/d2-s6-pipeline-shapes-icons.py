"""d2-s6-pipeline-shapes-icons (Henry, 2026-11-26): d2-s6-pipeline-shapes (the full pipeline with the shapes on the arrows)
with the plain 'attention' / 'FFN' boxes of the transformer block replaced by the generic icons. Imports d2-s6-pipeline.draw
(unchanged) and redraws only the inside of the front blocks box (d2_s6_blockicons.icon_block).
Writes d2-s6-pipeline-shapes-icons.png"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_common import OUT
from d2_s6_blockicons import icon_block

_spec = importlib.util.spec_from_file_location("pipe", os.path.join(HERE, "d2-s6-pipeline.py"))
pipe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pipe)


def draw():
    c = pipe.draw(shapes=True)
    icon_block(c, yc=pipe.YC)
    return c


if __name__ == "__main__":
    draw().save("d2-s6-pipeline-shapes-icons", OUT)
