"""d2-s6-pipeline-block-p-icons (Henry, 2026-11-26): d2-s6-pipeline-block-p with the plain 'attention' and 'FFN' boxes of
the transformer block replaced by the generic icons (attention: four units, every one joined to every other; FFN: four
ReLU units, each on its own input). Imports d2-s6-pipeline-variants.block_p() (unchanged), then redraws only the blocks
box (d2_s6_blockicons.icon_block). Colours, labels, residual line, x N, P (ringed) as in the old figure.
Writes d2-s6-pipeline-block-p-icons.png"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_common import OUT
from d2_s6_blockicons import icon_block

_spec = importlib.util.spec_from_file_location("pv", os.path.join(HERE, "d2-s6-pipeline-variants.py"))
pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pv)


def draw():
    c = pv.block_p()
    icon_block(c)
    return c


if __name__ == "__main__":
    draw().save("d2-s6-pipeline-block-p-icons", OUT)
