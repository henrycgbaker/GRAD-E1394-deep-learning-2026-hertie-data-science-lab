"""d2-s7-pipeline-done-icons (Henry, 2026-11-26): every picture of d2-s7-pipeline-done (S8's map of the Day 2 pipeline) with
the plain 'attention' / 'FFN' boxes of the blocks replaced by the generic icons (d2-s6-pipeline-icons: attention = four
units, all-to-all arcs; FFN = four ReLU units, each on its own). Imports d2-s7-pipeline-done (unchanged) and calls its own
part_*() builders; only the inside of the front blocks box is redrawn (d2_s6_blockicons.icon_block). Lit / greyed state of
each icon follows pipe.draw's stage; the S7 / S8 ticks and the n^2 chip, which sat on the old boxes, move up onto the box's
top frame edge so they do not cover the icon labels.
Writes d2-s7-pipeline-done-icons.png and d2-s7-pipeline-done-<part>-icons.png (block, model, mask, training,
pretrained, beyond, recap). The GIF of the old script is not redone."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_common import OUT
from d2_s6_blockicons import icon_block

_spec = importlib.util.spec_from_file_location("pd", os.path.join(HERE, "d2-s7-pipeline-done.py"))
pd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pd)
YC, XATT, XMLP = pd.YC, pd.XATT, pd.XMLP
YT = YC - 145                                   # the top frame edge of the front block
_state = {"stage": None}


def _lifted(fn, remap):
    """Call fn, move what it draws up (above the white inside the box) and re-place it via remap(args)."""
    def wrapped(c, *a, **k):
        a = remap(a)
        n = (len(c.ax.patches), len(c.ax.lines), len(c.ax.texts))
        out = fn(c, *a, **k)
        for coll, i in ((c.ax.patches, 0), (c.ax.lines, 1), (c.ax.texts, 2)):
            for art in list(coll)[n[i]:]:
                art.set_zorder(art.get_zorder() + 40)
        return out
    return wrapped


def _sticker_remap(a):
    x, y = a[0], a[1]
    return (x, YT) + tuple(a[2:]) if y == YC - 95 and x in (XATT, XMLP) else a


def _chip_remap(a):                              # rbox(c, XATT, YC - 128, 92, 46, "n^2", ...) of part_beyond
    return (XATT, YT) + tuple(a[2:]) if a[0] == XATT and a[1] == YC - 128 else a


_orig_rbox = pd.rbox
pd.done_sticker = _lifted(pd.done_sticker, _sticker_remap)
_chip_rbox = _lifted(_orig_rbox, _chip_remap)


def _rbox(c, *a, **k):                           # only the n^2 chip of part_beyond is moved; every other rbox stays
    if len(a) >= 2 and a[0] == XATT and a[1] == YC - 128:
        return _chip_rbox(c, *a, **k)
    return _orig_rbox(c, *a, **k)


pd.rbox = _rbox


def _icons(c, names):
    names = set(names) if names is not None else None
    if names is None:
        flags = (True, True, True)
    else:
        a = "attention" in names or "body" in names
        m = "body" in names
        flags = (a, m, a or m)
    icon_block(c, a_on=flags[0], m_on=flags[1], body_on=flags[2])
    return c


def base():
    """All in colour except attention, greyed and ticked S7 (as d2-s7-pipeline-done)."""
    c = pd.pipe.draw(None)
    pd.done_sticker(c, XATT, YC - 95)
    icon_block(c, a_on=False)
    return c


PARTS = [("block", ("body",), pd.part_block), ("model", ("tokenise", "embed", "position", "head"), pd.part_model),
         ("mask", ("attention",), pd.part_mask), ("training", ("embed", "position", "body", "head"), pd.part_training),
         ("pretrained", ("embed", "position", "body", "head"), pd.part_pretrained),
         ("beyond", ("tokenise", "attention"), pd.part_beyond)]


def recap():
    return _icons(pd.part_recap(), None)


if __name__ == "__main__":
    name = "d2-s7-pipeline-done"
    base().save(f"{name}-icons", OUT)
    for stem, names, fn in PARTS:
        _icons(fn(), names).save(f"{name}-{stem}-icons", OUT)
    recap().save(f"{name}-recap-icons", OUT)
