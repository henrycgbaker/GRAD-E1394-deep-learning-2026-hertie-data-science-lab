"""v3 (Henry, 2026-11-26): as v2, plus the bottleneck box of d2-s5-seq2seq-run on the state row (c ringed in red,
'the bottleneck' beside it); writes d2-s6-limit-state-rnn-v3.png only.

v2: the same crops drawn from d2-s6-three-limits-v2.py (gradient walking back, generic T / d_h); writes
d2-s6-limit-{path,state,clock}-{rnn,attn}-v2.png.

S6 (A2), after Henry's comments of 2026-11-23: the three limits of recurrence as three separate figures, one per
limit, each in two states (the recurrent picture, then attention's fix on the same canvas). Drawn with the row
functions of d2-s6-three-limits.py (unchanged), minus its text column: the limit's name, its numbers and the fix's
name are slide text now, beside each figure (the slide crosses the limit out and writes the fix under it).
Also gone from inside the pictures: the grey fill on positions 3 and 10 (the "from" / "to" labels mark them), the
"its own mix, made on demand" line and the "schematic, after Bahdanau et al." note (slide caption).
Writes d2-s6-limit-{path,state,clock}-{rnn,attn}.png."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import types
import matplotlib.pyplot as plt
from PIL import Image
from nn_style import Canvas

src = open(os.path.join(HERE, "d2-s6-three-limits-v2.py")).read()
src = src.split('if __name__ == "__main__":')[0]
for a, b in (('c.text(xc, yo + 62, W("its own mix, made on demand"), fs=24, color=PLUM)', "pass"),
             ('c.text(px1, py0 - 44, r"$\\mathit{schematic,\\ after\\ Bahdanau\\ et\\ al.\\ 2015}$", fs=19, color=MUTED, ha="right")', "pass"),
             ("nodes(c, y, mark=(SRC, DST))", "nodes(c, y)"),
             ('c.text(xc + 2 * SC + 20, yc, W("all the decoder sees"), fs=24, color=MUTED, ha="left")',
              'c.text(xc + 2 * SC + 30, yc - 22, W("all the decoder sees"), fs=24, color=MUTED, ha="left"); '
              'c.ax.add_patch(FancyBboxPatch((xc - 2 * SC - 16, yc - SC / 2 - 16), 4 * SC + 32, SC + 32, '
              'boxstyle="round,pad=0,rounding_size=12", fc="none", ec="#ef7f7a", lw=5, zorder=9)); '
              'c.text(xc + 2 * SC + 30, yc + 26, r"$\\mathrm{the\\ bottleneck}$", fs=24, color="#b3302f", ha="left", z=10)'),
             ('c.text(xc, yc + SC / 2 + 34, r"$1 \\times d_h$", fs=24, color=MUTED)',
              'c.text(xc, yc + SC / 2 + 54, r"$1 \\times d_h$", fs=24, color=MUTED)'),
             ('c.text(xc - 2 * SC - 20, yc, r"$c$", fs=30, ha="right")',
              'c.text(xc - 2 * SC - 32, yc, r"$c$", fs=30, ha="right")'),
             ):
    assert a in src, a
    src = src.replace(a, b)
tl = types.ModuleType("tl")
tl.__file__ = os.path.join(HERE, "d2-s6-three-limits-v2.py")
exec(compile(src, "d2-s6-three-limits-v2.py", "exec"), tl.__dict__)
tl.head = lambda *a, **k: None                    # no text column

DPI = 200
X0, X1 = 600, 2500


def render(attn):
    c = Canvas(tl.WD, tl.HT)
    tl.row_path(c, attn)
    tl.row_state(c, attn)
    tl.row_clock(c, attn)
    path = os.path.join(HERE, "_limits-v3-tmp.png")
    c.fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(c.fig)
    im = Image.open(path).convert("RGB")
    os.remove(path)
    return im


if __name__ == "__main__":
    s = DPI / 150
    for attn in (False, True):
        im = render(attn)
        for k, key in enumerate(("path", "state", "clock")):
            if key != "state" or attn:
                continue
            top = tl.ROW[k] + (60 if k == 0 else 20)
            bot = tl.ROW[k] + tl.RH + 20
            im.crop((int(X0 * s), int(top * s), int(X1 * s), int(bot * s))).save(
                os.path.join(HERE, f"d2-s6-limit-{key}-{'attn' if attn else 'rnn'}-v3.png"))
    print("limits: 3 rows x 2 states")
