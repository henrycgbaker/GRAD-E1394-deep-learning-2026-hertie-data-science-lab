"""d2-s5-seq-tasks: the five sequence tasks of d2-s5-seq-task-shapes, in that figure's order (classification,
tagging, generation, sequence to sequence, forecasting / next step; the S6 table rows follow it), with the TASK TYPE
written under each diagram (above its example), so the figure's labels are the keys of the table's rows.
Frames -1..-5: tasks 1..k, the newest in colour, earlier ones greyed; -6: all in colour, seq2seq and next-step boxed
under one overbrace, "where Day 2 is heading" (as in d2-s5-seq-task-shapes). Reuses that script's drawing code.
ORDER_TABLE = 1 gives the earlier variant (table order, seq2seq alone boxed) as d2-s5-seq-tasks-v1-*."""
import importlib.util
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("st", os.path.join(HERE, "d2-s5-seq-task-shapes.py"))
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)
from matplotlib.patches import FancyBboxPatch

OLD = os.environ.get("ORDER_TABLE") == "1"
NAME = "d2-s5-seq-tasks-v1" if OLD else "d2-s5-seq-tasks-v2"
ORDER = [0, 1, 4, 2, 3] if OLD else [0, 1, 2, 3, 4]
TASK = {"many-to-one": "classification", "many-to-many": "tagging", "next-step": "forecasting",
        "one-to-many": "generation", "seq2seq": "sequence\\ to\\ sequence"}
st.PANELS = [st.PANELS[i] for i in ORDER]
st.WIDTHS = [(len(p[3]) - 1) * st.D + 2 * st.RH + 2 * st.PAD for p in st.PANELS]
st.X_LEFT = [(st.CW - sum(st.WIDTHS) - st.GAP * 4) / 2]
for w in st.WIDTHS[:-1]:
    st.X_LEFT.append(st.X_LEFT[-1] + w + st.GAP)
st.Y_E1, st.Y_E2 = 960, 1015
st.CH = 1110
_panel = st.panel


def panel(c, i, on=True, boxed=False):
    if boxed:
        x0, w = st.X_LEFT[i], st.WIDTHS[i]
        c.ax.add_patch(FancyBboxPatch((x0, 140), w, 920, boxstyle="round,pad=0,rounding_size=26",
                                      fc=st.HL_FC, ec=st.BLUE, lw=4.5, zorder=0))
    _panel(c, i, on=on, boxed=False)
    name = st.PANELS[i][0]
    x0, w = st.X_LEFT[i], st.WIDTHS[i]
    c.text(x0 + w / 2, 885, rf"$\mathbf{{{TASK[name]}}}$", fs=22, color=st.INK if on else "#b5b5b5")


def draw(k):
    c = st.Canvas(st.CW, st.CH)
    for i in range(5):
        if k == 6:
            panel(c, i, on=True, boxed=(i == 4) if OLD else i in (3, 4))
        elif i < k:
            panel(c, i, on=i == k - 1)
    if k == 6 and not OLD:                      # one overbrace over the two boxed panels
        xa, xb = st.X_LEFT[3], st.X_LEFT[4] + st.WIDTHS[4]
        c.ax.plot([xa + 20, xa + 20, xb - 20, xb - 20], [112, 92, 92, 112], color=st.BLUE, lw=3.5)
        c.text((xa + xb) / 2, 52, r"$\mathbf{where\ Day\ 2\ is\ heading}$", fs=26, color=st.BLUE)
    return c


if __name__ == "__main__":
    for k in range(1, 7):
        draw(k).save(f"{NAME}-{k}", st.OUT)
    from PIL import Image
    fr = [Image.open(f"{st.OUT}/{NAME}-{k}.png").convert("RGB") for k in range(1, 7)]
    w = 1600
    fr = [f.resize((w, round(f.height * w / f.width)), Image.LANCZOS) for f in fr]
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in fr]
    q[0].save(f"{st.OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2200] * 5 + [5000], loop=0,
              optimize=True)
