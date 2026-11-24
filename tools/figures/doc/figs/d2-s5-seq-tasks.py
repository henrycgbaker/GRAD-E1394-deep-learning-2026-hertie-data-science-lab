"""d2-s5-seq-tasks: the five sequence tasks of d2-s5-seq-task-shapes, re-ordered as the S5 table is
(classification, tagging, forecasting / next step, one-to-many, seq2seq), with the TASK TYPE written under each
diagram (above its example), so the figure's labels are the keys of the table's rows.
Frames -1..-5: tasks 1..k, the newest in colour, earlier ones greyed; -6: all in colour, seq2seq boxed (Day 2's
focus). Reuses the original script's drawing code (unchanged)."""
import importlib.util
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("st", os.path.join(HERE, "d2-s5-seq-task-shapes.py"))
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)
from matplotlib.patches import FancyBboxPatch

NAME = "d2-s5-seq-tasks"
ORDER = [0, 1, 4, 2, 3]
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
            panel(c, i, on=True, boxed=i == 4)
        elif i < k:
            panel(c, i, on=i == k - 1)
    return c


if __name__ == "__main__":
    for k in range(1, 7):
        draw(k).save(f"{NAME}-{k}", st.OUT)
