"""s0-four-ways: four ways from input to output (after Goodfellow et al. 2016, Fig 1.5; companion notes Fig 1.2).
White boxes are designed by hand, teal boxes are learned from data. Representation learning (the last two columns)
learns the features too; deep learning learns several layers of them."""
from matplotlib.patches import Rectangle
from s1_common import Canvas, OUT, W, box, arr, tint, TEAL, MUTED, ARROW, INK

c = Canvas(1720, 1500)
BW, BH, GAP = 340, 150, 80                # box size, vertical gap
XS = [215, 610, 1040, 1460]
Y0 = 1200                                  # centre of the input row
LEARN = tint(TEAL, 0.35)
cols = [
    [("Input", 0), ("Hand-designed\nprogram", 0), ("Output", 0)],
    [("Input", 0), ("Hand-designed\nfeatures", 0), ("Mapping from\nfeatures", 1), ("Output", 0)],
    [("Input", 0), ("Features", 1), ("Mapping from\nfeatures", 1), ("Output", 0)],
    [("Input", 0), ("Simple\nfeatures", 1), ("More abstract\nfeatures", 1), ("Mapping from\nfeatures", 1), ("Output", 0)],
]


def label(s):
    return "\n".join(W(t) for t in s.split("\n"))


for x, col in zip(XS, cols):
    for k, (s, learned) in enumerate(col):
        y = Y0 - k * (BH + GAP)
        box(c, x, y, BW, BH, ec=TEAL if learned else INK, fc=LEARN if learned else "white", lw=3.6, r=10)
        c.text(x, y, label(s), fs=23, linespacing=1.0)
        if k:
            arr(c, (x, y + BH / 2 + GAP - 6), (x, y + BH / 2 + 6), color=ARROW, lw=3.4, head=24)
# representation-learning bracket around the last two columns
c.ax.add_patch(Rectangle((825, 80), 850, 1310, fc="none", ec=MUTED, lw=2.4, ls=(0, (6, 4)), zorder=1))
YL = Y0 + BH / 2 + 70
for x, s in zip(XS, ["Rule-based", "Classic ML", "", "Deep learning"]):
    if s:
        c.text(x, YL, W(s, bf=True), fs=26)
c.text(1250, 1440, W("Representation learning"), fs=26, color=MUTED)
c.save("s0-four-ways", OUT)
