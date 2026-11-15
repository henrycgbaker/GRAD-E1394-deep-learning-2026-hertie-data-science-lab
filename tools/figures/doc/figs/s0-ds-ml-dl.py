"""s0-ds-ml-dl: data science contains machine learning contains deep learning (after Fig 1.1, companion notes).
Deep learning, the subject of the workshop, carries the accent colour; the outer sets fade to grey."""
from matplotlib.patches import Circle
from s1_common import Canvas, OUT, W, tint, BLUE, GREY, INK

c = Canvas(1100, 1000)
base = 940                                   # all three circles touch at the bottom
for r, fc, ec, lab, ly, fs in ((450, "#f4f4f4", GREY, "Data science", 175, 34),
                               (345, tint(BLUE, 0.16), tint(BLUE, 0.55), "Machine learning", 372, 30),
                               (225, tint(BLUE, 0.42), BLUE, None, 0, 0)):
    c.ax.add_patch(Circle((550, base - r), r, fc=fc, ec=ec, lw=4.0, zorder=2))
    if lab:
        c.text(550, ly, W(lab), fs=fs, color=INK)
c.text(550, base - 225, W("Deep learning", bf=True), fs=30, color=INK)
c.save("s0-ds-ml-dl", OUT)
