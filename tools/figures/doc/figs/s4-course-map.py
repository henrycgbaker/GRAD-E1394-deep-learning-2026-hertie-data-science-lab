"""s4-course-map: where S4 sits in the workshop map. Row 1: the training loop shared by everything;
Row 2: architectures as inductive biases, one per data type (images column highlighted);
Row 3: the practice layer around every trained model. Everything but the images column is greyed out."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from s34_common import Canvas, box, harrow, tint, BLUE, MUTED, EDGE, OUT

G = "#b9bec5"          # greyed-out outline
GT = "#9aa0a8"         # greyed-out text
c = Canvas(2000, 1260)


def gbox(x, y, w, h, s, fs=26, ls="-", col=G, tc=GT, fc="white", lw=2.6):
    box(c, x, y, w, h, fc=fc, ec=col, lw=lw, ls=ls)
    if s:
        c.text(x + w / 2, y + h / 2, s, fs=fs, color=tc, z=9)


T = lambda s: rf"$\mathrm{{{s}}}$"
# Row 3: practice layer
box(c, 30, 30, 1940, 1200, fc="#fafbfc", ec=G, lw=2.6, z=1)
c.text(60, 75, T(r"3\quad practice"), fs=26, color=GT, ha="left")
for k, s in enumerate([r"fine\text{-}tune\,{\cdot}\,prompting", "evaluation", "uncertainty",
                       "interpretability", r"responsible\ use"]):
    gbox(60 + k * 382, 110, 352, 80, T(s), fs=17 if k == 0 else 19)
# pretrained models band
gbox(110, 250, 1780, 80, T(r"pretrained\ models\ on\ top\ of\ all\ of\ these"), fs=26)
# Row 2: data types
c.text(1000, 375, T(r"2\quad architectures\ as\ inductive\ biases,\ by\ data\ type"), fs=26, color=BLUE)
cols = [("tabular", "MLP", None), (r"spatial\ data\ &\ images", r"CNN\ {\cdot}\ ViT", None),
        (r"sequences\ and\ text", r"attention\ {\cdot}\ transformers", r"RNN/LSTM\ (history)")]
for k, (head, arch, extra) in enumerate(cols):
    x, w = 110 + k * 610, 560
    hi = k == 1
    box(c, x, 410, w, 340, fc=tint(BLUE, 0.12) if hi else "white", ec=BLUE if hi else G, lw=4.2 if hi else 2.6)
    c.text(x + w / 2, 455, T(head), fs=28, color=BLUE if hi else GT, z=9)
    harrow(c, (x + w / 2, 485), (x + w / 2, 530), color=BLUE if hi else G, lw=3.4, head=22)
    gbox(x + 50, 540, w - 100, 80, T(arch), fs=28 if hi else 19, col=BLUE if hi else G, tc=EDGE if hi else GT,
         lw=4.0 if hi else 2.6)
    if extra:
        gbox(x + 50, 650, w - 100, 70, T(extra), fs=21, ls=(0, (4, 3)))
    harrow(c, (x + w / 2, 845), (x + w / 2, 760), color=BLUE if hi else G, lw=3.4, head=24)
# Row 1: the loop
box(c, 110, 850, 1780, 340, fc="white", ec=G, lw=2.6)
c.text(140, 895, T(r"1\quad one\ loop,\ shared\ by\ everything"), fs=26, color=GT, ha="left")
pts = {"forward": (300, 1060), "loss": (560, 985), "backward": (820, 1060), "update": (560, 1135)}
for s, (x, y) in pts.items():
    gbox(x - 105, y - 32, 210, 64, T(s), fs=22)
for a, b in [("forward", "loss"), ("loss", "backward"), ("backward", "update"), ("update", "forward")]:
    (x0, y0), (x1, y1) = pts[a], pts[b]
    harrow(c, (x0 + (x1 - x0) * 0.40, y0 + (y1 - y0) * 0.40), (x0 + (x1 - x0) * 0.70, y0 + (y1 - y0) * 0.70),
           color=G, lw=3, head=20, z=5)
gbox(1150, 950, 640, 70, T("generalisation"), fs=22)
gbox(1150, 1060, 640, 70, T(r"optimisers\ {\cdot}\ init\ {\cdot}\ regularisation"), fs=20)
c.save("s4-course-map", OUT)
