"""s2-three-heads-deep (static) + s2-three-heads-deep-steps-0..4 (+ .gif): 'The same body, three heads' with a
visibly heavy body (three wide hidden layers, 6 units each, all in the body colour) under a small head
(one weight layer into 1 or K output units, in the head colour). The click-through greys out everything except:
  0  everything
  1  Hidden layers (the body: inputs, all body weights, all hidden units)
  2  i)  reads the final representation (last hidden layer, in the ochre 'one layer' box)
  3  ii) turns it into logits (head weights into the output units)
  4  iii) outputs a prediction (squash in each output unit + its label and output)
Run: python s2-three-heads-deep.py [outdir]"""
import os, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from PIL import Image
from matplotlib.patches import FancyBboxPatch
from nn_style import Canvas, EDGE, BLUE, TEAL
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, GH = "#b3302f", "#d9d9d9"
ALL = {"in", "W1", "hid", "last", "W2", "outrim", "outicon", "squash", "outtext"}
FRAMES = [ALL, {"in", "W1", "hid", "last"}, {"last"}, {"last", "W2", "outrim"},
          {"outrim", "outicon", "squash", "outtext"}]


def layer_box(c, x0, x1, y):
    for fc, ec, al, lw, ls in (("#c9a24f", "#c9a24f", 0.16, 0, "-"), ("none", "#c9a24f", 1, 3, (0, (6, 4)))):
        c.ax.add_patch(FancyBboxPatch((x0, y - 55), x1 - x0, 110, boxstyle="round,pad=6,rounding_size=30",
                                      fc=fc, ec=ec, alpha=al, lw=lw, ls=ls, zorder=0))


def heads(on, stem, box=False):
    col = lambda part, c_: c_ if part in on else GH
    c = Canvas(2100, 1320)
    R, RO = 24, 34
    panels = [(360, "regression", 1, None, r"$\hat{y} \in \mathbb{R}$"),
              (1050, "yes/no", 1, "sigmoid", r"$P(y = 1)$"),
              (1740, r"one\ of\ K\ classes", 3, "softmax", r"$p_1 \dots p_K\ \ (\mathrm{sum} = 1)$")]
    Yin, Yhs, Yo = 1190, [1000, 830, 660], 370
    for cx, title, k, squash, out in panels:
        xin = [cx - 165, cx - 55, cx + 55, cx + 165]
        xh = [cx - 250 + 100 * i for i in range(6)]
        xo = [cx] if k == 1 else [cx - 130, cx, cx + 130]
        rows = [(xin, Yin)] + [(xh, y) for y in Yhs]
        for (xa, ya), (xb, yb) in zip(rows, rows[1:]):            # body weights
            for a in xa:
                for b in xb:
                    c.arrow((a, ya), (b, yb), R, R, color=col("W1", BLUE), lw=1.3, head=10)
        for a in xh:                                              # head weights
            for b in xo:
                c.arrow((a, Yhs[-1]), (b, Yo), R, RO, color=col("W2", TEAL), lw=2.4, head=16)
        if box:
            layer_box(c, xh[0] - 50, xh[-1] + 50, Yhs[-1])
        for a in xin:
            c.node((a, Yin), R, lw=3.4, ec=col("in", EDGE))
        for i, y in enumerate(Yhs):
            part = "last" if i == len(Yhs) - 1 else "hid"
            for a in xh:
                c.node((a, y), R, icon="sigmoid", lw=3.4, ec=col(part, EDGE), icon_color=col(part, ACT))
        for a in xo:
            ic = {"sigmoid": "sigmoid", "softmax": "exp", None: "identity"}[squash]
            c.node((a, Yo), RO + 4, icon=ic, lw=4.5, ec=col("outrim", TEAL), icon_color=col("outicon", ACT))
        head_lab = {None: r"$\mathrm{identity}$", "sigmoid": r"$\mathrm{sigmoid}\ \sigma$",
                    "softmax": r"$\mathrm{softmax}$"}[squash]
        c.text(cx, Yo - 85, head_lab, fs=26, color=col("squash", TEAL))
        c.text(cx, Yo - 155, out, fs=28, color=col("outtext", EDGE))
        c.text(cx, 70, rf"$\mathbf{{{title}}}$", fs=32)
    for xd in (705, 1395):
        c.ax.plot([xd, xd], [130, 1250], ls=(0, (2, 4)), color="#cccccc", lw=2)
    c.save(stem, OUT)
    return os.path.join(OUT, stem + ".png")


heads(ALL, "s2-three-heads-deep")
paths = [heads(on, f"s2-three-heads-deep-steps-{i}", box=(i == 2)) for i, on in enumerate(FRAMES)]
ims = [Image.open(p).convert("RGB") for p in paths]
ims[0].save(os.path.join(OUT, "s2-three-heads-deep-steps.gif"), save_all=True, append_images=ims[1:],
            duration=[2500, 2000, 2000, 2000, 2500], loop=0)
print("wrote", paths)
