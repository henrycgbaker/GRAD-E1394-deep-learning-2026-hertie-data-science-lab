"""s2-three-heads-steps-0..4: click-through on 'The same body, three heads' (s1-three-heads, gen_net_layers_v2.py).
The figure never moves; each frame greys out everything except the part the slide's list is talking about:
  0  everything (= s1-three-heads)
  1  Hidden layers: build a useful description (inputs, layer-1 weights, hidden units)
  2  Output layer i)  reads the final representation (the last hidden layer, in the ochre 'one layer' box)
  3  Output layer ii) turns it into logits (head weights into the output units = the raw scores)
  4  Output layer iii) outputs a prediction (the squash in each output unit + what it outputs)
Also writes s2-three-heads-steps.gif (doc).  Run: python s2-three-heads-steps.py [outdir]"""
import os, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from PIL import Image
from matplotlib.patches import FancyBboxPatch
from nn_style import Canvas, EDGE, BLUE, TEAL
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
LAYER = [BLUE, TEAL]
ACT = "#b3302f"
GH = "#d9d9d9"          # greyed-out

ALL = {"in", "W1", "hid", "W2", "outrim", "outicon", "squash", "outtext"}
FRAMES = [ALL,
          {"in", "W1", "hid"},
          {"hid"},
          {"hid", "W2", "outrim"},
          {"outrim", "outicon", "squash", "outtext"}]


def layer_box(c, x0, x1, y):
    """the ochre 'one layer' box (as in gen_one_layer.py / s1-net-one-layer)"""
    for fc, ec, al, lw, ls in (("#c9a24f", "#c9a24f", 0.16, 0, "-"), ("none", "#c9a24f", 1, 3, (0, (6, 4)))):
        c.ax.add_patch(FancyBboxPatch((x0, y - 70), x1 - x0, 140, boxstyle="round,pad=6,rounding_size=30",
                                      fc=fc, ec=ec, alpha=al, lw=lw, ls=ls, zorder=0))


def heads(on, stem, box=False):
    col = lambda part, c_: c_ if part in on else GH
    c = Canvas(2100, 1000)
    R = 34
    panels = [(360, "regression", 1, None, r"$\hat{y} \in \mathbb{R}$"),
              (1050, "yes/no", 1, "sigmoid", r"$P(y = 1)$"),
              (1740, r"one\ of\ K\ classes", 3, "softmax", r"$p_1 \dots p_K\ \ (\mathrm{sum} = 1)$")]
    for cx, title, k, squash, out in panels:
        xin = [cx - 120, cx, cx + 120]
        xh = [cx - 195, cx - 65, cx + 65, cx + 195]
        xo = [cx] if k == 1 else [cx - 130, cx, cx + 130]
        Yi, Yh, Yo = 860, 600, 330
        if box:
            layer_box(c, xh[0] - 60, xh[-1] + 60, Yh)
        for a in xin:
            for b in xh:
                c.arrow((a, Yi), (b, Yh), R, R, color=col("W1", LAYER[0]), lw=2.2, head=16)
        for a in xh:
            for b in xo:
                c.arrow((a, Yh), (b, Yo), R, R, color=col("W2", LAYER[1]), lw=2.6, head=18)
        for a in xin:
            c.node((a, Yi), R, lw=4, ec=col("in", EDGE))
        for a in xh:
            c.node((a, Yh), R, icon="sigmoid", lw=4, ec=col("hid", EDGE), icon_color=col("hid", ACT))
        for a in xo:
            ic = {"sigmoid": "sigmoid", "softmax": "exp", None: "identity"}[squash]
            c.node((a, Yo), R + 6, icon=ic, lw=4.5, ec=col("outrim", LAYER[1]), icon_color=col("outicon", ACT))
        head_lab = {None: r"$\mathrm{identity}$", "sigmoid": r"$\mathrm{sigmoid}\ \sigma$",
                    "softmax": r"$\mathrm{softmax}$"}[squash]
        c.text(cx, Yo - 85, head_lab, fs=26, color=col("squash", LAYER[1]))
        c.text(cx, Yo - 155, out, fs=28, color=col("outtext", EDGE))
        c.text(cx, 70, rf"$\mathbf{{{title}}}$", fs=32)
    for xd in (705, 1395):
        c.ax.plot([xd, xd], [130, 920], ls=(0, (2, 4)), color="#cccccc", lw=2)
    c.save(stem, OUT)
    return os.path.join(OUT, stem + ".png")


paths = [heads(on, f"s2-three-heads-steps-{i}", box=(i == 2)) for i, on in enumerate(FRAMES)]   # frame 2: layer box
ims = [Image.open(p).convert("RGB") for p in paths]
ims[0].save(os.path.join(OUT, "s2-three-heads-steps.gif"), save_all=True, append_images=ims[1:],
            duration=[2500, 2000, 2000, 2000, 2500], loop=0)
print("wrote", paths)
