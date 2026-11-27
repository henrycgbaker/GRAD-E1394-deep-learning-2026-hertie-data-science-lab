"""d2-s7-hf-stack: where Hugging Face sits (slide "A note on code, libraries & implementation").

Three layers, built bottom up to match the slide's four fragments:
  -1  PyTorch: tensors, nn.Module, autograd, optimisers (Day 1)
  -2  + Hugging Face transformers on top: pretrained weights, matching tokenisers, architectures with task heads,
       pipeline() / Trainer
  -3  + the Hub: the weights arrive pretrained on billions to trillions of tokens
  -4  + your code on top: custom heads, losses, your own loop - still ordinary PyTorch
d2-s7-hf-stack.png = frame 4; .gif plays 1-4. Plain diagram, no numbers."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Ellipse, Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, TEAL, OCHRE, BLUE, tint, W, rbox, arr, snap, write_gif

CW, CH = 2400, 880
X0, X1 = 80, 1820                                  # layer extent
LAYERS = {  # name: (y centre, height, edge, fill, title, chips)
    "torch": (700, 190, "#4a4a4a", "#f1f1f1", "PyTorch",
              ["tensors", "nn.Module", "autograd", "optimisers"]),
    "hf": (440, 230, TEAL, tint(TEAL, .12), "Hugging Face transformers",
           ["pretrained weights", "its tokeniser", "task heads", "pipeline, Trainer"]),
    "you": (175, 190, INK, "white", "your code",
            ["custom head", "custom loss", "your own training loop"]),
}


def layer(c, key, hi=True):
    y, h, ec, fc, title, chips = LAYERS[key]
    rbox(c, (X0 + X1) / 2, y, X1 - X0, h, ec=ec, fc=fc, lw=4, r=20, ls="-" if key != "you" else (0, (6, 4)))
    c.text(X0 + 34, y - h / 2 + 42, W(title, bf=True), fs=28, ha="left", color=INK)
    n = len(chips)
    gap = 24
    w = (X1 - X0 - 68 - gap * (n - 1)) / n
    for k, ch in enumerate(chips):
        cx = X0 + 34 + w / 2 + k * (w + gap)
        rbox(c, cx, y + 28, w, 72, W(ch), ec=ec if key != "torch" else "#9a9a9a", fc="white", lw=2.4, r=12, fs=23)
    return y, h


def hub(c):
    """A cylinder: the Hub's stored checkpoints, feeding the pretrained-weights chip."""
    cx, cy, w, h = 2140, 440, 280, 230
    for yy in (cy + h / 2,):
        c.ax.add_patch(Ellipse((cx, yy), w, 70, fc=tint(TEAL, .25), ec=TEAL, lw=3.5, zorder=3))
    c.ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=tint(TEAL, .25), ec="none", zorder=3))
    c.ax.plot([cx - w / 2] * 2, [cy - h / 2, cy + h / 2], color=TEAL, lw=3.5, zorder=4)
    c.ax.plot([cx + w / 2] * 2, [cy - h / 2, cy + h / 2], color=TEAL, lw=3.5, zorder=4)
    c.ax.add_patch(Ellipse((cx, cy - h / 2), w, 70, fc=tint(TEAL, .45), ec=TEAL, lw=3.5, zorder=5))
    c.text(cx, cy + 20, W("the Hub"), fs=28, z=8)
    c.text(cx, cy + 205, W("pretrained on"), fs=23, color=MUTED)
    c.text(cx, cy + 250, W("billions to trillions"), fs=23, color=MUTED)
    c.text(cx, cy + 295, W("of tokens"), fs=23, color=MUTED)
    # into the "pretrained weights" chip
    y, h, *_ = LAYERS["hf"]
    arr(c, (cx - w / 2 - 10, cy), (X1 + 14, cy), color=TEAL, lw=4, head=30)


def draw(k):
    c = Canvas(CW, CH)
    layer(c, "torch")
    if k >= 2:
        layer(c, "hf")
    if k >= 3:
        hub(c)
    if k >= 4:
        layer(c, "you")
        c.text(X1 - 30, 175 - 95 + 42, W("still PyTorch: tensors in, tensors out"), fs=24, color=MUTED, ha="right")
    return c


if __name__ == "__main__":
    name = "d2-s7-hf-stack"
    frames = [snap(draw(k), f"{name}-{k}") for k in (1, 2, 3, 4)]
    write_gif(frames, [2200, 2200, 2200, 4000], f"{name}.gif")
    draw(4).save(name, OUT)
    print(name, "4 frames")
