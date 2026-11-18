"""Click-through frames for Day 1 S4, cut from figures that already exist (nothing is redrawn).

    .venv/bin/python tools/figures/day1_s4_frames.py

Two kinds, both on the canvas of the original so a frame and the finished figure sit on the same pixels:
  build frames   the panels not yet shown are painted white (`-1of3`, `-2of3`, ...)
  focus frames   everything but the part being talked about is faded towards the background (`-focus-*`)
Boxes are fractions of the picture (x0, y0, x1, y1), read off the figure. Output: assets/figures/d1-s4-*.png
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "assets" / "figures" / "doc" / "figs"
OUT = ROOT / "assets" / "figures"

Box = tuple[float, float, float, float]


def px(im: Image.Image, box: Box) -> tuple[int, int, int, int]:
    w, h = im.size
    return int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)


def mask(src: Path, name: str, *boxes: Box) -> None:
    """Paint the boxes white: the part of a figure that has not arrived yet."""
    im = Image.open(src).convert("RGB")
    for box in boxes:
        im.paste((255, 255, 255), px(im, box))
    im.save(OUT / f"d1-s4-{name}.png", optimize=True)


def focus(src: Path, name: str, *keep: Box, strength: float = 0.78) -> None:
    """Fade everything outside the `keep` boxes towards the picture's background colour."""
    im = Image.open(src).convert("RGB")
    faded = Image.blend(im, Image.new("RGB", im.size, im.getpixel((2, 2))), strength)
    for box in keep:
        faded.paste(im.crop(px(im, box)), px(im, box)[:2])
    faded.save(OUT / f"d1-s4-{name}.png", optimize=True)


def main() -> None:
    # tile | zoom | numbers: one panel per click
    src = FIGS / "s4-image-numbers.png"
    mask(src, "image-numbers-1of3", (0.318, 0, 1, 1))
    mask(src, "image-numbers-2of3", (0.653, 0, 1, 1))

    # the colour tile first, its three channels on the click
    mask(FIGS / "s4-image-channels-stacked.png", "image-channels-stacked-1of2", (0.28, 0, 1, 1))

    # window and kernel | 1. multiply | 2. sum
    src = FIGS / "s4-multiply-sum-v2.png"
    mask(src, "multiply-sum-1of3", (0.365, 0, 1, 1), (0, 0.80, 1, 1))
    mask(src, "multiply-sum-2of3", (0.556, 0, 1, 0.675), (0, 0.80, 1, 1))

    # the kernel against one window, then two, then three (the heading line stays)
    src = FIGS / "s4-template-score-v5.png"
    mask(src, "template-score-1of3", (0.447, 0.17, 1, 1))
    mask(src, "template-score-2of3", (0.698, 0.17, 1, 1))

    # the diagonal kernel that finds the road first, the other one on the click
    mask(FIGS / "s4-template-tile-v4.png", "template-tile-1of2", (0.2195, 0.502, 1, 1))

    # one kernel -> one map; a second kernel -> a second map; stacked as output channels
    src = FIGS / "s4-channels-in-out-rgb-v6.png"
    mask(src, "channels-in-out-1of3", (0.185, 0.5, 1, 1), (0.62, 0.11, 1, 1), (0.66, 0, 1, 0.11))
    mask(src, "channels-in-out-2of3", (0.62, 0.11, 1, 1), (0.66, 0, 1, 0.11))

    # the dense unit, then the convolutional unit beside it
    mask(FIGS / "s4-dense-vs-local-v3.png", "dense-vs-local-1of2", (0.44, 0, 1, 1))

    # fully connected unit | convolutional unit | the braces under both
    src = FIGS / "s4-fc-vs-conv-unit-braces.png"
    mask(src, "fc-vs-conv-unit-1of3", (0, 0.44, 1, 1))
    mask(src, "fc-vs-conv-unit-2of3", (0, 0.843, 1, 1))

    # weighted sums | + b gives Z | g gives H (the 'feature map' brace arrives with H)
    src = FIGS / "s4-conv-neuron-maps-v4.png"
    mask(src, "conv-neuron-maps-1of3", (0.480, 0.345, 1, 1), (0.52, 0, 1, 0.345))
    mask(src, "conv-neuron-maps-2of3", (0.679, 0.345, 1, 0.638), (0.74, 0.255, 1, 1), (0.52, 0, 1, 0.255))

    # kernel 1's row | kernel 2's row | the output stack
    src = FIGS / "s4-channels-e2e-line-v4.png"
    mask(src, "channels-e2e-1of3", (0.12, 0.5, 1, 1), (0.709, 0, 1, 1))
    mask(src, "channels-e2e-2of3", (0.709, 0, 1, 1))

    # the MLP's vector first, the stack of maps under it on the click
    mask(FIGS / "s4-repr-vector-vs-maps-v3.png", "repr-vector-vs-maps-1of2", (0, 0.248, 1, 1))

    # the object in one place, then moved: the map moves, the pooled value stays
    mask(FIGS / "s4-shift-demo.png", "shift-demo-1of2", (0, 0.50, 1, 1), (0.848, 0.11, 1, 1))

    # one map pooled, then the shifted map pooling to the same thing
    mask(FIGS / "s4-pool-invariance-v4.png", "pool-invariance-1of2", (0.605, 0, 1, 1), (0.36, 0.72, 1, 1))

    # edges | textures | patterns | parts | objects
    src = OUT / "d1-s2-features-learned-googlenet-layer-layer-edges.jpg"
    for k, x in enumerate([0.211, 0.4025, 0.5938, 0.7856], start=1):
        mask(src, f"features-learned-{k}of5", (x, 0, 1, 1))

    # SmallCNN, stage by stage as its code is read
    src = FIGS / "s4-smallcnn-arch3d.png"
    for k, (x0, x1) in enumerate([(0, 0.49), (0.49, 0.797), (0.797, 0.925), (0.925, 1)], start=1):
        focus(src, f"smallcnn-focus-{k}", (x0, 0, x1, 1))

    # LeNet, zoomed out: early | middle | final layers
    src = OUT / "d1-s4-lenet-architecture-from-companion-notes-28.png"
    focus(src, "lenet-focus-early", (0, 0, 0.385, 1))
    focus(src, "lenet-focus-middle", (0.385, 0, 0.825, 0.14), (0.385, 0.14, 0.845, 0.84), (0.385, 0.84, 0.875, 1))
    focus(src, "lenet-focus-final", (0.825, 0, 1, 0.14), (0.845, 0.14, 1, 0.84))  # the labels at the cut go with their own stage

    # the ImageNet error chart again on a network's own slide: its bar in colour (the axis stays)
    src = FIGS / "s4-imagenet-error.png"
    for name, x in {"alexnet": 0.305, "vgg": 0.561}.items():
        focus(src, f"imagenet-error-focus-{name}", (0, 0, 0.10, 1), (x - 0.064, 0, x + 0.064, 1), strength=0.6)


if __name__ == "__main__":
    main()
