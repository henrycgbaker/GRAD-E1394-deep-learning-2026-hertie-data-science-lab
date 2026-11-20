"""Click-through frames for Day 1 S4, cut from figures that already exist (nothing is redrawn).

    .venv/bin/python tools/figures/day1_s4_frames.py

Two kinds, both on the canvas of the original so a frame and the finished figure sit on the same pixels:
  build frames   the panels not yet shown are painted white (`-1of3`, `-2of3`, ...)
  focus frames   everything but the part being talked about is faded towards the background (`-focus-*`)
Boxes are fractions of the picture (x0, y0, x1, y1), read off the figure. Output: assets/figures/d1-s4-*.png
"""
import base64
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FIGS = ROOT / "assets" / "figures" / "doc" / "figs"
OUT = ROOT / "assets" / "figures"

Box = tuple[float, float, float, float]

# Strings a secret scanner reads as keys. A picture's bytes can base64-encode to one by chance, and the picture is
# embedded as base64 in every self-contained deck, where the match blocks the commit of the rendered lectures.
_KEYLIKE = re.compile(rb"AKIA[0-9A-Z]{16}|(sk|pk)_(test|live)_[a-zA-Z0-9]{24,}|AIza[0-9A-Za-z_-]{35}")


def save_png(im: Image.Image, path: Path) -> None:
    """Save a PNG whose base64 holds no key-like string: try other compression levels until it is clean."""
    for kw in ({"optimize": True}, {"compress_level": 9}, {"compress_level": 6}, {"compress_level": 4}, {"compress_level": 2}):
        im.save(path, **kw)
        if not _KEYLIKE.search(base64.b64encode(path.read_bytes())):
            return
    raise SystemExit(f"{path}: every compression level gives a key-like string in its base64")



def px(im: Image.Image, box: Box) -> tuple[int, int, int, int]:
    w, h = im.size
    return int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)


def mask(src: Path, name: str, *boxes: Box) -> None:
    """Paint the boxes white: the part of a figure that has not arrived yet."""
    im = Image.open(src).convert("RGB")
    for box in boxes:
        im.paste((255, 255, 255), px(im, box))
    save_png(im, OUT / f"d1-s4-{name}.png")


def focus(src: Path, name: str, *keep: Box, strength: float = 0.78) -> None:
    """Fade everything outside the `keep` boxes towards the picture's background colour."""
    im = Image.open(src).convert("RGB")
    faded = Image.blend(im, Image.new("RGB", im.size, im.getpixel((2, 2))), strength)
    for box in keep:
        faded.paste(im.crop(px(im, box)), px(im, box)[:2])
    save_png(faded, OUT / f"d1-s4-{name}.png")


# ---- LeNet highlights for part B: every frame on one canvas (the figure plus a strip below for the body/head bracket),
# so the picture never moves between clicks. Shapes are polygons in the source figure's pixels (2387 x 607).
RED, BLUE, ORANGE = (168, 0, 28), (43, 108, 176), (221, 107, 32)
PAD = 78
L_INPUT = [(25, 120), (400, 120), (400, 550), (25, 550)]
L_C1 = [(455, 35), (870, 35), (870, 590), (455, 590)]
L_S2 = [(975, 100), (1250, 100), (1250, 400), (1280, 400), (1280, 495), (975, 495)]
L_C3 = [(1225, 10), (1425, 10), (1800, 420), (1800, 590), (1500, 590), (1500, 520), (1225, 200)]
L_S4 = [(1560, 10), (2000, 10), (2000, 62), (2030, 62), (2030, 470), (2060, 470), (2060, 565), (1810, 565), (1810, 425), (1575, 140)]
L_F5 = [(2005, 10), (2110, 10), (2110, 60), (2090, 60), (2090, 462), (2032, 462), (2032, 60), (2005, 60)]
L_DENSE = [(2005, 10), (2387, 10), (2387, 480), (2032, 480), (2032, 60), (2005, 60)]
L_OUT = [(2225, 135), (2345, 135), (2345, 340), (2225, 340)]
L_W1 = [(200, 254), (672, 235), (723, 235), (723, 291), (302, 356), (200, 356)]   # input window -> C1 cell
L_W3 = [(1171, 319), (1227, 319), (1669, 404), (1669, 437), (1635, 437), (1171, 375)]  # S2 window -> C3 cell
L_C1_FRONT = (567, 198, 864, 495)
L_C3_FRONT = (1576, 387, 1684, 496)
L_IN_WIN = (208, 260, 298, 348)
L_S2_WIN = (1176, 324, 1222, 370)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def lenet(name: str, keep: list | None = None, rings: tuple = (), tints: tuple = (), brackets: tuple = (),
          strength: float = 0.74, strip: bool = True) -> None:
    """One LeNet frame: fade everything outside `keep`, tint polygons, ring boxes in red, bracket spans below.
    `strip=False` leaves out the strip for the brackets (a frame that stands alone, not one of a build)."""
    src = Image.open(OUT / "d1-s4-lenet-architecture-from-companion-notes-28.png").convert("RGB")
    bg = src.getpixel((2, 2))
    im = src
    if keep is not None:
        m = Image.new("L", src.size, 0)
        for poly in keep:
            ImageDraw.Draw(m).polygon(poly, fill=255)
        im = Image.composite(src, Image.blend(src, Image.new("RGB", src.size, bg), strength), m)
    for poly, colour in tints:
        m = Image.new("L", src.size, 0)
        ImageDraw.Draw(m).polygon(poly, fill=70)
        im = Image.composite(Image.new("RGB", src.size, colour), im, m)
    d = ImageDraw.Draw(im)
    for box in rings:
        d.rectangle(box, outline=RED, width=7)
    if not strip:
        save_png(im, OUT / f"d1-s4-lenet-hl-{name}.png")
        return
    canvas = Image.new("RGB", (src.width, src.height + PAD), bg)
    canvas.paste(im, (0, 0))
    d = ImageDraw.Draw(canvas)
    font = _font(40)
    for x0, x1, label, colour in brackets:
        y = src.height + 2
        d.line([(x0, y - 14), (x0, y), (x1, y), (x1, y - 14)], fill=colour, width=5)
        d.text(((x0 + x1) / 2, y + 12), label, fill=colour, font=font, anchor="ma")
    save_png(canvas, OUT / f"d1-s4-lenet-hl-{name}.png")


def lenet_frames() -> None:
    body = [L_INPUT, L_C1, L_S2, L_C3, L_S4]
    lenet("plain")
    lenet("dense", [L_DENSE])
    lenet("input", [L_INPUT])
    lenet("body", body)
    lenet("body-head", brackets=((30, 2022, "body: feature extractor", BLUE), (2040, 2310, "head: MLP", RED)))
    lenet("windows", [L_W1, L_W3], rings=(L_IN_WIN, L_S2_WIN), strength=0.6)
    lenet("onemap", [L_C1], rings=(L_C1_FRONT,))
    lenet("pool", [L_S2, L_S4])
    lenet("pool-only", [L_S2, L_S4], strip=False)  # "pooling layers" slide: just the pooling layers in colour
    lenet("sizes", [L_C1, L_S2, L_C3, L_S4])
    lenet("flatten", [L_S4, L_F5])
    lenet("types", tints=((L_C1, BLUE), (L_C3, BLUE), (L_S2, ORANGE), (L_S4, ORANGE)))
    lenet("conv", [L_INPUT, L_C1, L_S2, L_C3], rings=(L_C1_FRONT, L_C3_FRONT))
    lenet("layer1", [L_INPUT, L_C1], rings=(L_IN_WIN,))
    lenet("layer2", [L_S2, L_C3], rings=(L_S2_WIN,))
    lenet("early", [L_INPUT, L_C1])
    lenet("middle", [L_S2, L_C3, L_S4])
    lenet("channels", [L_C1, L_S4])
    lenet("out", [L_OUT])


# ---- The kernel-tensor roadmap figure, one part in colour at a time (the terms are read off it one by one).
KT = {
    "conv": [(0.165, 0.10, 0.265, 0.16), (0.205, 0.16, 0.265, 0.58)],
    "filter": [(0.41, 0.12, 0.69, 0.22), (0.29, 0.185, 0.41, 0.31)],
    "tensor": [(0.265, 0.05, 0.435, 0.885)],
    "slice": [(0.44, 0.80, 0.66, 0.90), (0.328, 0.765, 0.376, 0.856), (0.37, 0.845, 0.445, 0.885)],
    "channel": [(0.10, 0.19, 0.195, 0.37), (0.045, 0.36, 0.22, 0.66)],
    "inout": [(0.03, 0.36, 0.22, 0.92), (0.68, 0.33, 0.91, 0.95)],
    "maps": [(0.68, 0.33, 0.91, 0.95)],
    "input": [(0.03, 0.19, 0.22, 0.92), (0.165, 0.10, 0.265, 0.16), (0.205, 0.16, 0.265, 0.58)],
}
KT["hierarchy"] = KT["tensor"] + KT["filter"] + KT["slice"]
KT["learn"] = KT["filter"] + KT["maps"] + [(0.40, 0.24, 0.70, 0.83)]
# "in theory" shows the figure full size, so its frames lose the white margins (px of the 2600-px canvas); the
# small copies on "Convolutions 101" keep the uncropped canvas.
KT_CROP = (74, 56, 2361, 1277)
KT_BIG = ("full", "conv", "filter", "tensor", "slice", "channel", "inout", "maps")


def kernel_tensor_frames() -> None:
    src = Image.open(FIGS / "s4-kernel-tensor-v5.png").convert("RGB")
    src = src.resize((2600, round(2600 * src.height / src.width)), Image.LANCZOS)
    faded = Image.blend(src, Image.new("RGB", src.size, src.getpixel((2, 2))), 0.8)
    save_png(src, OUT / "d1-s4-ktensor-full.png")
    frames = {"full": src}
    for name, boxes in KT.items():
        im = faded.copy()
        for box in boxes:
            im.paste(src.crop(px(src, box)), px(src, box)[:2])
        save_png(im, OUT / f"d1-s4-ktensor-{name}.png")
        frames[name] = im
    for name in KT_BIG:
        save_png(frames[name].crop(KT_CROP), OUT / f"d1-s4-ktensor-big-{name}.png")


def main() -> None:
    # tile | zoom | numbers: one panel per click
    src = FIGS / "s4-image-numbers.png"
    mask(src, "image-numbers-1of3", (0.318, 0, 1, 1))
    mask(src, "image-numbers-2of3", (0.653, 0, 1, 1))

    # the colour tile first, its three channels on the click
    mask(FIGS / "s4-image-channels-stacked.png", "image-channels-stacked-1of2", (0.28, 0, 1, 1))

    # window and kernel | 1. multiply | 2. sum
    src = FIGS / "s4-multiply-sum-v3.png"
    mask(src, "multiply-sum-1of3", (0.365, 0, 1, 1), (0, 0.80, 1, 1))
    mask(src, "multiply-sum-2of3", (0.556, 0, 1, 0.675), (0.59, 0.675, 1, 0.80), (0, 0.80, 1, 1))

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

    # weighted sums | + b gives Z | g gives H
    src = FIGS / "s4-conv-neuron-maps-v5.png"
    mask(src, "conv-neuron-maps-1of3", (0.480, 0.345, 1, 1), (0.52, 0, 1, 0.345))
    mask(src, "conv-neuron-maps-2of3", (0.679, 0.345, 1, 0.638), (0.74, 0.255, 1, 1), (0.52, 0, 1, 0.255))

    # kernel 1's row | kernel 2's row | the output stack
    src = FIGS / "s4-channels-e2e-line-v4.png"
    mask(src, "channels-e2e-1of3", (0.12, 0.5, 1, 1), (0.709, 0, 1, 1))
    mask(src, "channels-e2e-2of3", (0.709, 0, 1, 1))

    # the MLP's vector first, the stack of maps under it on the click
    mask(FIGS / "s4-repr-vector-vs-maps-v3.png", "repr-vector-vs-maps-1of2", (0, 0.248, 1, 1))

    # both inputs | their feature maps | the pooled values and 'same'
    mask(FIGS / "s4-shift-demo.png", "shift-demo-1of3", (0.26, 0, 1, 1))
    mask(FIGS / "s4-shift-demo.png", "shift-demo-2of3", (0.628, 0, 1, 1))

    # the map | the shifted map | the pooled map both give
    mask(FIGS / "s4-pool-invariance-v4.png", "pool-invariance-1of3", (0.295, 0, 1, 1))
    mask(FIGS / "s4-pool-invariance-v4.png", "pool-invariance-2of3", (0.295, 0, 0.70, 1))

    # edges | textures | patterns | parts | objects
    src = OUT / "d1-s2-features-learned-googlenet-layer-layer-edges.jpg"
    for k, x in enumerate([0.211, 0.4025, 0.5938, 0.7856], start=1):
        mask(src, f"features-learned-{k}of5", (x, 0, 1, 1))

    # SmallCNN, stage by stage as its code is read
    src = FIGS / "s4-smallcnn-arch3d.png"
    for k, (x0, x1) in enumerate([(0, 0.49), (0.49, 0.797), (0.797, 0.925), (0.925, 1)], start=1):
        focus(src, f"smallcnn-focus-{k}", (x0, 0, x1, 1))

    # the one-kernel figure with only the kernel and its feature map in colour (what the slide's bullets are about)
    focus(FIGS / "s4-multichannel-anim-v2-5.png", "multichannel-focus-kernel-map",
          (0.19, 0.0, 0.29, 0.09), (0.19, 0.40, 0.29, 0.76), (0.68, 0.0, 0.81, 0.70))

    lenet_frames()
    kernel_tensor_frames()

    # the ImageNet error chart again on a network's own slide: its bar in colour (the axis stays)
    src = FIGS / "s4-imagenet-error.png"
    for name, x in {"alexnet": 0.305, "vgg": 0.561}.items():
        focus(src, f"imagenet-error-focus-{name}", (0, 0, 0.10, 1), (x - 0.064, 0, x + 0.064, 1), strength=0.6)


if __name__ == "__main__":
    main()
