"""Consolidated GIFs for figure series shown one per slide (Quarto keeps the separate PNGs as click-through slides).
  s0-architectures.gif : CNN, RNN, LSTM, U-Net, GNN, transformer block, self-attention, multi-head attention
  s4-history.gif       : LeNet, AlexNet, VGG, ResNet, ViT
Each frame gets a small muted label top-left so the GIF reads without its captions."""
import os
from PIL import Image, ImageDraw, ImageFont
D = os.path.dirname(os.path.abspath(__file__)); UP = os.path.dirname(D)
import matplotlib
FONT = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")  # ships with matplotlib, same on every OS
def gif(out, items, ms=2600):
    ims = []
    for p, lab in items:                                     # crop each panel to its ink, so frames share a scale
        im = Image.open(p).convert("RGBA"); bg0 = Image.new("RGBA", im.size, "white"); bg0.alpha_composite(im)
        box = Image.eval(bg0.convert("L"), lambda v: 255 if v < 245 else 0).getbbox()
        im = bg0.convert("RGB").crop((max(box[0] - 40, 0), max(box[1] - 40, 0), min(box[2] + 40, im.width), min(box[3] + 40, im.height)))
        ims.append((im, lab))
    W, H, TOP = 1600, 1000, 90                              # one 16:10 canvas; each panel scaled to fit it
    f = ImageFont.truetype(FONT, 38) if os.path.exists(FONT) else ImageFont.load_default()
    frames = []
    for im, lab in ims:
        s = min((W - 80) / im.width, (H - TOP - 40) / im.height, 1.0)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        bg = Image.new("RGB", (W, H), "white")
        bg.paste(im, ((W - im.width) // 2, TOP + (H - TOP - im.height) // 2))
        ImageDraw.Draw(bg).text((40, 30), lab, fill="#8a8a8a", font=f)
        frames.append(bg.quantize(colors=128, method=Image.MEDIANCUT))
    frames[0].save(os.path.join(D, out), save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)
    print(out, len(frames), os.path.getsize(os.path.join(D, out)) // 1024, "KB")
gif("s0-architectures.gif", [(os.path.join(UP, f), l) for f, l in [
    ("s1-arch-cnn.png", "CNN"), ("s1-arch-rnn.png", "RNN"), ("s1-arch-lstm.png", "LSTM"), ("s1-arch-unet.png", "U-Net"),
    ("s1-arch-gnn.png", "GNN"), ("s1-arch-transformer.png", "Transformer block"),
    ("s1-self-attention.png", "Self-attention"), ("s1-multi-head.png", "Multi-head attention")]])
gif("s4-history.gif", [(os.path.join(D, f), l) for f, l in [
    ("s4-arch-lenet.png", "LeNet · 1989"), ("s4-arch-alexnet.png", "AlexNet · 2012"), ("s4-arch-vgg.png", "VGG · 2014"),
    ("s4-arch-resnet.png", "ResNet · 2015"), ("s4-arch-vit.png", "ViT · 2020")]], ms=2800)
