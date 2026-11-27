"""S6 · Where the causal mask goes: inside the attention of every block, nowhere else.
Two frames (encoder / decoder) + a GIF, replacing the old toggle widget. Attention TEAL;
MLP and plumbing neutral; the head is the only other thing that changes (its output)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

def frame(decoder: bool, k: int):
    fig, ax = canvas(12.4, 4.4)
    yc = 2.0
    # input X
    box(ax, 0.75, yc, 0.9, 0.7, r"$X$", edge=INK, lw=2.2, size=BASE + 4)
    label(ax, 0.75, yc - 0.62, r"$n \times d$", color=GREY, size=SMALL)
    # body frame
    box(ax, 5.55, yc, 7.6, 3.15, edge=RULE, fill=PANEL, lw=1.4, ls=(0, (5, 3)), z=0)
    label(ax, 5.55, yc + 1.82, r"body: $N$ transformer blocks", color=GREY, size=SMALL + 1)
    xs = [2.85, 5.15, 8.25]
    names = [r"block 1", r"block 2", r"block $N$"]
    for x, nm in zip(xs, names):
        box(ax, x, yc, 2.0, 2.55, edge=INK, lw=2.4, z=1)
        # attention sub-box with a 5x5 mask grid
        accent_box(ax, x, yc + 0.48, 1.72, 1.35, color=TEAL, lw=2.0, z=2)
        label(ax, x, yc + 0.98, "attention", size=SMALL + 1)
        m, c = 5, 0.16
        gx, gy = x - m * c / 2, yc + 0.02
        for i in range(m):
            for j in range(m):
                on = (j <= i) or not decoder
                ax.add_patch(Rectangle((gx + j * c, gy + (m - 1 - i) * c), c, c,
                                       fc=tint(TEAL, 0.7) if on else WHITE, ec="#b0b0b0",
                                       lw=0.6, zorder=3))
        box(ax, x, yc - 0.8, 1.72, 0.55, "MLP", edge="#a0a0a0", lw=1.6, size=SMALL + 2, z=2)
        label(ax, x, yc - 1.5, nm, color=GREY, size=SMALL)
    arrow(ax, (1.2, yc), (1.85, yc))
    arrow(ax, (3.85, yc), (4.15, yc))
    arrow(ax, (6.15, yc), (6.55, yc))
    label(ax, 6.7, yc, r"$\cdots$", color=GREY, size=BASE + 2)
    arrow(ax, (6.85, yc), (7.25, yc))
    arrow(ax, (9.25, yc), (10.05, yc))
    # head
    box(ax, 10.95, yc, 1.7, 0.7, "head", edge=INK, lw=2.2, size=BASE + 1)
    label(ax, 10.95, yc - 0.62, "the next token" if decoder else "a class per text",
          color=GREY, size=SMALL)
    title = "decoder (GPT): causal mask" if decoder else "encoder (BERT): no mask"
    label(ax, 6.2, 4.15, title, size=BASE + 3, **BOLD)
    return save(fig, f"s6_mask_in_body-{k}")

paths = [frame(False, 0), frame(True, 1)]

from PIL import Image
ims = [Image.open(p).convert("RGB") for p in paths]
W = max(i.width for i in ims); H = max(i.height for i in ims)
canv = []
for im in ims:
    bg = Image.new("RGB", (W, H), "white"); bg.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    canv.append(bg.resize((W // 2, H // 2), Image.LANCZOS))
gif = os.path.join(OUT, "s6_mask_in_body.gif")
canv[0].save(gif, save_all=True, append_images=canv[1:], duration=1500, loop=0, optimize=True)
print(gif)
