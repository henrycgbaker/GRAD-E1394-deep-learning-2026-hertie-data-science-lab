"""S7 part E, "Our sentence, without and with position" (Henry, 2026-11-27: "we only want a subset of the frames for
this particular slide"): the two-click version of 'Reading A' for the position slide, from the frames that
d2-s6-attn-unpacked-heatmap-v3.py writes (run it first, with and without D2_NOPOS=1):
  1  frame 3 of v3: the weights A (numbers, plum glow), nothing highlighted
  2  frame 7 of v3: both 'the' rows shaded and boxed in plum, their histograms full purple
     (without position identical, with position the first on court, the second on ban)
Writes d2-s6-c-heatmap-v3-the{,-nopos}-1..2.png, -final.png (= 2, the comparison is the point of the slide) and .gif."""
import os
import shutil
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
for suf in ("", "-nopos"):
    out = f"d2-s6-c-heatmap-v3-the{suf}"
    frames = []
    for k, src in enumerate((3, 7), 1):
        f = os.path.join(HERE, f"d2-s6-c-heatmap-v3-{src}{suf}.png")
        shutil.copy(f, os.path.join(HERE, f"{out}-{k}.png"))
        im = Image.open(f).convert("RGB")
        if im.width > 1800:
            im = im.resize((1800, round(im.height * 1800 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, f"{out}-2.png"), os.path.join(HERE, f"{out}-final.png"))
    frames[0].save(os.path.join(HERE, f"{out}.gif"), save_all=True, append_images=frames[1:], duration=[2600, 5000],
                   loop=0, optimize=True)
    print(out)
