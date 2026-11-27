"""S7 'Self, causal, cross' (Henry, 2026-11-27, doc note: "for each of them: start with it all greyed out, and no
'who asks' -> first click through of each adds the 'who asks' together with the X & Q"): an opening frame per variant,
the finished figure (frame 3 of d2-s6-variants-build.py) in pale grey, on the same canvas, so the build reads
greyed -> who asks -> who is looked at -> who may be seen without the picture moving.
Run d2-s6-variants-build.py first. Writes d2-s6-variant-{self,causal,cross}-0.png."""
import os

from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
for v in ("self", "causal", "cross"):
    im = Image.open(os.path.join(HERE, f"d2-s6-variant-{v}-3.png")).convert("RGB")
    grey = ImageOps.grayscale(im).convert("RGB")
    Image.blend(grey, Image.new("RGB", im.size, "white"), 0.72).save(os.path.join(HERE, f"d2-s6-variant-{v}-0.png"))
print("variants grey: 3 frames")
