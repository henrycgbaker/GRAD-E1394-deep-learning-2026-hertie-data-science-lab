"""Composite: new single-hidden network (left) + original matrix half (right) -> s1-net-and-matrices.png
usage: python make_combo.py original_combo.png single_hidden.png out.png"""
import sys
from PIL import Image, ImageChops
orig, net, out = sys.argv[1:4]
o = Image.open(orig).convert("RGB")
n = Image.open(net).convert("RGB")
bbox = ImageChops.invert(n).getbbox()
n = n.crop(bbox)
X0, Y0, X1, Y1 = 75, 120, 1006, 972
s = min((X1 - X0) / n.width, (Y1 - Y0) / n.height)
n = n.resize((round(n.width * s), round(n.height * s)), Image.LANCZOS)
o.paste((255, 255, 255), (0, 0, 1100, o.height))
o.paste(n, (X0 + (X1 - X0 - n.width) // 2, Y0 + (Y1 - Y0 - n.height) // 2))
o.save(out)
