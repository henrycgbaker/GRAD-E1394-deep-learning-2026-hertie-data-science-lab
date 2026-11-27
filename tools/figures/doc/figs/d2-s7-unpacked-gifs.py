"""S7 (Henry, 2026-11-26; extended the same day to every multi-frame figure of S7): the doc shows each click-through sequence of d2-s6-attn-unpacked as ONE GIF (the slides keep
the PNG frames as click-throughs). Assembles d2-s6-c-{vectors,qk,softmax,av,flow}-N.png (run d2-s6-attn-unpacked.py
first) into d2-s6-c-{key}.gif: 2.2 s per frame, 5 s on the last."""
import glob
import os
import re
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MAXW = 1800
SEQS = [f"d2-s6-c-{k}" for k in ("idea", "vectors", "score", "dot", "weights", "blend", "roles", "qk", "softmax", "av", "flow")]
SEQS += [f"d2-s6-variant-{k}" for k in ("self", "causal", "cross")]   # run d2-s6-variants-build.py first
for key in SEQS:
    files = sorted(glob.glob(os.path.join(HERE, f"{key}-[0-9]*.png")),
                   key=lambda f: int(re.search(r"-(\d+)\.png$", f).group(1)))
    frames = []
    for f in files:
        im = Image.open(f).convert("RGB")
        if im.width > MAXW:
            im = im.resize((MAXW, round(im.height * MAXW / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    dur = [2200] * (len(frames) - 1) + [5000]
    frames[0].save(os.path.join(HERE, f"{key}.gif"), save_all=True, append_images=frames[1:], duration=dur,
                   loop=0, optimize=True)
    print(key, len(frames))
