"""Shrink a self-contained deck or handout by downscaling its oversized embedded PNGs.

GitHub rejects files over 100 MB, and a lecture with many large figures can pass that once
every picture is inlined as base64. Pictures wider than --max-width are resized (colours
kept); everything else is left byte for byte.

    python tools/lectures/shrink_embedded.py _site/lectures/L06_*/slides.html --max-width 2400
"""

import argparse
import base64
import io
import re
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
PNG = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=]+)")
KEYLIKE = re.compile(rb"AKIA[0-9A-Z]{16}|(sk|pk)_(test|live)_[a-zA-Z0-9]{24,}|AIza[0-9A-Za-z_-]{35}")


def shrink(b64: str, max_width: int) -> str:
    raw = base64.b64decode(b64)
    im = Image.open(io.BytesIO(raw))
    if im.width <= max_width:
        return b64
    small = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    for kw in ({"optimize": True}, {"compress_level": 9}, {"compress_level": 6}, {"compress_level": 4}):
        buf = io.BytesIO()
        small.save(buf, "PNG", **kw)
        out = base64.b64encode(buf.getvalue())
        if len(buf.getvalue()) < len(raw) and not KEYLIKE.search(out):
            return out.decode()
    return b64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--max-width", type=int, default=2400)
    args = ap.parse_args()
    for path in args.files:
        html = path.read_text(encoding="utf-8")
        cache: dict[str, str] = {}

        def repl(m: re.Match) -> str:
            b64 = m.group(1)
            if b64 not in cache:
                cache[b64] = shrink(b64, args.max_width)
            return "data:image/png;base64," + cache[b64]

        new = PNG.sub(repl, html)
        path.write_text(new, encoding="utf-8")
        changed = sum(1 for k, v in cache.items() if k != v)
        print(f"{path}: {len(html) / 1e6:.1f} MB -> {len(new) / 1e6:.1f} MB ({changed} of {len(cache)} pictures resized)")


if __name__ == "__main__":
    main()
