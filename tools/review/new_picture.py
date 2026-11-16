"""Add a picture that is new in the doc to tools/review/doc-image-map.tsv.

    new_picture.py TAB BLOB ASSET FILE "ALT TEXT"

FILE is the picture as downloaded from the doc. If it matches a figure the scripts build (same look
at 256 x 256, frame by frame for GIFs), the map points at that build output and nothing is
committed. Otherwise FILE is copied to assets/figures/d<day>-<tab>-<slug>.<ext> (committed: no script
makes it) and the map points there. Prints which of the two happened.
"""
from __future__ import annotations

import csv
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from deck import TABS

ROOT = Path(__file__).resolve().parents[2]
MAP = ROOT / "tools" / "review" / "doc-image-map.tsv"
BUILT = ROOT / "assets" / "figures" / "doc"
MATCH = 0.003  # mean absolute grey-level difference at 256 x 256, plus an aspect-ratio penalty: a new
               # version of a figure (changed numbers, a moved label) must not pass for the old one


def frames(p: Path, k: int = 6) -> tuple[int, float, list[np.ndarray]]:
    im = Image.open(p)
    n = getattr(im, "n_frames", 1)
    out = []
    for i in sorted(set(np.linspace(0, n - 1, min(k, n)).astype(int))):
        im.seek(i)
        out.append(np.asarray(im.convert("L").resize((256, 256)), dtype=float) / 255)
    return n, im.size[0] / im.size[1], out


def distance(a, b) -> float:
    (n1, r1, f1), (n2, r2, f2) = a, b
    m = min(len(f1), len(f2))
    d = np.mean([np.abs(f1[i * len(f1) // m] - f2[i * len(f2) // m]).mean() for i in range(m)])
    return float(d + abs(np.log(r1 / r2)) + 0.01 * abs(n1 - n2) / max(n1, n2))


def main() -> None:
    tab, blob, asset, file, alt = sys.argv[1:6]
    src = Path(file)
    sig = frames(src)
    gif = src.suffix.lower() == ".gif"
    def same_shape(p: Path) -> bool:  # an aspect-ratio gap alone would exceed MATCH: no need to decode it
        with Image.open(p) as im:
            return abs(math.log(im.width / im.height / sig[1])) < MATCH
    cands = [p for p in BUILT.rglob("*") if p.suffix.lower() == (".gif" if gif else ".png") and same_shape(p)]
    best = min(((distance(sig, frames(p)), p) for p in cands), default=(9.0, None), key=lambda x: x[0])
    if best[1] is not None and best[0] < MATCH:
        target = best[1].relative_to(ROOT)
        how = f"matches build output {target} (distance {best[0]:.3f}): nothing to commit"
    else:
        slug = "-".join(re.findall(r"[a-z0-9]+", alt.lower())[:6]) or "picture"
        stem = f"d{TABS[tab]}-{tab}-{slug}"
        target = Path("assets/figures") / f"{stem}{src.suffix.lower()}"
        k = 2
        while (ROOT / target).exists():
            target = target.with_name(f"{stem}-{k}{src.suffix.lower()}")
            k += 1
        shutil.copyfile(src, ROOT / target)
        how = f"no script makes it: copied to {target} (commit it)"
    rows = list(csv.DictReader(MAP.open(), delimiter="\t"))
    index = 1 + max((int(r["index"]) for r in rows if r["tab"] == tab), default=-1)
    rows.append({"tab": tab, "index": str(index), "blob": blob, "asset": asset, "file": str(target), "alt": alt})
    with MAP.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"[{tab}] {alt[:60]!r}: {how}")


if __name__ == "__main__":
    main()
