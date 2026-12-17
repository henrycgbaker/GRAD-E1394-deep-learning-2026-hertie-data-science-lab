"""Build every figure the decks use from the figure scripts in this folder.

Runs each script in this folder (top level first, then figs/), then copies
every PNG/GIF they wrote into assets/figures/doc/ under the same relative path. Both the script
outputs and assets/figures/doc/ are git-ignored: the repo holds the code, the build makes the pictures.

    uv run python tools/figures/doc/build.py          # only scripts that changed (seconds when nothing did)
    uv run python tools/figures/doc/build.py --force  # everything (about 80 s)
    uv run python tools/figures/doc/build.py --copy   # only re-copy outputs already built

Caching: a script is rerun only when the hash of its inputs changes: its own code, every local
module it imports (followed through), the input pictures in figs/, and the Python and matplotlib
versions. The hashes live in assets/figures/doc/.build-cache.json, so deleting that folder (or a
fresh clone) rebuilds everything.

Scripts run in parallel within each stage; anything that fails is retried once on its own
(a few scripts read another script's output) and reported if it still fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "assets" / "figures" / "doc"
CACHE = DEST / ".build-cache.json"
BLOCK, MAX_SHIFT = 8, 6  # a picture keeps its full colours if any 8 px block shifts by more than 6 of 255
HELPERS = {"nn_style.py", "plot_style.py", "s1_common.py", "s34_common.py", "s4_web_common.py", "d2_common.py",
           "s4_arch_minis.py", "build.py", "d2_s5_attn_common.py", "d2_s6_common.py", "d2_s7_llm_common.py"}


def local_imports(path: Path, seen: set[Path]) -> set[Path]:
    """The local modules a script imports, followed through (they sit next to it or one level up)."""
    for name in re.findall(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", path.read_text(), re.M):
        for d in (path.parent, HERE):
            dep = d / f"{name}.py"
            if dep.exists() and dep not in seen:
                seen.add(dep)
                local_imports(dep, seen)
                break
    return seen


def fingerprint(script: Path, env_key: str, inputs: str) -> str:
    h = hashlib.sha256(env_key.encode() + inputs.encode())
    for f in sorted({script, *local_imports(script, set())}):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def run(script: Path) -> tuple[Path, str | None]:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, script.name], cwd=script.parent, env=env, capture_output=True, text=True)
    return script, None if r.returncode == 0 else (r.stderr.strip().splitlines() or ["?"])[-1]


def stage(scripts: list[Path]) -> list[str]:
    if not scripts:
        return []
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        failed = [s for s, err in ex.map(run, scripts) if err]
    errors = []
    for s in failed:  # retry alone: some scripts read what another one wrote
        _, err = run(s)
        if err:
            errors.append(f"{s.relative_to(HERE)}: {err}")
    return errors


def shrink(src: Path, out: Path) -> None:
    """Copy a PNG as a 256-colour picture: the diagrams are flat colour, so this is about a third of the size.
    A picture the palette cannot hold (photographs, smooth gradients, transparency) is copied as it is."""
    from PIL import Image, ImageChops

    im = Image.open(src)
    if im.mode == "P" or (im.mode in {"RGBA", "LA"} and im.getextrema()[-1][0] < 255):
        shutil.copy2(src, out)
        return
    rgb = im.convert("RGB")
    small = rgb.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    diff = ImageChops.difference(rgb, small.convert("RGB")).convert("L")
    blocks = diff.resize((max(1, diff.width // BLOCK), max(1, diff.height // BLOCK)), Image.Resampling.BOX)
    if blocks.getextrema()[1] > MAX_SHIFT:
        shutil.copy2(src, out)
        return
    small.save(out, "PNG", optimize=True)
    if out.stat().st_size >= src.stat().st_size:
        shutil.copy2(src, out)


def copy_one(p: Path) -> None:
    out = DEST / p.relative_to(HERE)
    if out.exists() and out.stat().st_mtime >= p.stat().st_mtime:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".png":
        shrink(p, out)
    else:
        shutil.copy2(p, out)


def copy_outputs() -> int:
    pics = [p for p in HERE.rglob("*") if p.suffix.lower() in {".png", ".gif"} and p.is_file()]
    with ProcessPoolExecutor() as pool:
        list(pool.map(copy_one, pics, chunksize=16))
    return len(pics)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true", help="skip the scripts, only copy their outputs")
    ap.add_argument("--force", action="store_true", help="rerun every script, ignoring the cache")
    a = ap.parse_args()
    errors: list[str] = []
    if not a.copy:
        import matplotlib

        env_key = f"{platform.python_version()} mpl {matplotlib.__version__}"
        inputs = "".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((HERE / "figs").glob("*.jpg")))
        cache = {} if a.force or not CACHE.exists() else json.loads(CACHE.read_text())
        top = sorted(p for p in HERE.glob("*.py") if p.name not in HELPERS)
        figs = sorted(p for p in (HERE / "figs").glob("*.py") if p.name not in HELPERS)
        prints = {str(s.relative_to(HERE)): fingerprint(s, env_key, inputs) for s in top + figs}
        stale = {k for k, v in prints.items() if cache.get(k) != v}
        ran = 0
        for group in (top, figs):
            todo = [s for s in group if str(s.relative_to(HERE)) in stale]
            ran += len(todo)
            errors += stage(todo)
        failed = {e.split(":")[0] for e in errors}
        cache.update({k: v for k, v in prints.items() if k in stale and k not in failed})
        DEST.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache, indent=0, sort_keys=True))
        print(f"ran {ran} of {len(prints)} scripts ({len(prints) - ran} unchanged, skipped)")
    print(f"copied {copy_outputs()} pictures to {DEST.relative_to(HERE.parents[2])}/")
    for e in errors:
        print("FAILED", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
