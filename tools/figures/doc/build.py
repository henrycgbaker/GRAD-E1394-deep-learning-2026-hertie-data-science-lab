"""Build every figure the Day 1 deck takes from the SSOT doc's figure scripts.

Runs each script in this folder (top level first, then figs/, then the series GIFs), then copies
every PNG/GIF they wrote into assets/figures/doc/ under the same relative path. Both the script
outputs and assets/figures/doc/ are git-ignored: the repo holds the code, the build makes the pictures.

    uv run python tools/figures/doc/build.py          # everything (a few minutes)
    uv run python tools/figures/doc/build.py --copy   # only re-copy outputs already built

Scripts run in parallel within each stage; anything that fails is retried once on its own
(a few scripts read another script's output) and reported if it still fails.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "assets" / "figures" / "doc"
HELPERS = {"nn_style.py", "plot_style.py", "s1_common.py", "s34_common.py", "s4_web_common.py", "d2_common.py",
           "s4_arch3d.py", "s4_arch_minis.py", "make_combo.py", "make_series_gif.py", "build.py"}


def run(script: Path) -> tuple[Path, str | None]:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    r = subprocess.run([sys.executable, script.name], cwd=script.parent, env=env, capture_output=True, text=True)
    return script, None if r.returncode == 0 else (r.stderr.strip().splitlines() or ["?"])[-1]


def stage(scripts: list[Path]) -> list[str]:
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as ex:
        failed = [s for s, err in ex.map(run, scripts) if err]
    errors = []
    for s in failed:  # retry alone: some scripts read what another one wrote
        _, err = run(s)
        if err:
            errors.append(f"{s.relative_to(HERE)}: {err}")
    return errors


def copy_outputs() -> int:
    n = 0
    for p in HERE.rglob("*"):
        if p.suffix.lower() in {".png", ".gif"} and p.is_file():
            out = DEST / p.relative_to(HERE)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--copy", action="store_true", help="skip the scripts, only copy their outputs")
    a = ap.parse_args()
    errors: list[str] = []
    if not a.copy:
        top = sorted(p for p in HERE.glob("*.py") if p.name not in HELPERS)
        figs = sorted(p for p in (HERE / "figs").glob("*.py") if p.name not in HELPERS)
        for group in (top, figs, [HERE / "figs" / "make_series_gif.py"]):
            errors += stage(group)
    print(f"copied {copy_outputs()} pictures to {DEST.relative_to(HERE.parents[2])}/")
    for e in errors:
        print("FAILED", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
