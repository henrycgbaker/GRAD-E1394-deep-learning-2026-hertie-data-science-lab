"""Regenerate every scripted figure in assets/figures/.

A figure written by one of the fig_*.py scripts is regenerated here, so edit the script, not the SVG.
The remaining diagrams are hand-drawn SVG files in assets/figures/ and are edited directly.
Data plots and scripted diagrams come from the fig_*.py scripts next to this file (numpy + matplotlib, no network,
deterministic). Run from the repo root:

    uv run python tools/figures/make_figures.py

After running the scripts, every SVG gets one fix: matplotlib writes maths and some glyphs with a bare
font-family 'DejaVu Sans', which browsers without that font render in a serif fallback. We widen it
to the house sans stack (keeping DejaVu Sans last), so text looks the same as in the hand-drawn figures.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = HERE.parents[1] / "assets" / "figures"
STACK = "'Source Sans 3', 'Source Sans Pro', 'Segoe UI', 'Helvetica Neue', 'Arial', 'DejaVu Sans', sans-serif"


def fix_fonts(svg: Path) -> bool:
    text = svg.read_text(encoding="utf-8")
    new = text.replace("font-family: 'DejaVu Sans';", f"font-family: {STACK};")
    new = new.replace("font-family: 'DejaVu Sans'\"", f"font-family: {STACK}\"")
    if new != text:
        svg.write_text(new, encoding="utf-8")
        return True
    return False


def main() -> int:
    scripts = sorted(HERE.glob("fig_*.py"))
    for s in scripts:
        print(f"running {s.name}")
        runpy.run_path(str(s), run_name="__main__")
    fixed = [p.name for p in sorted(FIGS.glob("*.svg")) if fix_fonts(p)]
    print(f"font stack widened in {len(fixed)} file(s): {', '.join(fixed) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
