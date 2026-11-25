"""Regenerate every workshop figure: python render_all.py  (writes png/<name>.png)."""
import glob, os, runpy, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
only = sys.argv[1:]  # optional name filters, e.g. python render_all.py s6_
for f in sorted(glob.glob(os.path.join(here, "figs", "*.py"))):
    if only and not any(k in os.path.basename(f) for k in only):
        continue
    runpy.run_path(f, run_name="__main__")
