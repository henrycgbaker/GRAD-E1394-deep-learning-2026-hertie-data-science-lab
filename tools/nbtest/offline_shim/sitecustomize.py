"""Offline shim for the notebook smoke tests (tools/nbtest).

Python imports `sitecustomize` automatically at start-up. Putting this
directory first on PYTHONPATH and setting DLW_OFFLINE=1 makes every
download used by the course notebooks (torchvision datasets and weights,
Hugging Face models/tokenizers/datasets/metrics, plain file URLs) return
small synthetic stand-ins, and makes any other network access fail loudly.

With DLW_OFFLINE unset (or not "1") this file does nothing except chain to
any other sitecustomize further down sys.path.
"""
import importlib.util as _ilu
import os as _os
import sys as _sys


def _chain_load_next_sitecustomize():
    """Run the sitecustomize we are shadowing (e.g. the distro's), if any."""
    here = _os.path.dirname(_os.path.abspath(__file__))
    for entry in _sys.path:
        try:
            if _os.path.abspath(entry or ".") == here:
                continue
        except Exception:
            continue
        cand = _os.path.join(entry or ".", "sitecustomize.py")
        if _os.path.isfile(cand):
            spec = _ilu.spec_from_file_location("_dlw_chained_sitecustomize", cand)
            if spec and spec.loader:
                mod = _ilu.module_from_spec(spec)
                try:
                    spec.loader.exec_module(mod)
                except Exception as exc:  # never break interpreter start-up
                    print(f"[DLW_OFFLINE] chained sitecustomize {cand} failed: {exc}", file=_sys.stderr)
            return


_chain_load_next_sitecustomize()

if _os.environ.get("DLW_OFFLINE") == "1":
    # Several harness kernels often run at once on a small machine; torch's default of one
    # intra-op thread per core then oversubscribes the CPU (measured ~20x slower per step).
    # One thread per kernel unless the caller set something else. Test-only: never set in notebooks.
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        _os.environ.setdefault(_var, "1")
    _here = _os.path.dirname(_os.path.abspath(__file__))
    if _here not in _sys.path:
        _sys.path.insert(0, _here)
    import dlw_offline as _dlw_offline

    _dlw_offline.install()
