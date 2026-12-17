#!/usr/bin/env python3
"""Execute course notebooks end-to-end, offline, and report PASS/FAIL.

Offline (default): a smoke test for *code paths* (syntax, shapes, API misuse,
cells that depend on missing state). Every download is replaced by a small
synthetic stand-in (see offline_shim/), so the numbers printed are meaningless.

Online (--online): the real thing — real downloads and models. Downloads land in
each notebook folder's data/ (git-ignored) and are reused by later runs.

    python tools/nbtest/run.py labs/labs-workshop-proposed/03_*.ipynb labs/lab-02*.ipynb
    python tools/nbtest/run.py --all -j 3
    python tools/nbtest/run.py --all --online --save-executed _executed/
    python tools/nbtest/run.py --online --failed --save-executed _executed/   # resume

Notebooks run in a temporary copy of the repo, so outputs and downloaded
files never land in the source tree.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SHIM = HERE / "offline_shim"
ALL_GLOBS = ["labs/*.ipynb", "labs/labs-workshop-proposed/*.ipynb"]
COPY_IGNORE = shutil.ignore_patterns(".git", "_site", "_freeze", ".quarto", "data", "runs", "mlruns",
                                     "__pycache__", ".ipynb_checkpoints", "*.pt", "*.pth", "*.ckpt",
                                     ".venv", "venv")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
QUICK_FALSE = re.compile(r"^(\s*QUICK\s*=\s*)False\b", re.M)


@dataclass
class Result:
    notebook: str
    ok: bool
    seconds: float
    cell_index: int | None = None       # index among all cells (0-based)
    code_cell_number: int | None = None  # 1-based among code cells
    cell_head: str = ""
    error: str = ""
    traceback_tail: str = ""
    notes: list[str] = field(default_factory=list)
    shim_lines: list[str] = field(default_factory=list)


ONLINE = False  # set by --online: real downloads, no fakes, the user's own HF/torch caches


def _env(tmp: Path) -> dict:
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    if not ONLINE:
        env["DLW_OFFLINE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join([str(SHIM)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        env.setdefault("DLW_OFFLINE_CACHE", str(tmp / "_dlw_hf_cache"))
        env["HF_HOME"] = str(tmp / "_hf_home")
        env["TORCH_HOME"] = str(tmp / "_torch_home")
    env["MPLCONFIGDIR"] = str(tmp / "_mpl")
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["TQDM_DISABLE"] = "1"
    env["PYDEVD_DISABLE_FILE_VALIDATION"] = "1"
    return env


def _outputs_text(cell) -> str:
    parts = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            parts.append(o.get("text", ""))
    return "".join(parts)


def _short_traceback(tb: str, tail: int = 12) -> str:
    """The frame in the notebook cell (where the student's code failed),
    then the last lines of the traceback (the actual error)."""
    lines = ANSI.sub("", tb).rstrip().splitlines()
    cell_frame: list[str] = []
    for i, line in enumerate(lines):
        if line.startswith(("Cell In[", "Input In [")):
            for l in lines[i:]:
                if not l.strip():
                    break
                cell_frame.append(l)
            break
    last = lines[-tail:]
    if cell_frame and cell_frame[0] not in last:
        return "\n".join(cell_frame + ["    ..."] + last)
    return "\n".join(last)


def run_one(name: str, staged_path: str, timeout: int, save_dir: str | None, kernel: str) -> Result:
    """Execute one staged notebook copy in a fresh kernel."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

    src = Path(staged_path)
    nb = nbformat.read(src, as_version=4)
    notes = []
    for c in nb.cells:
        if c.cell_type == "code" and QUICK_FALSE.search(c.source):
            c.source = QUICK_FALSE.sub(r"\1True", c.source)
            notes.append("QUICK = False found in the notebook; forced to True for the smoke test")

    current = {"index": None}

    def on_cell_execute(cell, cell_index, **_):
        current["index"] = cell_index

    client = NotebookClient(nb, timeout=timeout, kernel_name=kernel, allow_errors=False,
                            record_timing=False, on_cell_execute=on_cell_execute,
                            resources={"metadata": {"path": str(src.parent)}})
    t0 = time.time()
    res = Result(name, True, 0.0, notes=notes)
    kernel_log = tempfile.NamedTemporaryFile("w+", prefix="kernel-", suffix=".log", delete=False)
    try:
        # the kernel's own stderr (start-up warnings, C-level crashes) goes to a log
        client.execute(stderr=kernel_log, stdout=kernel_log)
    except CellExecutionError as exc:
        res.ok = False
        res.error = f"{getattr(exc, 'ename', 'Error')}: {getattr(exc, 'evalue', '')}"
        res.traceback_tail = _short_traceback(str(getattr(exc, "traceback", "") or exc))
    except CellTimeoutError as exc:
        res.ok = False
        res.error = f"CellTimeoutError: cell exceeded {timeout}s"
        res.traceback_tail = ANSI.sub("", str(exc))[-1500:]
    except DeadKernelError as exc:
        res.ok = False
        res.error = f"DeadKernelError: {exc} (out of memory? segfault?)"
        kernel_log.flush()
        kernel_log.seek(0)
        res.traceback_tail = "kernel log tail:\n" + "\n".join(kernel_log.read().splitlines()[-15:])
    except Exception as exc:  # kernel failed to start, etc.
        res.ok = False
        res.error = f"{type(exc).__name__}: {exc}"
    res.seconds = time.time() - t0
    kernel_log.close()
    os.unlink(kernel_log.name)

    idx = current["index"]
    if not res.ok and idx is not None:
        res.cell_index = idx
        res.code_cell_number = sum(1 for c in nb.cells[: idx + 1] if c.cell_type == "code")
        res.cell_head = "\n".join(nb.cells[idx].source.splitlines()[:8])

    for c in nb.cells:
        for line in _outputs_text(c).splitlines():
            if line.startswith("[DLW_OFFLINE]"):
                res.shim_lines.append(line)
    if res.ok:
        bad = [l for l in res.shim_lines if "blocked network" in l or "no fake for" in l or "no offline fake" in l]
        if bad:
            res.notes.append("passed, but the notebook caught a refused network call: " + bad[0])

    if save_dir:
        out = Path(save_dir) / (name.lstrip("/") if os.path.isabs(name) else name)
        out.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(nb, out)
    return res


def _print(res: Result, verbose: bool) -> None:
    status = "PASS" if res.ok else "FAIL"
    print(f"{status}  {res.notebook}  ({res.seconds:.1f}s)", flush=True)
    for n in res.notes:
        print(f"      note: {n}")
    if not res.ok:
        if res.cell_index is not None:
            print(f"      failing cell: #{res.cell_index} (code cell {res.code_cell_number})")
            for line in res.cell_head.splitlines():
                print(f"      |  {line}")
        print(f"      error: {res.error}")
        if res.traceback_tail:
            print("      traceback (tail):")
            for line in res.traceback_tail.splitlines():
                print(f"        {line}")
    if verbose and res.shim_lines:
        print(f"      offline fakes used ({len(res.shim_lines)}):")
        for line in dict.fromkeys(res.shim_lines):
            print(f"        {line}")


def _collect(patterns: list[str], use_all: bool) -> list[Path]:
    pats = list(patterns) + (ALL_GLOBS if use_all else [])
    found: list[Path] = []
    for p in pats:
        pp = Path(p)
        absolute = pp if pp.is_absolute() else (Path.cwd() / pp)
        matches = glob.glob(str(absolute)) or glob.glob(str(REPO / p))
        if not matches and not use_all:
            print(f"warning: no notebook matches {p!r}", file=sys.stderr)
        for m in sorted(matches):
            mp = Path(m).resolve()
            if mp.suffix == ".ipynb" and ".ipynb_checkpoints" not in mp.parts and mp not in found:
                found.append(mp)
    return found


def _stage(nbs: list[Path], tmp: Path) -> list[tuple[str, str]]:
    """Copy the repo (and the folder of any notebook outside it) into tmp.
    Returns (display name, path relative to tmp) pairs."""
    staged = []
    shutil.copytree(REPO, tmp / "repo", ignore=COPY_IGNORE)
    ext_dirs: dict[Path, str] = {}
    for nb in nbs:
        try:
            rel = nb.relative_to(REPO)
            staged.append((str(rel), str(Path("repo") / rel)))
        except ValueError:  # outside the repo: copy its folder alongside
            if nb.parent not in ext_dirs:
                ext_dirs[nb.parent] = f"external{len(ext_dirs)}"
                shutil.copytree(nb.parent, tmp / ext_dirs[nb.parent], ignore=COPY_IGNORE)
            staged.append((str(nb), str(Path(ext_dirs[nb.parent]) / nb.name)))
    return staged


def _last_path() -> Path:
    # online and offline results are kept apart: passing on fake data says nothing about real data
    return REPO / (".nbtest-last-online.json" if ONLINE else ".nbtest-last.json")


def _display(nb: Path) -> str:
    try:
        return str(nb.relative_to(REPO))
    except ValueError:
        return str(nb)


def _load_last() -> dict:
    import json
    try:
        return json.loads(_last_path().read_text())
    except Exception:
        return {}


def _save_last(d: dict) -> None:
    import json
    try:
        _last_path().write_text(json.dumps(d, indent=1, sort_keys=True))
    except OSError:
        pass


def _link_caches(staged: list[tuple[str, str]], tmp: Path) -> None:
    """Online runs: point each notebook folder's data/ and checkpoints/ at the real ones in the repo
    (both git-ignored), so downloads and trained weights survive between runs."""
    for name, rel in staged:
        nb_dir = (tmp / rel).parent
        try:
            real_dir = (REPO / name).parent
        except Exception:
            continue
        if not real_dir.is_dir():
            continue
        for sub in ("data", "checkpoints"):
            real, link = real_dir / sub, nb_dir / sub
            real.mkdir(exist_ok=True)
            if link.is_symlink():
                continue
            if link.exists():
                shutil.rmtree(link)
            link.symlink_to(real, target_is_directory=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebooks", nargs="*", help="notebook paths or globs (relative to repo root or cwd)")
    ap.add_argument("--all", action="store_true", help="run " + " and ".join(ALL_GLOBS))
    ap.add_argument("--timeout", type=int, default=None,
                    help="per-cell timeout in seconds (default 600 offline, 1800 with --online: first downloads are slow)")
    ap.add_argument("-j", "--jobs", type=int, default=1, help="notebooks to run in parallel (default 1)")
    ap.add_argument("--kernel", default="python3", help="Jupyter kernel name (default python3)")
    ap.add_argument("--keep", action="store_true", help="keep the temporary repo copy and print its path")
    ap.add_argument("--save-executed", metavar="DIR", help="write executed notebooks (with outputs) under DIR")
    ap.add_argument("--online", action="store_true",
                    help="real run: no offline fakes, real downloads and models (use with --save-executed to review outputs)")
    ap.add_argument("--failed", action="store_true",
                    help="only run notebooks that failed or did not run last time (results of the previous run in the same mode)")
    ap.add_argument("-v", "--verbose", action="store_true", help="list the offline fakes each notebook used")
    args = ap.parse_args(argv)
    global ONLINE
    ONLINE = args.online
    try:
        import nbclient, nbformat  # noqa: F401
    except ImportError:
        sys.exit("nbtest: nbclient/nbformat are missing — install the requirements first "
                 "(uv pip install -r requirements.txt).")

    if args.timeout is None:
        args.timeout = 1800 if ONLINE else 600
    nbs = _collect(args.notebooks, args.all or (args.failed and not args.notebooks))
    last = _load_last()
    if args.failed:
        nbs = [nb for nb in nbs if not last.get(_display(nb), False)]
        print(f"nbtest: --failed: {len(nbs)} notebook(s) did not pass last time")
    if not nbs:
        print("no notebooks to run", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="dlw-nbtest-"))
    staged = _stage(nbs, tmp)
    if ONLINE:
        _link_caches(staged, tmp)
    os.environ.update(_env(tmp))  # kernels inherit this environment
    save_dir = os.path.abspath(args.save_executed) if args.save_executed else None
    mode = "ONLINE (real downloads, no fakes)" if ONLINE else "offline shim on"
    print(f"nbtest: {len(nbs)} notebook(s), {mode}, per-cell timeout {args.timeout}s, jobs {args.jobs}")
    print(f"nbtest: working copy {tmp}\n", flush=True)

    t0 = time.time()
    results: list[Result] = []
    try:
        if args.jobs > 1:
            with cf.ProcessPoolExecutor(max_workers=args.jobs) as ex:
                futs = {ex.submit(run_one, name, str(tmp / rel), args.timeout, save_dir, args.kernel): name
                        for name, rel in staged}
                for f in cf.as_completed(futs):
                    try:
                        r = f.result()
                    except Exception as exc:
                        r = Result(futs[f], False, 0.0, error=f"runner crashed: {exc!r}")
                    results.append(r)
                    _print(r, args.verbose)
        else:
            for name, rel in staged:
                r = run_one(name, str(tmp / rel), args.timeout, save_dir, args.kernel)
                results.append(r)
                _print(r, args.verbose)
    except KeyboardInterrupt:
        print("\nnbtest: interrupted — summary of what finished so far:")
    finally:
        if args.keep:
            print(f"\nnbtest: kept working copy at {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    for r in results:
        last[r.notebook] = r.ok
    _save_last(last)
    not_run = [name for name, _ in staged if name not in {r.notebook for r in results}]
    if not_run:
        print("not run: " + ", ".join(not_run) + "   (rerun with --failed)")
    n_fail = sum(not r.ok for r in results)
    print(f"\nnbtest: {len(results) - n_fail} passed, {n_fail} failed, {time.time() - t0:.0f}s total")
    if n_fail:
        print("failed: " + ", ".join(r.notebook for r in results if not r.ok))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
