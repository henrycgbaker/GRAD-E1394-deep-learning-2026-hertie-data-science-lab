"""Render the lecture decks while editing them.

    deck.py sync           build changed figures, re-render the dev deck of every lecture whose
                           slides.qmd changed (seconds; the browser reloads itself); --full adds
                           slides + handout
    deck.py dev [folders]  re-render the dev decks that changed, only the named lecture folders if given
    deck.py full [--force] slides + handout of every changed lecture into _site/ (--force: all of them)
    deck.py serve          serve the dev decks with live reload on http://localhost:8766/
    deck.py check          overflow check of the dev decks: every slide that runs past the bottom

Dev decks (lectures/<folder>/_dev.html, git-ignored) are one lecture each, link their pictures
instead of embedding them and skip Jupyter (no slide executes code): a few seconds per lecture
against about a minute for its full slides and handout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PORT = 8766
PY = sys.executable
L = ROOT / "lectures"
STAMPS, RELOAD = L / ".dev-stamps.json", L / "_dev-reload.json"  # both keyed by lecture folder
FOLDERS = sorted(q.parent.name for q in L.glob("*/slides.qmd"))

THEME = sorted((ROOT / "_theme").glob("*"))


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, **kw)


def quarto(*args: str) -> None:
    env = {**os.environ, "QUARTO_PYTHON": str(ROOT / ".venv" / "bin" / "python")}
    r = sh(["quarto", "render", *args], env=env, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"quarto render {' '.join(args)} failed:\n{r.stderr[-3000:]}")


def fingerprint(qmds: list[Path], extra: str = "") -> str:
    h = hashlib.sha256(extra.encode())
    for f in [*qmds, *THEME]:
        h.update(f.name.encode() + f.read_bytes())
    for q in qmds:
        for pic in sorted(set(re.findall(r"\.\./\.\./(assets/[^)\s]+)", q.read_text()))):
            p = ROOT / pic
            h.update(pic.encode() + (p.read_bytes() if p.exists() else b"missing"))
    return h.hexdigest()


def load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


# ---- steps
def figures(force: bool = False) -> None:
    r = sh([PY, "tools/figures/doc/build.py", *(["--force"] if force else [])], capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[0] if r.stdout.strip() else "", file=sys.stderr if r.returncode else sys.stdout)
    if r.returncode:
        print(r.stdout + r.stderr)


def dev_source(folder: str) -> str:
    """The lecture's slides.qmd with its YAML cut down for speed: revealjs only, pictures linked, no Jupyter,
    live reload. The body is copied verbatim."""
    _, head, body = (L / folder / "slides.qmd").read_text().split("---", 2)
    meta = yaml.safe_load(head)
    for k in ("jupyter", "execute"):
        meta.pop(k, None)
    meta["engine"] = "markdown"
    meta["title"] = f"DEV · {meta['title']}"
    rv = meta["format"]["revealjs"]
    rv["self-contained"] = False
    rv["include-after-body"] = "../../_theme/dev-reload.html"
    meta["format"] = {"revealjs": rv}
    return f"---\n{yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)}---{body}"


def dev(folders: list[str] | None = None) -> list[str]:
    """Render the dev deck of each lecture (only the named ones, if given) whose inputs changed."""
    stamps, reload = load(STAMPS), load(RELOAD)
    done = []
    for folder in FOLDERS:
        src, html = L / folder / "_dev.qmd", L / folder / "_dev.html"
        doc = dev_source(folder)
        if not src.exists() or src.read_text() != doc:
            src.write_text(doc)
        fp = fingerprint([src])
        if (folders is not None and folder not in folders) or (stamps.get(folder) == fp and html.exists()):
            continue
        t0 = time.time()
        quarto(str(src.relative_to(ROOT)), "--to", "revealjs")
        stamps[folder] = fp
        reload[folder] = time.time()
        STAMPS.write_text(json.dumps(stamps, indent=1))
        RELOAD.write_text(json.dumps(reload))
        print(f"[{folder}] dev deck rendered in {time.time() - t0:.0f} s: http://localhost:{PORT}/{html.relative_to(ROOT)}")
        done.append(folder)
    if not done:
        print("dev decks up to date")
    return done


def full(force: bool = False) -> None:
    """Slides + handout of each lecture into _site/, skipped per lecture when nothing it uses changed."""
    done = []
    for folder in FOLDERS:
        qmd, out = L / folder / "slides.qmd", ROOT / "_site" / "lectures" / folder
        stamp = out / ".render-stamp"
        fp = fingerprint([qmd])
        if not force and stamp.exists() and stamp.read_text() == fp and (out / "slides.html").exists() and (out / "handout.html").exists():
            continue
        t0 = time.time()
        quarto(str(qmd.relative_to(ROOT)))
        stamp.write_text(fp)
        print(f"[{folder}] slides + handout rendered in {time.time() - t0:.0f} s: {out.relative_to(ROOT)}/slides.html, handout.html")
        done.append(folder)
    if not done:
        print("full render skipped: nothing the lectures use has changed (--force to render anyway)")


def serving_dir() -> Path | None:
    """The folder the process listening on PORT runs from (None when nothing listens)."""
    pid = sh(["lsof", "-ti", f"tcp:{PORT}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
    if not pid:
        return None
    cwd = sh(["lsof", "-a", "-p", pid[0], "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout.splitlines()
    return Path(cwd[-1][1:]) if cwd and cwd[-1].startswith("n") else Path("?")


def serve() -> None:
    """Serve this checkout on PORT. A server left running from another checkout (the main one, or another
    worktree) would show that checkout's decks, so it is stopped and replaced."""
    here = serving_dir()
    if here is not None and here.resolve() != ROOT.resolve():
        sh(["pkill", "-f", f"http.server {PORT}"])
        time.sleep(0.5)
        print(f"stopped the server on :{PORT}, which was serving {here}")
        here = None
    if here is None:
        subprocess.Popen([PY, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        print(f"serving {ROOT} on http://localhost:{PORT}/ (stop: pkill -f 'http.server {PORT}')")
    else:
        print(f"already serving {ROOT} on http://localhost:{PORT}/")
    for folder in FOLDERS:
        print(f"  {folder}: http://localhost:{PORT}/{(L / folder / '_dev.html').relative_to(ROOT)}")


def check() -> None:
    """Slides that run past the bottom of the frame (tools/review/overflow.py; needs uv and Google Chrome)."""
    dev(None)
    decks = [str(L / folder / "_dev.html") for folder in FOLDERS if (L / folder / "_dev.html").exists()]
    sys.exit(sh(["uv", "run", "-q", "--with", "playwright", "python", "tools/review/overflow.py", *decks]).returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync")
    s.add_argument("--full", action="store_true")
    d = sub.add_parser("dev")
    d.add_argument("folders", nargs="*", choices=[*FOLDERS, []])
    f = sub.add_parser("full")
    f.add_argument("--force", action="store_true")
    sub.add_parser("serve")
    sub.add_parser("check")
    a = ap.parse_args()

    if a.cmd == "check":
        check()
    elif a.cmd == "serve":
        serve()
    else:
        figures()
        if a.cmd == "sync":  # the .qmd are edited by hand: render what changed, convert nothing
            if not dev(None) and not a.full:
                print("no lecture changed")
            if a.full:
                full()
        elif a.cmd == "dev":
            dev(a.folders or None)
        elif a.cmd == "full":
            full(a.force)


if __name__ == "__main__":
    main()
