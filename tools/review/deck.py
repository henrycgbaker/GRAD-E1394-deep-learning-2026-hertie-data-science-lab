"""The decks: the .qmd files are the baseline and own the slides; the SSOT docs own the words.

Claude carries each doc change into the .qmd by hand, slide by slide (the sync-deck skill): the
cached export of a tab is the version last carried over, so the diff against a fresh export is
exactly what the author changed. Nothing here rewrites a .qmd.

    deck.py diff s1 NEW.md    what changed in tab s1 since the last sync, slide by slide
    deck.py record s1 REV NEW.md   after carrying it over: NEW.md becomes the tab's synced version
    deck.py draft s1 [NEW.md] the converter's draft .qmd of a tab (cache/<tab>.draft.qmd): a starting
                              point for new slides (pictures resolved, maths fixed), never copied whole
    deck.py sync           build changed figures, re-render the dev deck of every session whose .qmd
                           changed (seconds; the browser reloads itself); --full adds deck + handout
    deck.py dev [s2 ..]    re-render dev decks: the named sessions, else those that changed
    deck.py full [--force] full deck + handout into _site/, skipped when nothing it uses changed
    deck.py serve          serve the dev decks with live reload on http://localhost:8766/
    deck.py check          overflow check of the dev decks: every slide that runs past the bottom
    deck.py status         the doc revision each tab was last synced at

Every command covers all days; `--day N` before the command limits it to one (deck.py --day 2 sync).
The days, their doc tabs and the .qmd each tab is carried into are listed in DAYS below.

Dev decks (lectures/<day>/_dev-<tab>.html, git-ignored) are one session each, link their pictures
instead of embedding them and skip Jupyter (no slide executes code): a few seconds per session
against about 65 s for a full deck and handout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "tools" / "review" / ".doc-cache"
STATE = CACHE / "state.json"
PORT = 8766
PY = sys.executable
DAYS = {  # day: (lecture folder, {tab key: (qmd file, anchor, convert flags)})
    1: ("01_day-1-foundations", {
        "s0": ("00_intro-and-outline.qmd", "sec-00", ["--drop-title"]),
        "s1": ("01_what-is-deep-learning.qmd", "sec-01", []),
        "s2": ("02_engine-inference.qmd", "sec-02", []),
        "s3": ("03_engine-training.qmd", "sec-03", []),
        "s4": ("04_spatial-data-cnns.qmd", "sec-04", []),
        "s4b": ("04b_residual-connections.qmd", "sec-04b", []),
    }),
    2: ("02_day-2-sequences-to-practice", {  # the Day 2 doc's session tabs, in tab order; parked tabs (_parked/) are in no deck
        # s5 and s6 were one tab (S5) until the split of 2026-11-24; s6 has no tab of its own until the doc is split too
        "s5": ("06_sequence-data-language-modelling.qmd", "sec-06", []),
        "s6": ("07_recurrence-rnns.qmd", "sec-07", []),
        "s7": ("08_attention.qmd", "sec-08", []),
        "s8": ("09_transformers.qmd", "sec-09", []),
        "s9": ("10_llms-the-model.qmd", "sec-10", []),
        "s10": ("11_llms-in-use.qmd", "sec-11", []),
    }),
}


TABS = {key: day for day, (_, sessions) in DAYS.items() for key in sessions}


def use_day(day: int) -> None:
    global L, SESSIONS, STAMPS, RELOAD
    L, SESSIONS = ROOT / "lectures" / DAYS[day][0], DAYS[day][1]
    STAMPS, RELOAD = L / ".dev-stamps.json", L / "_dev-reload.json"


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
def convert() -> list[str]:
    """Cached exports -> .qmd; returns the sessions whose .qmd changed."""
    changed = []
    for key, (qmd, anchor, flags) in SESSIONS.items():
        src = CACHE / f"{key}.md"
        if not src.exists():
            print(f"[{key}] no cached export, skipped")
            continue
        out = sh([PY, "tools/review/doc_to_qmd.py", str(src), str(L / qmd), "--tab", key, "--anchor", anchor,
                  "--image-map", "tools/review/doc-image-map.tsv", *flags], capture_output=True, text=True)
        print(out.stdout.strip())
        if out.returncode:
            sys.exit(out.stderr)
        if f"[{key}] wrote" in out.stdout:
            changed.append(key)
    return changed


def figures(force: bool = False) -> None:
    r = sh([PY, "tools/figures/doc/build.py", *(["--force"] if force else [])], capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[0] if r.stdout.strip() else "", file=sys.stderr if r.returncode else sys.stdout)
    if r.returncode:
        print(r.stdout + r.stderr)


def dev_header() -> dict:
    """The full deck's YAML, cut down for speed: revealjs only, pictures linked, no Jupyter, live reload."""
    text = (L / "slides.qmd").read_text()
    meta = yaml.safe_load(text.split("---", 2)[1])
    for k in ("jupyter", "execute"):
        meta.pop(k, None)
    meta["engine"] = "markdown"
    rv = meta["format"]["revealjs"]
    rv["self-contained"] = False
    rv["include-after-body"] = "../../_theme/dev-reload.html"
    meta["format"] = {"revealjs": rv}
    return meta


def dev(keys: list[str] | None = None) -> list[str]:
    """Render one dev deck per session; without names, only the sessions whose inputs changed."""
    stamps, reload = load(STAMPS), load(RELOAD)
    header = dev_header()
    done = []
    for key, (qmd, _, _) in SESSIONS.items():
        meta = {**header, "title": f"DEV · {key.upper()} · {header['title']}"}
        doc = f"---\n{yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)}---\n\n{{{{< include {qmd} >}}}}\n"
        src = L / f"_dev-{key}.qmd"
        if not src.exists() or src.read_text() != doc:
            src.write_text(doc)
        fp = fingerprint([src, L / qmd])
        if (keys is not None and key not in keys) or (keys is None and stamps.get(key) == fp and (L / f"_dev-{key}.html").exists()):
            continue
        t0 = time.time()
        quarto(str(src.relative_to(ROOT)), "--to", "revealjs")
        stamps[key] = fp
        reload[key] = time.time()
        STAMPS.write_text(json.dumps(stamps, indent=1))
        RELOAD.write_text(json.dumps(reload))
        print(f"[{key}] dev deck rendered in {time.time() - t0:.0f} s: http://localhost:{PORT}/{(L / f'_dev-{key}.html').relative_to(ROOT)}")
        done.append(key)
    if not done:
        print("dev decks up to date")
    return done


def full(force: bool = False) -> None:
    out = ROOT / "_site" / L.relative_to(ROOT)
    stamp = out / ".render-stamp"
    fp = fingerprint([L / "slides.qmd", *(L / q for q, _, _ in SESSIONS.values())])
    if not force and stamp.exists() and stamp.read_text() == fp and (out / "slides.html").exists() and (out / "handout.html").exists():
        print("full render skipped: nothing the deck uses has changed (--force to render anyway)")
        return
    t0 = time.time()
    quarto(str((L / "slides.qmd").relative_to(ROOT)))
    stamp.write_text(fp)
    print(f"full deck + handout rendered in {time.time() - t0:.0f} s: {out.relative_to(ROOT)}/slides.html, handout.html")


def serving_dir() -> Path | None:
    """The folder the process listening on PORT runs from (None when nothing listens)."""
    pid = sh(["lsof", "-ti", f"tcp:{PORT}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
    if not pid:
        return None
    cwd = sh(["lsof", "-a", "-p", pid[0], "-d", "cwd", "-Fn"], capture_output=True, text=True).stdout.splitlines()
    return Path(cwd[-1][1:]) if cwd and cwd[-1].startswith("n") else Path("?")


def serve(days: list[int]) -> None:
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
    for day in days:
        use_day(day)
        for key in SESSIONS:
            print(f"  {key}: http://localhost:{PORT}/{(L / f'_dev-{key}.html').relative_to(ROOT)}")


def check(days: list[int]) -> None:
    """Slides that run past the bottom of the frame (tools/review/overflow.py; needs uv and Google Chrome)."""
    decks = []
    for day in days:
        use_day(day)
        dev(None)
        decks += [str(L / f"_dev-{key}.html") for key in SESSIONS if (L / f"_dev-{key}.html").exists()]
    sys.exit(sh(["uv", "run", "-q", "--with", "playwright", "python", "tools/review/overflow.py", *decks]).returncode)


def split_slides(text: str) -> list[tuple[str, list[str]]]:
    """A tab export cut into slides: (heading, lines), a new slide at every # or ## heading and ---."""
    out, base, title, cur, fence, k = [], "(top)", "(top)", [], False, 0
    for ln in text.splitlines():
        if re.match(r"^\s*(?:[-*]\s+)?```", ln):
            fence = not fence
        if not fence and (re.match(r"^#{1,2} ", ln) or ln.strip() == "---"):
            if cur and any(x.strip() for x in cur):
                out.append((title, cur))
            if ln.startswith("#"):
                base, title, cur, k = ln.strip(), ln.strip(), [ln], 0
            else:
                k += 1
                title, cur = f"{base} (part {k + 1})", []
            continue
        cur.append(ln)
    if cur and any(x.strip() for x in cur):
        out.append((title, cur))
    return out


def diff(key: str, new: Path) -> None:
    """Print, slide by slide, what changed between the synced export of `key` and `new`."""
    import difflib
    old = split_slides((CACHE / f"{key}.md").read_text()) if (CACHE / f"{key}.md").exists() else []
    cur = split_slides(new.read_text())
    sm = difflib.SequenceMatcher(a=[t for t, _ in old], b=[t for t, _ in cur], autojunk=False)
    n = 0
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for (t, a), (_, b) in zip(old[i1:i2], cur[j1:j2]):
                if a != b:
                    n += 1
                    print(f"\n=== changed: {t}")
                    print("\n".join(list(difflib.unified_diff(a, b, lineterm="", n=1))[2:]))
        else:
            for t, a in old[i1:i2]:
                n += 1
                print(f"\n=== removed: {t}\n" + "\n".join("- " + x for x in a if x.strip()))
            for t, b in cur[j1:j2]:
                n += 1
                print(f"\n=== added: {t}\n" + "\n".join("+ " + x for x in b if x.strip()))
    print(f"\n[{key}] {n} slide(s) changed since revision {load(STATE).get(key, '?')}")


def draft(key: str, src: Path | None) -> None:
    use_day(TABS[key])
    qmd, anchor, flags = SESSIONS[key]
    out = CACHE / f"{key}.draft.qmd"
    r = sh([PY, "tools/review/doc_to_qmd.py", str(src or CACHE / f"{key}.md"), str(out), "--tab", key,
            "--anchor", anchor, "--image-map", "tools/review/doc-image-map.tsv", *flags], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip(), sep="\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", type=int, choices=DAYS, help="one day only (default: every day)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sync")
    s.add_argument("--full", action="store_true")
    d = sub.add_parser("dev")
    d.add_argument("keys", nargs="*", choices=[*TABS, []])
    f = sub.add_parser("full")
    f.add_argument("--force", action="store_true")
    sub.add_parser("serve")
    sub.add_parser("status")
    sub.add_parser("check")
    df = sub.add_parser("diff")
    df.add_argument("key", choices=TABS)
    df.add_argument("file", type=Path)
    dr = sub.add_parser("draft")
    dr.add_argument("key", choices=TABS)
    dr.add_argument("file", type=Path, nargs="?")
    r = sub.add_parser("record")
    r.add_argument("key", choices=TABS)
    r.add_argument("rev", type=int)
    r.add_argument("file", type=Path)
    a = ap.parse_args()
    days = [a.day] if a.day else list(DAYS)

    if a.cmd == "status":
        print(json.dumps(load(STATE), indent=1))
    elif a.cmd == "record":
        CACHE.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.file, CACHE / f"{a.key}.md")
        state = load(STATE)
        state[a.key] = a.rev
        STATE.write_text(json.dumps(state, indent=1))
        print(f"[{a.key}] cached at doc revision {a.rev}")
    elif a.cmd == "diff":
        diff(a.key, a.file)
    elif a.cmd == "draft":
        draft(a.key, a.file)
    elif a.cmd == "check":
        check(days)
    elif a.cmd == "serve":
        serve(days)
    else:
        figures()
        if a.cmd == "dev" and a.keys:
            days = sorted({TABS[k] for k in a.keys})
        for day in days:
            use_day(day)
            if a.cmd == "sync":  # the .qmd are edited by hand: render what changed, convert nothing
                if not dev(None) and not a.full:
                    print(f"day {day}: no session changed")
                if a.full:
                    full()
            elif a.cmd == "dev":
                dev(a.keys or None)
            elif a.cmd == "full":
                full(a.force)


if __name__ == "__main__":
    main()
