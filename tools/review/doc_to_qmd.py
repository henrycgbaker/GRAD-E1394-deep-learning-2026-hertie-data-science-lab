"""Convert a markdown export of an SSOT doc tab into a Quarto slides/handout .qmd.

Usage: doc_to_qmd.py EXPORT.md OUT.qmd --tab s2 --image-map image-map.tsv [--anchor sec-s2] [--drop-title]

Doc conventions understood:
  #  heading            section divider slide
  ## heading            slide
  ---                   slide break (an untitled slide when no heading follows)
  <!-- click through --> everything after it, up to the next marker, appears on the next click
  ### Explanation       speaker notes in the deck, textbook prose in the handout (.explanation div)
  ### Go deeper: x      handout-only fold (.go-deeper callout)
  [NB box: ...], [TL;DR box: ...], [Vocab box: ...], [box: ...]   callouts (may span lines)
  [image: alt]          picture, resolved in document order through the image map
  [caption: x] / [Caption:] x    caption of the picture before it
  [embedded content: x] chart widget, resolved through WIDGETS below
Other <!-- comments --> pass through untouched (invisible). [here], [write this up] become comments.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

WIDGETS = {
    "Step 1: the log": "assets/figures/d1-s3-neglog-1-log.png",
    "Step 2: flip it": "assets/figures/d1-s3-neglog-2-flip.png",
    "Why the negative log": "assets/figures/d1-s3-neglog-3-zoom.png",
}

BOX_TITLES = {
    "nb": ("callout-note", "NB"),
    "vocab": ("callout-note", "Vocabulary"),
    "tl;dr": ("callout-important", "TL;DR"),
    "caveat": ("callout-warning", "Caveat"),
    "go-deeper": ("callout-note", "Go deeper"),
    "": ("callout-note", None),
}

CLICK_RE = re.compile(r"^<-*!?-*\s*cli+ck[^>]*-->\s*$", re.I)
INLINE_CLICK_RE = re.compile(r"(\\?<-*!?-*\s*cli+ck[^>]*-->)", re.I)
SKIP_CLICK_RE = re.compile(r"will likely skip", re.I)
BOX_OPEN_RE = re.compile(
    r"^\*?\[\s*(?:\*\*)?(?P<kind>NB|Vocab|TL;DR|caveat|Go-deeper)?\s*(?:box|Box)?(?:\*\*)?\s*:(?:\*\*)?\s*(?P<empty>\])?\*?\s*(?P<rest>.*)$",
    re.I,
)
IMAGE_RE = re.compile(r"\[image: (.*?)\]")
CAPTION_RE = re.compile(r"^\*?\[[Cc]aption:\s*(.*?)[\]}]\*?\s*(.*)$")


def unescape(line: str) -> str:
    line = line.replace("&#32;", " ").replace("&#91;", "[")
    line = line.replace("\\<!--", "<!--").replace("\\[", "[").replace("\\]", "]")
    line = line.replace("\\~", "~")
    return line


def fix_bold(line: str) -> str:
    line = re.sub(r"~~.*?~~", "", line)  # struck through in the doc = not wanted
    line = line.replace("****", "")
    parts = line.split("**")
    if len(parts) % 2 == 0:  # unbalanced: leave alone
        return line
    out = [parts[0]]
    for i in range(1, len(parts), 2):
        inner, after = parts[i], parts[i + 1]
        lead = inner[: len(inner) - len(inner.lstrip())]
        trail = inner[len(inner.rstrip()) :]
        core = inner.strip()
        if not core:
            out.append(lead + trail + after)
            continue
        out[-1] += lead
        out.append(f"**{core}**{trail}{after}")
    return "".join(out)


def fix_math(line: str) -> str:
    line = re.sub(r"`([^`\n]*)``", lambda m: "`" + m.group(1), line) if "``" in line else line
    while "``" in line:
        line = line.replace("``", "")
    line = re.sub(r"`\*?(\$[^`$]+\$)\*?`", r"\1", line)
    # math typed straight into the doc keeps markdown escapes: $w\_j$, $f(x;\\theta)$
    line = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", lambda m: "$" + m.group(1).replace("\\\\", "\\").replace("\\_", "_").replace("\\*", "*") + "$", line)
    line = re.sub(r"\\\\\((.*?)\\\\\)", lambda m: "$" + m.group(1).replace("\\_", "_").replace("\\\\", "\\") + "$", line)
    return line


def strip_italic_wrap(line: str) -> str:
    m = re.match(r"^(\s*(?:[-*+]|\d+\.)\s+)?\*(?![*\s])(.*?)(?<![*\s])\*\s*$", line)
    if m:
        return (m.group(1) or "") + m.group(2)
    return line


def load_images(path: Path, tab: str) -> list[tuple[str, str]]:
    rows = [r for r in csv.DictReader(path.open(), delimiter="\t") if r["tab"] == tab]
    rows.sort(key=lambda r: int(r["index"]))
    return [(r["file"], r["alt"]) for r in rows]


# ---- slide build rules -------------------------------------------------------------------------
# Build instructions in the doc that need pictures the doc does not hold (frames, a version without
# the equations). Each rule rewrites one slide's body (doc markdown, before conversion): the deck
# gets the click sequence, the handout keeps the doc's own layout. A rule that cannot find its
# pieces leaves the slide alone and warns.

FIGS = Path("assets/figures/doc")
DECK = '::: {.content-visible when-format="revealjs"}'
HANDOUT = '::: {.content-hidden when-format="revealjs"}'


def _find(body: list[str], needle: str) -> int:
    return next((k for k, ln in enumerate(body) if needle in ln), -1)


def _img(path: Path) -> str:
    return f"&#91;image: @{path.as_posix()}\\]"


def rule_mlp_build(body: list[str]) -> list[str] | None:
    """MLP slide: "start with the full version -> click through each and every of the animated
    steps -> also ends with the full version"."""
    full = _find(body, "image: A network with d inputs, H hidden units and one output, coloured by layer (simple)")
    gif = _find(body, "image: Building the network step by step")
    frames = sorted((FIGS / "s1-net-build-simple-frames").glob("step-*.png"))
    if min(full, gif) < 0 or not frames:
        return None
    full_alt = re.search(r"&#91;image: .*?\\\]", body[full]).group(0)
    deck = [DECK, body[full]]
    for f in frames:
        deck += ["<!-- click: replace -->", _img(f)]
    deck += ["<!-- click: replace -->", full_alt, ":::", HANDOUT, body[full], body[gif], ":::"]
    keep = [ln for k, ln in enumerate(body) if k not in (full, gif) and "in our slides" not in ln]
    return keep[:full] + deck + keep[full:]


def _rule_without_equations(eq_alt: str, static_alt: str, gif_alt: str, noeq: str):
    def rule(body: list[str]) -> list[str] | None:
        """ "First slide: the diagram without any equations -> click through: add equations to the
        bottom -> click through: the animation gets added below (clicking it stops it)"."""
        eq, static, gif = _find(body, eq_alt), _find(body, static_alt), _find(body, gif_alt)
        if min(eq, static, gif) < 0 or not (FIGS / noeq).exists():
            return None
        deck = [DECK, _img(FIGS / noeq), "<!-- click: replace -->", body[eq], "<!-- click -->", body[gif], ":::",
                HANDOUT, body[eq], body[static], body[gif], ":::"]
        keep = [ln for k, ln in enumerate(body) if k not in (eq, static, gif) and "First slide:" not in ln]
        at = min(eq, static, gif) - sum(1 for k in range(min(eq, static, gif)) if "First slide:" in body[k])
        return keep[:at] + deck + keep[at:]

    return rule


RULES = [
    (r"^## DL.s humble workhorse", rule_mlp_build),
    (r"^## One observation, one unit\s*$", _rule_without_equations(
        "image: One artificial neuron; formula", "image: One observation, one unit (v4)",
        "image: One observation, one unit: the dot product", "s1-neuron-v5-noeq.png")),
    (r"^## One observation, all units in the layer", _rule_without_equations(
        "image: One layer, H\\_1 neurons, with its equation", "image: One observation, all units (v4)",
        "image: One observation, all units: the columns of W", "s1-net-one-layer-noeq.png")),
]


def apply_rules(lines: list[str], warnings: list[str]) -> list[str]:
    for pattern, rule in RULES:
        start = next((k for k, ln in enumerate(lines) if re.match(pattern, ln)), -1)
        if start < 0:
            continue
        end = start + 1
        while end < len(lines) and not re.match(r"^(#{1,2} |### Explanation|---\s*$)", lines[end]):
            end += 1
        new = rule(lines[start + 1 : end])
        if new is None:
            warnings.append(f"build rule for {lines[start]!r} found nothing to build")
            continue
        lines = lines[: start + 1] + new + lines[end:]
    return lines


class Converter:
    def __init__(self, images: list[tuple[str, str]], rel: str, anchor: str | None):
        self.images = images
        self.used: set[int] = set()
        self.rel = rel
        self.anchor = anchor
        self.out: list[str] = []
        self.region = "body"  # body | explanation | deeper
        self.frag_depth: list[int] = []  # box depth at which each open fragment lives
        self.box_depth = 0
        self.pending_fig: list[str] | None = None
        self.last_click_heading = False
        self.warnings: list[str] = []
        self.frag_n = 0  # fragments so far on this slide (explicit indices keep replace steps in order)
        self.last_block: tuple[int, int] | None = None  # out[] span of the last picture or code block
        self.each_mode = False  # reveal the next list one item per click

    # ---- output helpers
    def emit(self, *lines: str) -> None:
        self.out.extend(lines)

    def close_frags(self, to_depth: int = 0) -> None:
        while self.frag_depth and self.frag_depth[-1] >= to_depth and self.frag_depth[-1] >= 0:
            if self.frag_depth[-1] < to_depth:
                break
            self.frag_depth.pop()
            self.emit("", ":::", "")

    def close_boxes(self) -> None:
        while self.box_depth:
            self.close_box()

    def close_box(self) -> None:
        self.close_frags(self.box_depth)
        self.box_depth -= 1
        self.emit("", "::::", "")

    def close_region(self) -> None:
        self.flush_fig()
        self.close_boxes()
        self.close_frags(0)
        if self.region in ("explanation", "deeper"):
            self.emit("", ":::::", "")
        self.region = "body"

    def end_slide(self) -> None:
        self.close_region()
        self.frag_n = 0
        self.last_block = None
        self.each_mode = False

    def open_frag(self, extra: str = "") -> None:
        self.close_frags(self.box_depth)
        self.frag_n += 1
        self.emit("", f"::: {{.fragment{extra} fragment-index={self.frag_n}}}", "")
        self.frag_depth.append(self.box_depth)

    def replace_last_block(self) -> bool:
        """Wrap the last picture/code block so it disappears at the next click (its replacement appears)."""
        if self.last_block is None:
            return False
        a, b = self.last_block
        self.out[b + 1 : b + 1] = ["", ":::", ""]
        self.out[a:a] = ["", f"::: {{.fragment .fade-out .replaced fragment-index={self.frag_n + 1}}}", ""]
        self.last_block = None
        return True

    # ---- figures
    def next_image(self, alt: str) -> tuple[str, str]:
        """Resolve a placeholder by its alt text (first unused match), falling back to position."""

        def norm(s: str) -> str:
            return re.sub(r"\s+", " ", s.replace("\\", "")).strip()[:80]

        if alt.startswith("@"):  # a direct file reference written by a slide build rule
            return alt[1:], alt[1:]
        want = norm(alt)
        for k, (f, a) in enumerate(self.images):
            if k not in self.used and norm(a) == want:
                self.used.add(k)
                return f, alt
        for k, (f, a) in enumerate(self.images):
            if k not in self.used and norm(a)[:30] == want[:30]:
                self.used.add(k)
                return f, alt
        for f, a in self.images:  # the same picture placed twice (e.g. deck and handout versions)
            if norm(a) == want:
                return f, alt
        self.warnings.append(f"no file for image {alt[:60]!r}")
        return "MISSING.png", alt

    def fig_md(self, file: str, alt: str, caption: str = "") -> str:
        alt = alt.replace('"', "'")
        return f'![{caption}]({self.rel}{file}){{fig-alt="{alt}"}}'

    def flush_fig(self, caption: str = "") -> None:
        if self.pending_fig is None:
            return
        files = self.pending_fig
        self.pending_fig = None
        start = len(self.out)
        self._emit_fig(files, caption)
        self.last_block = (start, len(self.out) - 1)

    def _emit_fig(self, files: list[str], caption: str) -> None:
        if len(files) == 1:
            f, a = files[0].split("\x00")
            self.emit("", self.fig_md(f, a, caption), "")
        else:
            self.emit("", f'::: {{layout-ncol={len(files)}}}')
            for x in files:
                f, a = x.split("\x00")
                self.emit(self.fig_md(f, a), "")
            self.emit(":::", "")
            if caption:
                self.emit(f"[{caption}]{{.caption}}", "")

    # ---- main
    def convert(self, lines: list[str], drop_title: bool) -> str:
        lines = apply_rules(lines, self.warnings)
        # a click marker sharing a line with other content gets a line of its own
        split: list[str] = []
        for ln in lines:
            if ln.lstrip().startswith("```"):
                split.append(ln)
                continue
            ln = re.sub(r"~~.*?~~", "", ln)  # struck through in the doc = not wanted
            parts = [x for x in INLINE_CLICK_RE.split(ln) if x.strip()] or [ln]
            for part in parts:
                # a picture after other text on the line gets a line of its own
                k = part.find("&#91;image:")
                if k > 0 and part[:k].strip(" *"):
                    split.extend([part[:k].rstrip(), part[k:]])
                else:
                    split.append(part)
        lines = split
        i = 0
        in_code = False
        code_lang = ""
        first_h1 = True
        while i < len(lines):
            raw = lines[i]
            i += 1
            if in_code:
                if raw.strip().startswith("```"):
                    in_code = False
                    self.emit("$$" if code_lang == "latex" else "```")
                    if code_lang != "latex":
                        self.last_block = (code_start, len(self.out) - 1)
                else:
                    self.emit(raw)
                continue
            if raw.strip().startswith("```"):
                self.flush_fig()
                code_lang = raw.strip()[3:].strip()
                in_code = True
                self.emit("")
                code_start = len(self.out)
                self.emit("$$" if code_lang == "latex" else raw.rstrip())
                continue

            line = fix_math(fix_bold(unescape(raw))).rstrip()
            s = line.strip()

            # headings
            m = re.match(r"^(#{1,4}) (.*)$", s)
            if m:
                level, text = len(m.group(1)), m.group(2).strip()
                if level == 1:
                    if drop_title and first_h1:
                        drop_title = False
                        # skip the doc title and its byline
                        while i < len(lines) and not lines[i].startswith("# "):
                            i += 1
                        continue
                    self.end_slide()
                    anchor = f" {{#{self.anchor}}}" if first_h1 and self.anchor else ""
                    first_h1 = False
                    self.emit("", f"# {text}{anchor}", "")
                    continue
                if level == 2:
                    if self.last_click_heading and self.region == "body":
                        # a heading straight after a click marker: same slide, revealed on click
                        self.flush_fig()
                        self.emit("", f"### {text}", "")
                        self.last_click_heading = False
                        continue
                    self.end_slide()
                    self.emit("", f"## {text}", "")
                    continue
                if level == 3 and re.match(r"^explanation\s*$", text, re.I):
                    self.close_region()
                    self.emit("", "::::: {.explanation}", "")
                    self.region = "explanation"
                    continue
                if level == 3 and re.match(r"^go deeper", text, re.I):
                    self.close_region()
                    title = re.sub(r"^go deeper:?\s*", "", text, flags=re.I).strip()
                    title = f"Go deeper: {title}" if title else "Go deeper"
                    title = title.replace('"', "'")
                    self.emit("", f'::::: {{.callout-note .go-deeper collapse="true" title="{title}"}}', "")
                    self.region = "deeper"
                    continue
                if level == 3 and self.out and self.prev_nonblank() == "---":
                    self.out.pop() if self.out[-1] == "" else None
                    self.drop_last_rule()
                    self.end_slide()
                    self.emit("", f"## {text}", "")
                    continue
                self.flush_fig()
                self.emit("", "#" * level + " " + text, "")
                self.last_click_heading = False
                continue

            if s == "---":
                self.end_slide()
                self.emit("", "---", "")
                continue

            # click-through marker
            if s.startswith("<") and CLICK_RE.match(s):
                if self.region != "body":
                    continue
                self.flush_fig()
                if re.search(r"\beach\b", s, re.I):
                    # "one for each of these points": the next list, one item per click
                    self.each_mode = True
                    continue
                if re.search(r"replace", s, re.I) and self.replace_last_block():
                    self.open_frag(" .replace-in")
                else:
                    self.open_frag()
                self.last_click_heading = True
                continue

            # deck-only / handout-only wrappers written by slide build rules
            if s.startswith("::: {.content-"):
                self.flush_fig()
                self.emit("", s, "")
                self.box_depth += 1
                continue
            if s == ":::" and self.box_depth:
                self.flush_fig()
                self.close_box()
                continue

            # "each" mode: every top-level list item is its own click
            if self.each_mode and s:
                if re.match(r"^([-*+]|\d+\.)\s", line):
                    self.flush_fig()
                    self.open_frag()
                elif not line.startswith((" ", "\t")):
                    self.each_mode = False
            if s.startswith("<!--") and SKIP_CLICK_RE.search(s):
                self.emit(s)
                continue

            if s:
                self.last_click_heading = False

            # author placeholders
            if re.fullmatch(r"\*?\[(here|write this up)\]\*?", s, re.I):
                self.emit(f"<!-- TODO (doc): {s.strip('*[]')} -->")
                continue

            # captions
            cm = CAPTION_RE.match(s)
            if cm and not s.lower().startswith("[image"):
                cap = (cm.group(1) + " " + cm.group(2)).strip().strip("*").strip()
                if self.pending_fig is not None:
                    self.flush_fig(cap)
                else:
                    self.emit("", f"[{cap}]{{.caption}}", "")
                continue

            # images (one or several on a line, maybe with an inline caption)
            if s.lstrip("*").startswith("[image:"):
                s = s.strip("*")
                imgs = IMAGE_RE.findall(s)
                self.flush_fig()
                self.pending_fig = []
                for alt in imgs:
                    f, a = self.next_image(alt)
                    self.pending_fig.append(f + "\x00" + a)
                rest = IMAGE_RE.sub("", s).strip()
                cm2 = CAPTION_RE.match(rest) if rest else None
                if cm2:
                    self.flush_fig((cm2.group(1) + " " + cm2.group(2)).strip())
                elif rest:
                    self.flush_fig()
                    self.emit(rest)
                continue
            if self.pending_fig is not None and s:
                self.flush_fig()

            # widgets
            if "[embedded content:" in s:
                text = re.search(r"\[embedded content: (.*?)\]?$", s).group(1)
                file = next((f for k, f in WIDGETS.items() if text.startswith(k)), None)
                if file is None:
                    self.warnings.append(f"unknown widget {text[:40]!r}")
                    continue
                indent = line[: len(line) - len(line.lstrip())]
                self.emit(indent + self.fig_md(file, text))
                continue

            # boxes
            bm = BOX_OPEN_RE.match(s) if s.startswith(("[", "*[")) else None
            if bm and (bm.group("kind") or re.match(r"^\*?\[\s*(?:\*\*)?(box|Box)", s)):
                kind = (bm.group("kind") or "").lower()
                cls, title = BOX_TITLES.get(kind, BOX_TITLES[""])
                rest = (bm.group("rest") or "").strip()
                rest = re.sub(r"^\*+\s*", "", rest) if rest.startswith("* ") or rest == "*" else rest
                attr = f'.{cls}' + (f' title="{title}"' if title else ' appearance="simple"')
                self.flush_fig()
                self.emit("", f"::::{{{attr}}}", "")
                self.box_depth += 1
                if bm.group("empty"):
                    # "[Box:] text" + following list: the box holds the text and the list
                    self.emit(strip_italic_wrap(rest))
                    while i < len(lines) and (not lines[i].strip() or re.match(r"^\s*([-*]|\d+\.)\s", lines[i])):
                        if not lines[i].strip() and (i + 1 >= len(lines) or not re.match(r"^\s*([-*]|\d+\.)\s", lines[i + 1])):
                            break
                        self.emit(fix_math(fix_bold(unescape(lines[i]))).rstrip())
                        i += 1
                    self.close_box()
                    continue
                if self.box_closes(rest):
                    self.emit(strip_italic_wrap(self.strip_close(rest)))
                    self.close_box()
                elif rest:
                    self.emit(strip_italic_wrap(rest))
                continue
            if self.box_depth and self.box_closes(s):
                body = self.strip_close(line)
                if body.strip():
                    self.emit(strip_italic_wrap(body))
                self.close_box()
                continue
            if self.box_depth:
                line = strip_italic_wrap(line)
                if line.strip().startswith("### "):
                    line = "**" + line.strip()[4:].strip("* ") + "**"
            if s.startswith("<!--") and "MDS-thesis box" in s:
                self.emit(s)
                continue

            self.emit(line)

        self.end_slide()
        text = "\n".join(self.out)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(\n---\n)(\s*\n---\n)+", r"\1", text)
        # a rule straight before a heading is redundant
        text = re.sub(r"\n---\n\n(#{1,2} )", r"\n\1", text)
        return text.strip() + "\n"

    def prev_nonblank(self) -> str:
        for x in reversed(self.out):
            if x.strip():
                return x.strip()
        return ""

    def drop_last_rule(self) -> None:
        for k in range(len(self.out) - 1, -1, -1):
            if self.out[k].strip():
                if self.out[k].strip() == "---":
                    del self.out[k]
                return

    @staticmethod
    def box_closes(s: str) -> bool:
        t = s.strip().rstrip("*").rstrip()
        return t.endswith("]") and not re.search(r"\]\([^)]*$", t) and not t.endswith("[]")

    @staticmethod
    def strip_close(s: str) -> str:
        t = s.rstrip().rstrip("*").rstrip()
        t = t[:-1] if t.endswith("]") else t
        return t.rstrip("*").rstrip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tab", required=True)
    ap.add_argument("--image-map", type=Path, required=True)
    ap.add_argument("--anchor")
    ap.add_argument("--drop-title", action="store_true")
    ap.add_argument("--rel", default="../../")
    a = ap.parse_args()
    conv = Converter(load_images(a.image_map, a.tab), a.rel, a.anchor)
    text = conv.convert(a.export.read_text().splitlines(), a.drop_title)
    changed = not a.out.exists() or a.out.read_text() != text
    if changed:  # leave an unchanged file alone, so its timestamp and the render caches stay valid
        a.out.write_text(text)
    for w in conv.warnings:
        print(f"[{a.tab}] {w}")
    state = "wrote" if changed else "unchanged"
    print(f"[{a.tab}] {state} {a.out} ({len(conv.used)}/{len(conv.images)} images used)")


if __name__ == "__main__":
    main()
