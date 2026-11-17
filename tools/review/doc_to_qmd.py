"""Convert a markdown export of an SSOT doc tab into a Quarto slides/handout .qmd.

Usage: doc_to_qmd.py EXPORT.md OUT.qmd --tab s2 --image-map image-map.tsv [--anchor sec-s2] [--drop-title]

Doc conventions understood:
  #  heading            section divider slide
  ## heading            a sequence of slides: its title stays at the top of every slide in it
  ### heading           (part-way down) the next slide of the sequence, with this as its sub-title
  ---                   slide break; inside a ## sequence the next slide repeats the sequence title
  <!-- click through --> everything after it, up to the next marker, appears on the next click;
                        between two pictures (or when it says "replace") the new picture replaces
                        the old one; "below" keeps both
  ### / #### Explanation   speaker notes in the deck, textbook prose in the handout (.explanation div)
  ### / #### Go deeper: x  handout-only fold (.go-deeper callout)
  [NB box: ...], [TL;DR box: ...], [Vocab box: ...], [box: ...]   callouts (may span lines)
  [image: alt]          picture, resolved in document order through the image map
  [caption: x] / [Caption:] x    caption of the picture before it
  [embedded content: x] chart widget, resolved through WIDGETS below
  ~~struck through~~    dropped
Layout rules, for the deck only (the handout keeps the doc's stacked layout; thresholds under
"layout rules" below):
  pictures straight after one another, too tall to stack   the next replaces the last on a click
  an h3 part-way down a slide                               starts a continuation slide (same title, h3 beneath)
  one picture that is not wide, plus some text              text beside the picture, in two columns
  a numbered "Contents" list on a section opener (#)        handout only
An interactive "Explore" slide follows the slides named in WIDGET_SLIDES. A slide break that would
leave a slide with nothing to show is dropped, and what is left of the doc's markup on a slide
(stray *, picture syntax, click markers) is reported as a "lint" warning.
Any other <!-- note --> (or a misspelt <-- note -->, <!- note ->) is a build instruction for the
slides, never passed through: those in NOTES below are carried out, the rest are dropped with a
"build note not implemented" warning so they can be added to NOTES. [here], [write this up] become comments.
"""

from __future__ import annotations

import argparse
import csv
import functools
import re
from pathlib import Path

from PIL import Image

WIDGETS = {
    "Step 1: the log": "assets/figures/d1-s3-neglog-1-log.png",
    "Step 2: flip it": "assets/figures/d1-s3-neglog-2-flip.png",
    "Why the negative log": "assets/figures/d1-s3-neglog-3-zoom.png",
}

# slide title (pattern) -> interactive fragment in assets/widgets/, title of the "Explore" slide after it
WIDGET_SLIDES = [
    (r"Which squish\? 2 activations", "neuron.html", "one neuron"),
    (r"Cross entropy: plotting model surprise", "cross-entropy.html", "the surprise meter"),
    (r"A small step downhill", "gradient-descent.html", "the learning rate"),
    (r"The output is a map of where the pattern is", "convolution.html", "a convolution"),
]
ROOT = Path(__file__).resolve().parents[2]

BOX_TITLES = {
    "nb": ("callout-note", "NB"),
    "vocab": ("callout-note", "Vocabulary"),
    "tl;dr": ("callout-important", "TL;DR"),
    "caveat": ("callout-warning", "Caveat"),
    "go-deeper": ("callout-note", "Go deeper"),
    "": ("callout-note", None),
}

# "<!-- click ... -->"; the doc's autocorrect sometimes turns the opening "<--" into an arrow
CLICK_RE = re.compile(r"^(?:<-*!?-*|←)\s*cli+ck[^>]*-->\s*$", re.I)
INLINE_CLICK_RE = re.compile(r"(\\?(?:<-*!?-*|←)\s*cli+ck[^>]*-->)", re.I)
SKIP_CLICK_RE = re.compile(r"will likely skip", re.I)
BOX_OPEN_RE = re.compile(
    r"^\*{0,2}\[\s*(?:\*\*)?(?P<kind>NB|Vocab|TL;DR|caveat|Go-deeper)?\s*(?:box|Box)?(?:\*\*)?\s*:(?:\*\*)?\s*(?:(?P<empty>\])\*?)?\s*(?P<rest>.*)$",
    re.I,
)
# a build note: any HTML-ish comment except a click marker (those are handled before this)
NOTE_RE = re.compile(r"\\?(?:<!?-+!?|<!|←)\s*(?P<note>.*?)\s*(?:-+|—)>", re.S)
# "make this ^^ bold & black": style the block just above; each word -> a class in the theme
STYLE_WORDS = {"bold": "hb-bold", "black": "hb-black"}
SPLIT_MARK = "<!-- hb:split -->"        # "above goes LHS, below goes RHS": the slide in two columns
CONTENTS_MARK = "<!-- hb:contents -->"  # "update this based on the doc": the list built from the tab's headings
GAP = '<div class="hb-gap"></div>'      # "line break - evenly space": a stretchable gap (theme spreads the slide)
IMAGE_RE = re.compile(r"\[image: ((?:[^\[\]]|\[[^\[\]]*\])*)\]")  # the alt text may hold [bracketed] words
CAPTION_RE = re.compile(r"^(\*?)\[caption:\s*(.*)$", re.I)
CODE_OR_MATH = r"`[^`]*`|\$[^$]+\$"
OWN_TITLE = "\x01"  # marks an h3 that stands for a doc slide title (split_at_subheadings makes it the title)


def caption_text(m: re.Match) -> str:
    """The caption in "[caption: x]", "[caption:] x", "[caption:} x" or one never closed: the bracket
    that closes the marker is the one that pairs with its opening (captions hold links and maths)."""
    rest, depth = m.group(2).strip(), 1
    for k, c in enumerate(rest):
        depth += (c == "[") - (c == "]")
        if depth == 0:
            rest = rest[:k] + " " + rest[k + 1 :]
            break
    else:
        rest = rest.removeprefix("}")
    rest = rest.strip()
    if m.group(1) and rest.endswith("*") and not rest.endswith("**"):
        rest = rest[:-1]
    return merge_runs(fix_emphasis(re.sub(r"\s{2,}", " ", rest.strip())))


def balance(text: str) -> str:
    """Escape square brackets that do not pair up, so pandoc still reads the picture or span around them."""
    out, opens = list(text), []
    for k, c in enumerate(text):
        if c == "[":
            opens.append(k)
        elif c == "]" and (k == 0 or text[k - 1] != "\\"):
            if opens:
                opens.pop()
            else:
                out[k] = "\\]"
    for k in opens:
        out[k] = "\\["
    return "".join(out)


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


EMPH_TOKEN_RE = re.compile(r"`[^`]*`|\$[^$]+\$|\\\*|\*+|[^*`$\\]+|.")


def fix_emphasis(line: str) -> str:
    """Repair bold/italic that markdown cannot read: markers opening or closing in the middle of a
    word, with a space on the wrong side, or left unpaired (all common after edits in the doc).
    A word takes the emphasis of any of its letters; an unpaired marker is dropped. Lines whose
    markers are already clean are returned untouched; repaired ones use <strong>/<em> tags."""
    m = re.match(r"^(\s*(?:[-*+]|\d+\.)\s+)?(.*)$", line)
    prefix, body = m.group(1) or "", m.group(2)
    if "*" not in body or body.startswith(("```", "$$")) or body.lstrip("*").startswith("["):
        return line  # (a box or picture marker keeps its own wrapping: the box code strips it)
    tokens = EMPH_TOKEN_RE.findall(body)
    runs = [k for k, tok in enumerate(tokens) if tok.startswith("*")]

    def side(k: int, step: int) -> str:
        """The character next to token k on one side ('' at the line's edge)."""
        j = k + step
        return "" if not 0 <= j < len(tokens) else (tokens[j][-1] if step < 0 else tokens[j][0])

    bold_toggles = [k for k in runs if (len(tokens[k]) // 2) % 2]
    ital_toggles = [k for k in runs if len(tokens[k]) % 2]
    messy = len(bold_toggles) % 2 or len(ital_toggles) % 2
    bold = ital = False
    for k in runs:
        before, after = side(k, -1), side(k, 1)
        was = bold or ital
        bold ^= k in bold_toggles
        ital ^= k in ital_toggles
        now = bold or ital
        if (before.isalnum() and after.isalnum()) or (now and not was and after.isspace()) or (was and not now and before.isspace()):
            messy = True
    if not messy:
        return line

    def drop_stray(toggles: list[int]) -> set[int]:
        if len(toggles) % 2 == 0:
            return set(toggles)
        mid = [k for k in toggles if side(k, -1).isalnum() and side(k, 1).isalnum()]
        stray = mid[0] if mid else toggles[-1]
        return {k for k in toggles if k != stray}

    bold_on, ital_on = drop_stray(bold_toggles), drop_stray(ital_toggles)
    chars: list[tuple[str, bool, bool, bool]] = []  # text, bold, italic, atomic (code or math: never split)
    bold = ital = False
    for k, tok in enumerate(tokens):
        if tok.startswith("*"):
            bold ^= k in bold_on
            ital ^= k in ital_on
        elif tok[0] in "`$" and len(tok) > 1:
            chars.append((tok, bold, ital, True))
        else:
            chars.extend((c, bold, ital, False) for c in tok)
    # a word takes the emphasis of any of its letters
    k = 0
    while k < len(chars):
        j = k
        while j < len(chars) and not chars[j][3] and chars[j][0].isalnum():
            j += 1
        if j > k:
            b, i = any(c[1] for c in chars[k:j]), any(c[2] for c in chars[k:j])
            chars[k:j] = [(c[0], b, i, False) for c in chars[k:j]]
            k = j
        else:
            k += 1
    out, k = [], 0
    while k < len(chars):
        j = k
        while j < len(chars) and chars[j][1:3] == chars[k][1:3]:
            j += 1
        text = "".join(c[0] for c in chars[k:j])
        b, i = chars[k][1], chars[k][2]
        core = text.strip()
        if core and (b or i):
            lead, trail = text[: len(text) - len(text.lstrip())], text[len(text.rstrip()):]
            core = f"<em>{core}</em>" if i else core
            core = f"<strong>{core}</strong>" if b else core
            text = lead + core + trail
        out.append(text)
        k = j
    return prefix + "".join(out)


def fix_math(line: str) -> str:
    line = re.sub(r"`([^`\n]*)``", lambda m: "`" + m.group(1), line) if "``" in line else line
    while "``" in line:
        line = line.replace("``", "")
    # one formula the doc split over several code spans (a bold symbol or a space inside it) is one formula
    line = re.sub(r"`(\$[^`$]*)`((?:[^`$]|`[^`$]*`)*?)`([^`$]*\$)`", lambda m: "`" + m.group(1) + re.sub(r"`|\*\*", "", m.group(2)) + m.group(3) + "`", line)
    # `$x$` is the doc's inline maths; bold markers caught inside the backticks move back outside
    # (so is punctuation or a space: a code span that starts with maths is maths, never code)
    line = re.sub(r"`(\**)\s*(\$[^`$]+\$)(\**)([^`$]*)`", lambda m: (m.group(1) if len(m.group(1)) > 1 else "") + m.group(2) + (m.group(3) if len(m.group(3)) > 1 else "") + m.group(4), line)
    # math typed straight into the doc keeps markdown escapes: $w\_j$, $f(x;\\theta)$
    line = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", lambda m: "$" + m.group(1).replace("\\\\", "\\").replace("\\_", "_").replace("\\*", "*") + "$", line)
    line = re.sub(r"\\\\\((.*?)\\\\\)", lambda m: "$" + m.group(1).replace("\\_", "_").replace("\\\\", "\\") + "$", line)
    return line


def merge_runs(line: str) -> str:
    """Bold (or italic) runs with only a space between them are one run."""
    line = re.sub(r"(?<![*\s\\])\*\*(\s+)\*\*(?![*\s])", r"\1", line)
    line = re.sub(r"(?<![*\s\\])\*(\s+)\*(?![*\s])", r"\1", line)
    # an italic run the export closed and reopened before a space ("*a** b*"): that "**" is not bold
    bold = italic = False
    out, k = [], len(line) - len(line.lstrip())
    out.append(line[:k])
    if line[k : k + 2] == "* ":  # a list bullet
        out.append("* ")
        k += 2
    pos = k
    for m in re.finditer(r"(?<!\\)\*+", line):
        if m.start() < k:
            continue
        out.append(line[pos : m.start()])
        pos, run = m.end(), m.group()
        rejoin = (run == "**" and italic and not bold and m.start() > 0 and not line[m.start() - 1].isspace()
                  and line[m.end() : m.end() + 1].isspace() and line[m.end() :].strip()[:1] not in ("", "*"))
        if rejoin:
            continue
        if len(run) in (1, 3):
            italic = not italic
        if len(run) in (2, 3):
            bold = not bold
        out.append(run)
    line = "".join(out) + line[pos:]
    return re.sub(r"</em>(\s*)<em>", r"\1", re.sub(r"</strong>(\s*)<strong>", r"\1", line))


def join_italic_runs(line: str) -> str:
    """The export writes neighbouring italic runs as "*N**eural nets, plus **our*" (closed and at once
    reopened). Inside one italic run, a "**" in the middle of a word is such a seam, and so is any "**"
    left without a partner once the seams are gone; a "**" pair around words ("*because **it** was*") stays bold."""
    if "**" not in line or line.lstrip().startswith(("```", "$$")) or re.search(r"\*{3}|\[\s*\**\s*\w*\s*box", line, re.I):
        return line  # tangled markers ("***", "******") and box markers are left to fix_emphasis
    k = len(line) - len(line.lstrip())
    k += 2 if line[k : k + 2] == "* " else 0  # a list bullet
    runs = [m for m in re.finditer(r"(?<!\\)\*+", line) if m.start() >= k]
    drop: set[int] = set()
    italic = bold = False
    span: list[int] = []  # the "**" runs met inside the open italic run

    def settle() -> None:
        seams = {j for j in span if line[runs[j].start() - 1 : runs[j].start()].isalnum()
                 and line[runs[j].end() : runs[j].end() + 1].isalnum()}
        rest = [j for j in span if j not in seams]
        drop.update(seams | (set(rest) if len(rest) % 2 else set()))

    for j, m in enumerate(runs):
        n = len(m.group())
        if n == 2 and italic and not bold:
            span.append(j)
            continue
        if n in (1, 3) and italic and not bold:
            settle()
            span = []
        italic ^= n in (1, 3)
        bold ^= n in (2, 3)
    out, pos = [], 0
    for j, m in enumerate(runs):
        if j in drop:
            out.append(line[pos : m.start()])
            pos = m.end()
    return "".join(out) + line[pos:]


def clean(raw: str) -> str:
    line = fix_math(fix_bold(join_italic_runs(unescape(raw))))
    line = re.sub(r"\[([^\]\w]{1,12})\]\(https?://emojipedia\.org[^)]*\)", r"\1", line)  # emoji exported as links
    line = re.sub(rf"({CODE_OR_MATH})|(?<![-<])->", lambda m: m.group(1) or "→", line)
    line = re.sub(r"^(\s*[-*+]\s+)(\([ivx]+\))", r"\1\\\2", line)  # "- (i) x" is not a nested numbered list
    return merge_runs(fix_emphasis(line)).rstrip()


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
        bottom -> click through: the animation gets added below (clicking it stops it)". In the deck the
        animation replaces the diagram instead: the two stacked do not fit on one slide."""
        eq, static, gif = _find(body, eq_alt), _find(body, static_alt), _find(body, gif_alt)
        if min(eq, static, gif) < 0 or not (FIGS / noeq).exists():
            return None
        deck = [DECK, _img(FIGS / noeq), "<!-- click: replace -->", body[eq], "<!-- click: replace -->", body[gif], ":::",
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


PROPOSALS = ROOT / "tools" / "review" / "proposed-hierarchy.tsv"


def apply_proposals(lines: list[str], tab: str, warnings: list[str]) -> list[str]:
    """Titles and labels proposed for the doc but not written into it yet (proposed-hierarchy.tsv), so they can
    be judged on the slides. A row is dropped from the file once the doc carries the change or it is rejected.
      retitle  the part of a line that matches is replaced
      title    a sub-title (h3) is put before the line that matches (an untitled slide in a sequence gets one)
      cycle    as title, and the slide breaks up to the line matching `until` become click-through replacements
    """
    if not PROPOSALS.exists():
        return lines
    for row in csv.DictReader(PROPOSALS.open(), delimiter="\t"):
        if row["tab"] != tab:
            continue
        pat = re.compile(row["match"])
        at = next((k for k, ln in enumerate(lines) if pat.search(ln)), -1)
        if at < 0:
            warnings.append(f"proposal matches nothing: {row['match']!r}")
        elif row["kind"] == "retitle":
            lines = [pat.sub(row["new"], ln, count=1) for ln in lines]
        else:
            if row["kind"] == "cycle":
                end = next((k for k in range(at, len(lines)) if re.search(row["until"], lines[k])), at)
                lines[at:end] = ["<!-- click through: replace -->" if ln.strip() == "---" else ln for ln in lines[at:end]]
            # a title for an untitled slide is its sub-title (the sequence title stays on top); a cycle opens a sequence
            lines[at:at] = [f"{'##' if row['kind'] == 'cycle' else '###'} {row['new']}", ""]
    return lines


def apply_rules(lines: list[str], warnings: list[str]) -> list[str]:
    for pattern, rule in RULES:
        start = next((k for k, ln in enumerate(lines) if re.match(pattern, ln)), -1)
        if start < 0:
            continue
        end = start + 1
        while end < len(lines) and not re.match(r"^(#{1,2} |#{3,4} Explanation|---\s*$)", lines[end]):
            end += 1
        new = rule(lines[start + 1 : end])
        if new is None:
            warnings.append(f"build rule for {lines[start]!r} found nothing to build")
            continue
        lines = lines[: start + 1] + new + lines[end:]
    return lines


# ---- passes over the finished qmd ----------------------------------------------------------------

def slides(lines: list[str]) -> list[tuple[int, int, list[int]]]:
    """(start, end, visible) for every slide: split at headings and rules outside code; visible are its
    lines with something to show in the deck (not blank, a comment, or in an explanation / go-deeper)."""
    spans: list[tuple[int, int, list[int]]] = []
    fence = hidden = False
    for k, ln in enumerate(lines):
        if ln.lstrip().startswith("```"):
            fence = not fence
        elif not fence and re.match(r"^(#{1,2} |---$)", ln):
            if spans:
                spans[-1] = (spans[-1][0], k, spans[-1][2])
            spans.append((k, len(lines), []))
            continue
        elif not fence and ln.startswith("::::: {"):
            hidden = True
        if spans and ln.strip() and not hidden and not re.fullmatch(r"\s*<!--.*-->\s*", ln):
            spans[-1][2].append(k)
        if ln == ":::::":
            hidden = False
    return spans


def drop_blank_slides(lines: list[str]) -> list[str]:
    """A rule that opens a slide with nothing to show is dropped (its explanation stays with the slide
    before); so is a rule straight after a bare title (the title heads what follows)."""
    spans = slides(lines)
    drop = {a for a, _, visible in spans if lines[a] == "---" and not visible}
    drop |= {b for (a, b, _), nxt in zip(spans, spans[1:]) if lines[a].startswith("## ") and lines[nxt[0]] == "---"
             and not any(x.strip() for x in lines[a + 1 : b])}
    return [ln for k, ln in enumerate(lines) if k not in drop]


def lint(lines: list[str]) -> list[str]:
    """Doc markup that reached a slide as text: stray emphasis markers, picture syntax, click markers."""
    found = []
    for a, _, visible in slides(lines):
        title = lines[a][:40]
        fence = maths = False
        for k in visible:
            ln = lines[k]
            if ln.lstrip().startswith("```"):
                fence = not fence
            elif ln.strip() == "$$":
                maths = not maths
            if fence or maths or ln.lstrip().startswith(("```", "$$", ":::")):
                continue
            body = re.sub(rf"({CODE_OR_MATH})|<!--.*?-->|\\\*|^\s*\*\s", lambda m: "x" if m.group(1) else "", ln)
            if re.search(r"cli+ck through", body, re.I):
                found.append(f"lint: click marker shown as text on {title!r}: {ln.strip()[:60]!r}")
            for _ in range(4):  # links and pictures, innermost first
                body = re.sub(r"!?\[[^\[\]]*\](\([^()\s]*\))?(\{[^{}]*\})?", lambda m: m.group(0).split("]")[0].lstrip("![") if m.group(1) or m.group(2) else m.group(0).replace("[", "(").replace("]", ")"), body)
            if "](" in body or "![" in body:
                found.append(f"lint: picture or link syntax shown as text on {title!r}: {ln.strip()[:60]!r}")
            for pat in (r"\*\*\*(?!\s)[^*]+?(?<!\s)\*\*\*", r"\*\*(?!\s)[^*]+?(?<!\s)\*\*", r"\*(?!\s)[^*]+?(?<!\s)\*") * 2:
                body = re.sub(pat, lambda m: m.group(0).strip("*"), body)
            if "*" in body:
                found.append(f"lint: stray * on {title!r}: {ln.strip()[:60]!r}")
    return found


# ---- layout rules (deck only; the handout keeps the doc's own stacked layout) ---------------------

PIC_RE = re.compile(r"^\s*!\[.*\]\(([^()\s]+)\)\{fig-alt=")
FRAG_RE = re.compile(r"^::: \{\.fragment fragment-index=(\d+)\}$")
NOT_WIDE = 1.5  # a picture narrower than this (width / height) leaves room for text beside it
COLUMN_WORDS = (12, 90)  # fewer words read better under the picture; more do not fit in a column
COLUMN_CODE_CHARS = 44  # the longest code line a column shows without scrolling
PICTURE_COLUMN = 45  # % of the slide's width for the picture's column
PICTURE_MAX = (950, 460)  # px: the widest and tallest a picture is drawn on a slide (theme)
STACK_ROOM = 400  # px of a slide's height that pictures stacked under a title and some text can share


@functools.cache
def size_of(file: str) -> tuple[float, float]:
    """(width / height, height in px when drawn alone on a slide) of a picture file under the repo;
    (0, 0) when it cannot be read."""
    try:
        with Image.open(ROOT / file.lstrip("./")) as im:
            ratio = im.width / im.height
    except OSError:
        return 0.0, 0.0
    return ratio, min(PICTURE_MAX[1], PICTURE_MAX[0] / ratio, im.height)


def picture_size(line: str) -> tuple[float, float]:
    """size_of the picture on a qmd line; (0, 0) when the line is not a picture."""
    m = PIC_RE.match(line)
    return size_of(m.group(1)) if m else (0.0, 0.0)


def blocks(lines: list[str], a: int, b: int) -> list[tuple[int, int]]:
    """The top-level blocks of lines[a:b] as (start, end): a whole div, a code or maths fence, or the
    lines up to a blank one."""
    found, depth, fence, start = [], 0, "", None
    for k in range(a, b):
        s = lines[k].strip()
        if fence:
            fence = "" if s.startswith(fence) else fence
        elif s.startswith("```") or s == "$$":
            fence = s[:3] if s.startswith("```") else "$$"
        elif s.startswith(":::"):
            depth += 1 if "{" in s else -1
        if start is None and s:
            start = k
        if start is not None and not fence and depth == 0 and (k + 1 == b or not lines[k + 1].strip()):
            found.append((start, k + 1))
            start = None
    return found


def body_end(lines: list[str], a: int, b: int) -> int:
    """Where the part of slide lines[a:b] shown in the deck ends (its explanation and folds follow)."""
    return next((k for k in range(a + 1, b) if lines[k].startswith("::::: {")), b)


def hide_contents(lines: list[str]) -> list[str]:
    """A numbered "Contents" list on a section-opener slide is for the handout: the deck has the map."""
    out = list(lines)
    for a, b, _ in reversed(slides(lines)):
        bl = blocks(lines, a + 1, body_end(lines, a, b)) if lines[a].startswith("# ") else []
        for (s, e), (s2, e2) in zip(bl, bl[1:]):
            if lines[s:e] == ["**Contents**"] and all(re.match(r"\d+\. ", ln) for ln in lines[s2:e2]):
                out[s:e2] = [HANDOUT, "", *lines[s:e2], "", ":::"]
    return out


def fill_contents(lines: list[str]) -> list[str]:
    """The Contents marker becomes a numbered list of the tab's parts (# A · ...) with each part's slide
    titles (##) under it, so the list always matches the slides."""
    if CONTENTS_MARK not in lines:
        return lines
    items, fence = [], False
    for ln in lines:
        if ln.lstrip().startswith("```") or ln.strip() == "$$":
            fence = not fence
        if fence:
            continue
        m = re.match(r"^# ([A-Z](?:\.\d+)? · .*?)\s*(\{#.*\})?$", ln)
        if m:
            items.append((m.group(1), []))
        elif items and ln.startswith(("## ", "### ")):
            title = re.sub(r"\s*\{#.*\}$", "", ln.split(" ", 1)[1]).replace(OWN_TITLE, "").strip().rstrip(":")
            if title.lower() != "contents" and not title.lower().startswith("answers") and title not in items[-1][1]:
                items[-1][1].append(title)
    out = []
    for k, (part, subs) in enumerate(items, 1):
        out += [f"{k}. **{part}**", *(f"    - {s}" for s in subs)]
    at = lines.index(CONTENTS_MARK)
    return lines[:at] + out + lines[at + 1 :]


def split_columns(lines: list[str]) -> list[str]:
    """A slide with the split marker shows what is above it in a left column and what is below it in a
    right one (the handout keeps them stacked)."""
    out = list(lines)
    for a, b, _ in reversed(slides(lines)):
        end = body_end(lines, a, b)
        mark = next((k for k in range(a + 1, end) if lines[k] == SPLIT_MARK), None)
        if mark is None:
            continue
        top = a + 1
        while top < mark and (not lines[top].strip() or lines[top].startswith("### ")):
            top += 1
        cols = [lines[top:mark], lines[mark + 1 : end]]
        deck = [x for col in cols for x in ('::: {.column width="50%"}', "", *col, "", ":::", "")]
        out[top:end] = ["", DECK, "", ":::: {.columns}", "", *deck, "::::", "", ":::", "",
                        HANDOUT, "", *lines[top:mark], *lines[mark + 1 : end], "", ":::", ""]
    return [ln for ln in out if ln != SPLIT_MARK]


def lift_gaps(lines: list[str]) -> list[str]:
    """A gap that opens a click step moves in front of it, so it spreads the slide's top-level blocks."""
    out = list(lines)
    for k in range(len(out)):
        if out[k] == GAP:
            j = k - 1
            while j >= 0 and not out[j].strip():
                j -= 1
            if j >= 0 and out[j].startswith("::: {.fragment"):
                out[j], out[k] = GAP, out[j]
    return out


def split_at_subheadings(lines: list[str]) -> list[str]:
    """An h3 part-way down a slide (on its own or opening a click step) starts a continuation slide that
    keeps the slide's title, with the h3 as its sub-title; the clicks after it are renumbered from 1.
    An h3 straight under the title stays."""
    out = list(lines)
    for a, b, _ in reversed(slides(lines)):
        bl = blocks(lines, a + 1, body_end(lines, a, b))
        for n, (s, e) in reversed(list(enumerate(bl))):
            frag = FRAG_RE.match(lines[s])
            head = next((k for k in range(s + bool(frag), e) if lines[k].strip()), s)
            if n == 0 or not lines[head].startswith("### "):
                continue
            before = [int(x) for ln in lines[a:s] for x in re.findall(r"fragment-index=(\d+)", ln)]
            shift = int(frag.group(1)) if frag else max(before, default=0)
            stop = next((k for k in range(e, len(out)) if re.match(r"^(#{1,2} |---$)", out[k])), len(out))
            out[head:stop] = [re.sub(r"fragment-index=(\d+)", lambda m: f"fragment-index={int(m.group(1)) - shift}", ln)
                              for ln in out[head:stop]]
            if frag:
                del out[e - 1], out[s]
                head -= 1
            # the sequence keeps its title at the top; the h3 stays as the sub-title of the continuation
            if lines[a].startswith("## ") and OWN_TITLE not in out[head]:
                out[head:head] = [re.sub(r"\s*\{[^}]*\}\s*$", "", lines[a]).rstrip(), ""]
            else:  # an untitled slide, or a doc "##" reached by a click: the heading is the title
                out[head] = out[head][1:].replace(OWN_TITLE, "")
    return out


LIST_ITEM_RE = re.compile(r"^(\d+\.|[-*]) (.*)$")


def _plain(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_`]", "", s)).strip().rstrip("?:. ").lower()


def inline_answers(lines: list[str]) -> list[str]:
    """Try-it answers: a list of questions, then a click, then the same list with "→ answer" after each
    item. On the slide the questions stay put and each answer appears beside its question on that click."""
    out = list(lines)
    k = 0
    while k < len(out):
        m = FRAG_RE.match(out[k])
        if not m:
            k += 1
            continue
        end = next((j for j in range(k + 1, len(out)) if out[j] == ":::"), None)
        body = [ln for ln in out[k + 1 : end or k] if ln.strip()]
        qs_end = k - 1
        while qs_end >= 0 and not out[qs_end].strip():
            qs_end -= 1
        qs_start = qs_end
        while qs_start - 1 >= 0 and LIST_ITEM_RE.match(out[qs_start - 1]):
            qs_start -= 1
        qs = out[qs_start : qs_end + 1]
        ok = end and body and len(body) == len(qs) and all(LIST_ITEM_RE.match(q) for q in qs)
        pairs = []
        for q, a in zip(qs, body) if ok else []:
            qm, am = LIST_ITEM_RE.match(q), LIST_ITEM_RE.match(a)
            if not am or "→" not in am.group(2):
                break
            ask, ans = am.group(2).split("→", 1)
            if _plain(ask) != _plain(qm.group(2)):
                break
            ans = re.sub(r"\*+", "", ans).strip()
            pairs.append(f"{q.rstrip()} [**→ {ans}**]{{.fragment .try-answer fragment-index={m.group(1)}}}")
        if ok and len(pairs) == len(qs):
            out[qs_start : end + 1] = pairs
            k = qs_start + len(pairs)
        else:
            k += 1
    return out


def picture_beside_text(lines: list[str]) -> list[str]:
    """A slide with one picture that is not wide, and enough (but not too much) text, shows the text
    beside the picture instead of stacked around it; boxes that end the slide stay below, full width.
    The picture goes on the right when it comes last, else on the left."""
    out = list(lines)
    for a, b, _ in reversed(slides(lines)):
        end = body_end(lines, a, b)
        bl = blocks(lines, a + 1, end)
        pics = [k for k in range(a + 1, end) if PIC_RE.match(lines[k])]
        if SPLIT_MARK in lines[a + 1 : end]:
            continue  # the author placed the columns
        if len(pics) != 1 or (pics[0], pics[0] + 1) not in bl or not 0 < picture_size(lines[pics[0]])[0] < NOT_WIDE:
            continue  # no picture, several, one inside a click step or a box, or a wide one
        if any(re.match(r"\||```\{=|:::+ ?\{(\.content-|layout-|\.columns)", ln) for ln in lines[a + 1 : end]):
            continue  # a table, an embedded widget, or a layout already
        while lines[bl[-1][0]].startswith("::::{.callout"):
            bl.pop()
        top = a + 1
        if lines[bl[0][0]].startswith("### ") and bl[0][0] != pics[0]:  # a sub-title stays above the columns
            top = bl.pop(0)[1]
        if not bl or pics[0] not in [s for s, _ in bl]:
            continue
        last = bl[-1][1]
        text = [k for s, e in bl if s != pics[0] for k in (*range(s, e), -1)]
        fence, code, words = False, 0, 0
        for ln in (lines[k] for k in text if k >= 0):
            if ln.lstrip().startswith("```"):
                fence = not fence
            elif not ln.startswith(":::"):
                words += len(ln.split())
                code = max(code, len(ln.rstrip()) if fence else 0)
        if not COLUMN_WORDS[0] <= words <= COLUMN_WORDS[1] or code > COLUMN_CODE_CHARS:
            continue
        cols = [(PICTURE_COLUMN, [lines[pics[0]]]), (100 - PICTURE_COLUMN, [lines[k] if k >= 0 else "" for k in text])]
        deck = [x for w, col in (cols[::-1] if bl[-1][0] == pics[0] else cols)
                for x in (f'::: {{.column width="{w}%"}}', "", *col, "", ":::", "")]
        out[top:last] = ["", DECK, "", ":::: {.columns}", "", *deck, "::::", "", ":::", "",
                         HANDOUT, "", *lines[top:last], "", ":::", ""]
    return out


class Converter:
    def __init__(self, images: list[tuple[str, str]], rel: str, anchor: str | None, tab: str = ""):
        self.tab = tab
        self.title = ""  # the title of the slide sequence we are in (continuation slides repeat it)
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
        self.last_is_pic = False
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
        self.each_mode = False

    def end_slide(self) -> None:
        self.close_region()
        self.frag_n = 0
        self.last_block = None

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
        alt = re.sub(r"\s+", " ", alt.replace('"', "'").replace("\\", ""))
        return f'![{balance(caption)}]({self.rel}{file}){{fig-alt="{alt}"}}'

    def flush_fig(self, caption: str = "") -> None:
        if self.pending_fig is None:
            return
        files = self.pending_fig
        self.pending_fig = None
        swap = len(files) == 1 and self.stack_too_tall(files[0].split("\x00")[0]) and self.replace_last_block()
        if swap:  # as if the doc had a click marker between the two pictures
            self.frag_n += 1
            self.emit("", f"::: {{.fragment .replace-in fragment-index={self.frag_n}}}")
        start = len(self.out)
        self._emit_fig(files, caption)
        self.set_picture(start)
        if swap:  # only the picture waits for the click: what follows it is on the slide from the start
            self.emit(":::", "")
            self.last_block = (start - 1, len(self.out) - 2)

    def stack_too_tall(self, file: str) -> bool:
        """A picture straight after another (no click marker between them), on a slide, when the
        stack would not fit: the new picture then takes the old one's place on a click."""
        if self.region != "body" or self.box_depth or not (self.last_block and self.last_is_pic):
            return False
        a, b = self.last_block
        heights = [*(picture_size(ln)[1] for ln in self.out[a : b + 1]), size_of(file)[1]]
        return not any(x.strip() for x in self.out[b + 1 :]) and sum(heights) > STACK_ROOM and heights[-1] > 0

    def set_picture(self, start: int) -> None:
        """Record out[start:] as the last picture; pictures straight after one another count as one."""
        if self.last_block and self.last_is_pic and not any(x.strip() for x in self.out[self.last_block[1] + 1 : start]):
            start = self.last_block[0]
        self.last_block, self.last_is_pic = (start, len(self.out) - 1), True

    def picture_swap(self, lines: list[str], i: int) -> bool:
        """A click straight after a picture, when the step it reveals is a picture too (alone or under
        one line of lead-in text), swaps the old picture for the new step instead of stacking them."""
        if self.last_block is None or not self.last_is_pic or any(x.strip() for x in self.out[self.last_block[1] + 1 :]):
            return False
        step = [ln.strip() for ln in lines[i:] if ln.strip()][:2]
        pic = [ln.lstrip("* ").startswith(("&#91;image:", "[image:", "&#91;embedded content:")) for ln in step]
        lead_in = len(step) == 2 and not re.match(r"^(#{1,3} |---$|```|:::)", step[0]) and not INLINE_CLICK_RE.search(step[0])
        return bool(pic) and (pic[0] or (lead_in and pic[1]))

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
                self.emit(f"[{balance(caption)}]{{.caption}}", "")

    # ---- main
    def convert(self, lines: list[str], drop_title: bool) -> str:
        lines = apply_rules(apply_proposals(lines, self.tab, self.warnings), self.warnings)
        # a list item that is only a code block: the fence continues the item above instead of opening its own
        lines = [re.sub(r"^(\s*)[-*] (```\w*\s*)$", r"\1  \2", ln) for ln in lines]
        # a click marker sharing a line with other content gets a line of its own
        split: list[str] = []
        for ln in lines:
            if ln.lstrip().startswith("```"):
                split.append(ln)
                continue
            if "~~" in ln:  # struck through in the doc = not wanted, and neither are the markers left around it
                ln = re.sub(r"~~.*?~~", "", ln)
                if not re.search(r"\w", ln):
                    continue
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
        code_lang = code_indent = ""
        code_start = 0
        first_h1 = True
        while i < len(lines):
            raw = lines[i]
            i += 1
            if in_code:
                if raw.strip().startswith("```"):
                    in_code = False
                    self.emit(code_indent + "$$" if code_lang == "latex" else raw.rstrip())
                    if code_lang == "latex":
                        self.emit("")
                    else:
                        self.last_block = (code_start, len(self.out) - 1)
                        self.last_is_pic = False
                elif raw.strip() or code_lang != "latex":  # a blank line would end the display maths
                    self.emit(raw)
                continue
            if raw.strip().startswith("```"):
                self.flush_fig()
                code_lang = raw.strip()[3:].strip()
                in_code = True
                self.emit("")
                code_start = len(self.out)
                code_indent = raw[: len(raw) - len(raw.lstrip())]
                self.emit(code_indent + "$$" if code_lang == "latex" else raw.rstrip())
                continue

            line = clean(raw)
            s = line.strip()
            if re.fullmatch(r"#{1,6}|\\", s):  # an empty heading, a lone hard break
                continue

            # headings
            m = re.match(r"^(#{1,4}) (.*)$", s)
            if m:
                level, text = len(m.group(1)), m.group(2).strip()
                text = re.sub(r"^\*\*([^*]+)\*\*$", r"\1", text)  # a heading is bold already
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
                    self.title = ""
                    self.emit("", f"# {text}{anchor}", "")
                    continue
                if level == 2:
                    if self.last_click_heading and self.region == "body":
                        # a heading straight after a click marker: an h3 (split_at_subheadings then
                        # gives it a continuation slide, which that click moves on to)
                        self.flush_fig()
                        self.emit("", f"### {OWN_TITLE}{text}", "")  # a slide title of its own, not a sub-title
                        self.title = text
                        self.last_click_heading = False
                        continue
                    self.end_slide()
                    self.emit("", f"## {text}", "")
                    self.title = text
                    continue
                if level in (3, 4) and re.match(r"^explanation\s*$", text, re.I):
                    self.close_region()
                    self.emit("", "::::: {.explanation}", "")
                    self.region = "explanation"
                    continue
                if level in (3, 4) and re.match(r"^go[ -]deeper", text, re.I):
                    self.close_region()
                    title = re.sub(r"^go[ -]deeper:?\s*", "", text, flags=re.I).strip("* ")
                    title = f"Go deeper: {title}" if title else "Go deeper"
                    title = title.replace('"', "'")
                    self.emit("", f'::::: {{.callout-note .go-deeper collapse="true" title="{title}"}}', "")
                    self.region = "deeper"
                    continue
                if self.box_depth and level >= 3:  # a heading inside a box would open a slide of its own
                    self.flush_fig()
                    self.emit("", f"**{text.strip('* ')}**", "")
                    continue
                if level == 3 and self.out and self.prev_nonblank() == "---":
                    self.out.pop() if self.out[-1] == "" else None
                    self.drop_last_rule()
                    self.end_slide()
                    if self.title:  # a sequence keeps its title at the top; the h3 is the sub-title
                        self.emit("", f"## {self.title}", "", f"### {text}", "")
                    else:
                        self.emit("", f"## {text}", "")
                        self.title = text
                    continue
                self.flush_fig()
                self.emit("", "#" * level + " " + text, "")
                self.last_click_heading = False
                continue

            if s == "---":
                self.end_slide()
                nxt = next((ln.strip() for ln in lines[i:] if ln.strip()), "")
                if self.title and self.region == "body" and not nxt.startswith("#") and nxt != "---":
                    self.emit("", f"## {self.title}", "")  # a break inside a sequence: same title, next slide
                else:
                    self.emit("", "---", "")
                continue

            # click-through marker
            if CLICK_RE.match(s):
                if self.region != "body":
                    continue
                self.flush_fig()
                if re.search(r"\beach\b", s, re.I):
                    # "one for each of these points": the next list, one item per click
                    self.each_mode = True
                    continue
                swap = re.search(r"replace", s, re.I) or (not re.search(r"below", s, re.I) and self.picture_swap(lines, i))
                if swap and self.replace_last_block():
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
            if cm:
                cap = caption_text(cm)
                if self.pending_fig is not None:
                    self.flush_fig(cap)
                else:
                    self.emit("", f"[{balance(cap)}]{{.caption}}", "")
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
                    self.flush_fig(caption_text(cm2))
                elif rest:
                    self.flush_fig()
                    self.emit(rest)
                continue
            if self.pending_fig is not None and re.fullmatch(r"\\?<!--(?!.*cli+ck).*-->", s):
                continue  # an authoring note between a picture and its caption (invisible) does not end the picture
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
                self.set_picture(len(self.out) - 1)
                continue

            # boxes
            bm = BOX_OPEN_RE.match(s) if s.lstrip("*").startswith("[") else None
            if bm and (bm.group("kind") or re.match(r"^\**\[\s*(?:\*\*)?(box|Box)", s)):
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
                    self.emit(self.box_text(rest))
                    while i < len(lines) and (not lines[i].strip() or re.match(r"^\s*([-*]|\d+\.)\s", lines[i])):
                        if not lines[i].strip() and (i + 1 >= len(lines) or not re.match(r"^\s*([-*]|\d+\.)\s", lines[i + 1])):
                            break
                        self.emit(clean(lines[i]))
                        i += 1
                    self.close_box()
                    continue
                if self.box_closes(rest):
                    self.emit(self.box_text(self.strip_close(rest)))
                    self.close_box()
                elif rest:
                    self.emit(self.box_text(rest))
                continue
            if self.box_depth and self.box_closes(s):
                body = self.strip_close(line)
                if body.strip():
                    self.emit(self.box_text(body))
                self.close_box()
                continue
            if self.box_depth:
                line = strip_italic_wrap(line)
            if s.startswith("<!--") and "MDS-thesis box" in s:
                self.emit(s)
                continue
            nm = NOTE_RE.fullmatch(s)
            if nm and not CLICK_RE.match(s):
                self.build_note(nm.group("note"))
                continue

            self.emit(line)

        self.end_slide()
        text = "\n".join(self.out)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"(\n---\n)(\s*\n---\n)+", r"\1", text)
        # a rule straight before a heading is redundant
        text = re.sub(r"\n---\n\n(#{1,2} )", r"\n\1", text)
        text = re.sub(r"\n::::: \{\.explanation\}\s*\n:::::\n", "\n", text)  # nothing was written under it
        out = self.add_widget_slides(drop_blank_slides(fill_contents(text.split("\n"))))
        out = picture_beside_text(inline_answers(split_at_subheadings(hide_contents(out))))
        out = lift_gaps(split_columns(out))
        out = [ln.replace(OWN_TITLE, "") for ln in out]
        self.warnings += dict.fromkeys(lint(out))  # (a slide in columns holds its text twice: deck, handout)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"

    def add_widget_slides(self, lines: list[str]) -> list[str]:
        """An "Explore" slide after each slide named in WIDGET_SLIDES (after its explanation and folds)."""
        for pattern, file, title in WIDGET_SLIDES:
            span = next(((a, b) for a, b, _ in slides(lines) if lines[a].startswith("## ") and re.search(pattern, lines[a].replace("*", ""))), None)
            if span is None:
                continue
            if not (ROOT / "assets" / "widgets" / file).exists():
                self.warnings.append(f"widget slide {title!r} skipped: no assets/widgets/{file}")
                continue
            lines[span[1] : span[1]] = ["", f"## Explore: {title} {{.widget-slide}}", "", "```{=html}",
                                        f"{{{{< include {self.rel}assets/widgets/{file} >}}}}", "```", ""]
        return lines

    def build_note(self, note: str) -> None:
        """Carry out a <!-- note --> from the doc, or drop it with a warning (it is never passed through)."""
        classes = [c for w, c in STYLE_WORDS.items() if re.search(rf"\b{w}\b", note, re.I)]
        if "^^" in note and classes and self.style_previous(classes):
            return
        if re.search(r"\b(LHS|left)\b", note, re.I) and re.search(r"\b(RHS|right)\b", note, re.I):
            self.flush_fig()
            self.emit("", SPLIT_MARK, "")
            return
        if self.title.strip().lower() == "contents" and re.search(r"\bupdate\b|\blatest\b|contents", note, re.I):
            self.emit("", CONTENTS_MARK, "")
            return
        if re.search(r"line break|even(ly)? spac|spread", note, re.I):
            self.flush_fig()
            self.emit("", GAP, "")
            return
        self.warnings.append(f'build note not implemented (dropped) on "{self.title}": <!-- {note} -->')

    def style_previous(self, classes: list[str]) -> bool:
        """Wrap the paragraph just above in a div with these classes."""
        end = len(self.out)
        while end and not self.out[end - 1].strip():
            end -= 1
        start = end
        while start and self.out[start - 1].strip():
            start -= 1
        if start == end or self.out[end - 1].lstrip().startswith((":::", "#", "```")):
            return False
        cls = " ".join(f".{c}" for c in classes)
        self.out[start:end] = [f"::: {{{cls}}}", *self.out[start:end], ":::"]
        return True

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
    def box_text(s: str) -> str:
        """Box text once the marker around it is gone: the emphasis the marker hid can now be repaired."""
        return merge_runs(fix_emphasis(strip_italic_wrap(s)))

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
    conv = Converter(load_images(a.image_map, a.tab), a.rel, a.anchor, a.tab)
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
