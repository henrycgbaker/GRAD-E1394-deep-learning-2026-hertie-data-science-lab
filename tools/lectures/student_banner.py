"""Give the per-lecture handouts the student banner: links to what is on the course site.

Quarto puts the navbar of the full local build (_quarto.yml) on every page; its targets are not
published, so on the course site they 404. This swaps the whole banner in place. Links are
absolute, so a downloaded handout works too. `make lectures` runs it; it is safe to re-run.

    python tools/lectures/student_banner.py <handout.html> ...
"""

import re
import sys
from html import escape
from pathlib import Path

from make_wrappers import LECTURES

SITE = "https://hertie-deep-learning-f2026.github.io"
HEADER = re.compile(r'<header id="quarto-header".*?</header>', re.DOTALL)


def lecture_url(folder: str, page: str) -> str:
    """The course site serves lecture L01_x at lectures/01_x/."""
    return f"{SITE}/files/materials/lectures/{folder.removeprefix('L')}/{page}"


def link(text: str, url: str) -> str:
    return f'<li class="nav-item"><a class="nav-link" href="{url}"><span class="menu-text">{text}</span></a></li>'


def day_menu(day: int) -> str:
    items = "\n".join(
        f'<li><a class="dropdown-item" href="{lecture_url(folder, "handout.html")}">'
        f'<span class="dropdown-text">{escape(title)}</span></a></li>'
        for folder, (title, lecture_day, _) in LECTURES.items()
        if lecture_day == day
    )
    return f'''<li class="nav-item dropdown">
<a class="nav-link dropdown-toggle" href="#" id="nav-menu-day-{day}" role="link" data-bs-toggle="dropdown" aria-expanded="false"><span class="menu-text">Day {day}</span></a>
<ul class="dropdown-menu" aria-labelledby="nav-menu-day-{day}">
{items}
</ul>
</li>'''


def banner(folder: str) -> str:
    return f'''<header id="quarto-header" class="headroom fixed-top">
<nav class="navbar navbar-expand-lg" data-bs-theme="dark">
<div class="navbar-container container-fluid">
<div class="navbar-brand-container mx-auto"><a class="navbar-brand" href="{SITE}/"><span class="navbar-title">Deep Learning Workshop 2026</span></a></div>
<button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarCollapse" aria-controls="navbarCollapse" role="menu" aria-expanded="false" aria-label="Toggle navigation" onclick="if (window.quartoToggleHeadroom) {{ window.quartoToggleHeadroom(); }}"><span class="navbar-toggler-icon"></span></button>
<div class="collapse navbar-collapse" id="navbarCollapse">
<ul class="navbar-nav navbar-nav-scroll me-auto">
{link("Home", f"{SITE}/")}
{day_menu(1)}
{day_menu(2)}
{link("Slides", lecture_url(folder, "slides.html"))}
{link("Labs", f"{SITE}/labs/")}
</ul>
</div>
</div>
</nav>
</header>'''


for path in map(Path, sys.argv[1:]):
    html = path.read_text(encoding="utf-8")
    new, count = HEADER.subn(lambda _: banner(path.parent.name), html)
    if count != 1:
        sys.exit(f"{path}: expected one banner, found {count}")
    path.write_text(new, encoding="utf-8")
    print(path)
