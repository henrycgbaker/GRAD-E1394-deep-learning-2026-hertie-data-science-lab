"""Copy the built lectures into the course materials repo, named and linked for students.

`_site/lectures/L02_engine-inference/{slides,handout}.html` become
`<materials>/lectures/02_engine-inference/{1-slides,2-handout}.html`: the course site and
GitHub list files by name, so the slides come first. Quarto puts the navbar of the full local build
(_quarto.yml) on every handout; its targets are not published, so the handout gets a banner that links to
what is on the course site. Links are absolute, so a downloaded handout works too.

    python tools/lectures/export_student.py <course materials repo>
"""

import re
import shutil
import sys
from html import escape
from pathlib import Path

from make_wrappers import DAYS, LECTURES, ROOT

SITE = "https://hertie-deep-learning-f2026.github.io"
SLIDES, HANDOUT = "1-slides.html", "2-handout.html"
LAB_SERIES = (
    "https://github.com/hertie-deep-learning-f2026/materials/blob/main/lab-series"
)
LABS = {
    "lab-01_python-foundations": "Lab 1 · Python foundations",
    "lab-02_feedforward-networks": "Lab 2 · Feed-forward networks",
    "lab-03_training-diagnostics": "Lab 3 · Training diagnostics",
    "lab-04_cnns": "Lab 4 · Convolutional neural networks",
    "lab-05_modern-cnns-transfer": "Lab 5 · Modern CNNs and transfer learning",
    "lab-06_rnn-foundations": "Lab 6 · RNN foundations",
    "lab-07_lstm-gru": "Lab 7 · LSTM and GRU",
    "lab-08_seq2seq-attention": "Lab 8 · Seq2seq and attention",
    "lab-09_transformers": "Lab 9 · Transformers",
    "lab-10_finetuning-evaluation-mlops": "Lab 10 · Fine-tuning, evaluation and MLOps",
}


def menu(text: str, items: str) -> str:
    key = f"nav-menu-{text.lower()}"
    return f"""<li class="nav-item dropdown">
<a class="nav-link dropdown-toggle" href="#" id="{key}" role="link" data-bs-toggle="dropdown" aria-expanded="false"><span class="menu-text">{text}</span></a>
<ul class="dropdown-menu" aria-labelledby="{key}">
{items}
</ul>
</li>"""


def item(text: str, url: str) -> str:
    return f'<li><a class="dropdown-item" href="{url}"><span class="dropdown-text">{escape(text)}</span></a></li>'


def lecture_items(page: str) -> str:
    """One item per lecture, under its day."""
    lines = []
    for day in DAYS:
        lines.append(
            f'<li><h6 class="dropdown-header" style="padding-top:0.7rem">Day {day}</h6></li>'
        )
        for folder, (title, lecture_day, _) in LECTURES.items():
            if lecture_day == day:
                url = (
                    f"{SITE}/files/materials/lectures/{folder.removeprefix('L')}/{page}"
                )
                lines.append(item(title, url))
    return "\n".join(lines)


def banner() -> str:
    labs = "\n".join(
        item(text, f"{LAB_SERIES}/{name}.ipynb") for name, text in LABS.items()
    )
    return f'''<header id="quarto-header" class="headroom fixed-top">
<nav class="navbar navbar-expand-lg" data-bs-theme="dark">
<div class="navbar-container container-fluid">
<div class="navbar-brand-container mx-auto"><a class="navbar-brand" href="{SITE}/"><span class="navbar-title">Deep Learning Workshop 2026</span></a></div>
<button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarCollapse" aria-controls="navbarCollapse" role="menu" aria-expanded="false" aria-label="Toggle navigation" onclick="if (window.quartoToggleHeadroom) {{ window.quartoToggleHeadroom(); }}"><span class="navbar-toggler-icon"></span></button>
<div class="collapse navbar-collapse" id="navbarCollapse">
<ul class="navbar-nav navbar-nav-scroll me-auto">
<li class="nav-item"><a class="nav-link" href="{SITE}/"><span class="menu-text">Home</span></a></li>
{menu("Slides", lecture_items(SLIDES))}
{menu("Handouts", lecture_items(HANDOUT))}
{menu("Labs", labs)}
</ul>
</div>
</div>
</nav>
</header>'''


def swap(pattern: str, new: str, html: str) -> str:
    html, count = re.subn(pattern, lambda _: new, html, flags=re.DOTALL)
    if count != 1:
        sys.exit(f"expected one match for {pattern!r}, found {count}")
    return html


materials = Path(sys.argv[1])
for folder in LECTURES:
    built = ROOT / "_site" / "lectures" / folder
    out = materials / "lectures" / folder.removeprefix("L")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(built / "slides.html", out / SLIDES)
    html = (built / "handout.html").read_text(encoding="utf-8")
    html = swap(r'<header id="quarto-header".*?</header>', banner(), html)
    html = swap(r'<a href="slides\.html">', f'<a href="{SLIDES}">', html)
    (out / HANDOUT).write_text(html, encoding="utf-8")
    print(out)
