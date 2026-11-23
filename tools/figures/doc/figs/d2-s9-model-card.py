"""S9 LLMs in use: reading a model card. A schematic, unbranded card (generic <family>/<size>-Instruct) laid out
like a Hugging Face model page, with the six fields a thesis has to read, one per frame, each with a margin note
saying what it decides for the thesis; the last frame assembles the methods-section sentence from the fields.

No real model is described: the name is a placeholder and every value is an example of the kind of value the
field holds (size, context length, cut-off, licence string). The revision is a 7-character commit hash computed
here (sha1 of the placeholder name), as the Hub shows one for every version.

Frames: 1 the card; 2 base model and post-training; 3 training data, languages and cut-off; 4 size and context
length; 5 licence; 6 evaluation and limitations; 7 revision hash; 8 the methods sentence built from the fields.
Outputs: d2-s9-model-card-1.png ... -8.png, .gif, static .png/.svg (= last frame)."""
import hashlib
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, BLUE, BF, TT, txt, rbox, progress, render, tint, width)

NAME = "d2-s9-model-card"
MODEL = "<family>/<size>-Instruct"
REV = hashlib.sha1(MODEL.encode()).hexdigest()[:7]
FAM = r"$\langle$family$\rangle$/$\langle$size$\rangle$"        # the placeholder in Computer Modern text
# (field title, two lines on the card, two-line margin note: what it decides for the thesis)
FIELDS = [
    ("Base model and post-training",
     [f"fine-tuned from {FAM}, a base model", "instruction tuning, then preference tuning"],
     ["base or chat model?", "decides how you prompt it (the chat template)"]),
    ("Training data",
     ["web text, code and books; 7 languages", "knowledge cut-off: 2024-12"],
     ["does it read your language? nothing after the", "cut-off; your test set may be in what it saw"]),
    ("Size and context",
     ["7.6B parameters, bf16", "context length: 32,768 tokens"],
     ["do your documents fit in one call?", "does it fit on your GPU?"]),
    ("Licence",
     ["apache-2.0", "use, modify and redistribute"],
     ["may you use it for research", "and publish what it produces?"]),
    ("Evaluation and limitations",
     ["benchmarks: general knowledge, maths (English)", "may state false facts; mainly tested in English"],
     ["tested on anything like your task?", "which errors to look for in yours"]),
    ("Files and versions",
     [f"revision {REV}  (commit hash)", "config.json, tokenizer.json, model.safetensors"],
     ["the exact version you ran:", "pin it in the code, cite it in the thesis"]),
]
STEPS = ["card", "base model", "data", "size", "licence", "evaluation", "revision", "methods"]

CW, CH = 2600, 1900
FS_MIN = 18
KX0, KX1, KY0 = 80, 1330, 130                  # the card
FY0, FH, FG = 360, 168, 12                     # field rows
NX0 = 1480                                     # margin notes


def field_y(i):
    return FY0 + i * (FH + FG)


def card(c, cur):
    rbox(c, KX0, KY0, KX1 - KX0, field_y(6) - KY0 + 10, ec="#9a9a9a", fc="white", lw=3, r=18, z=1)
    txt(c, KX0 + 40, KY0 + 62, MODEL, fs=30, ha="left", fam=TT)
    x = KX0 + 40
    for tag in ["text generation", "7 languages", "apache-2.0", "7.6B params"]:
        w = width(c, tag, 20) + 40
        rbox(c, x, KY0 + 115, w, 52, ec="#c4c4c4", fc="#f4f4f4", lw=2, r=10, z=2)
        txt(c, x + w / 2, KY0 + 141, tag, fs=20, color="#555555")
        x += w + 18
    c.ax.plot([KX0 + 20, KX1 - 20], [FY0 - 22, FY0 - 22], color="#e0e0e0", lw=2, zorder=2)
    for i, (title, lines, _) in enumerate(FIELDS):
        y = field_y(i)
        on = cur == i
        if on:
            rbox(c, KX0 + 20, y, KX1 - KX0 - 40, FH, ec=OCHRE, fc=tint(OCHRE, 0.14), lw=4.2, r=12, z=2)
        col = INK if cur is None or on or cur >= 6 else "#8a8a8a"
        txt(c, KX0 + 44, y + 40, title, fs=25, ha="left", fam=BF, color=col)
        for k, ln in enumerate(lines):
            txt(c, KX0 + 44, y + 90 + k * 42, ln, fs=22, ha="left", color=col,
                fam=TT if ("revision" in ln or ".json" in ln) else "cmr10")


def notes(c, cur):
    txt(c, NX0, FY0 - 70, "what it decides for your thesis", fs=26, ha="left", color=MUTED)
    for i, (_, _, note) in enumerate(FIELDS):
        if cur is None or i > cur:
            continue
        y = field_y(i)
        on = i == cur
        col = INK if on else "#9a9a9a"
        c.ax.plot([KX1 - 20, NX0 - 30], [y + FH / 2, y + FH / 2], color=OCHRE if on else "#dddddd", lw=3 if on else 2,
                  zorder=1)
        c.ax.plot([NX0 - 30, NX0 - 30], [y + 30, y + FH - 30], color=OCHRE if on else "#dddddd", lw=5, zorder=1,
                  solid_capstyle="round")
        for k, ln in enumerate(note):
            txt(c, NX0, y + 58 + k * 48, ln, fs=24, ha="left", color=col)


def methods(c):
    y0 = field_y(6) + 50
    rbox(c, KX0, y0, CW - 2 * KX0, 250, ec=BLUE, fc=tint(BLUE, 0.08), lw=3, r=16)
    txt(c, KX0 + 30, y0 + 44, "methods section, from the card", fs=24, ha="left", color=MUTED)
    lines = [f"We used {FAM}-Instruct (revision {REV}), an instruction-tuned model of 7.6B parameters",
             "with a 32,768-token context and a training cut-off of 2024-12, under the apache-2.0 licence,",
             "run on 2026-11-23 with greedy decoding; prompts, examples and raw outputs are in the replication files."]
    for k, ln in enumerate(lines):
        txt(c, KX0 + 30, y0 + 102 + k * 50, ln, fs=24, ha="left")


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, KX0, 62, "read the model card before you use the model", fs=32, ha="left")
    txt(c, CW - 60, 62, "schematic: values are examples", fs=21, ha="right", color=MUTED)
    cur = None if f == 1 else (f - 2 if f <= 7 else 6)
    card(c, cur if f <= 7 else 7)
    notes(c, cur)
    if f == 8:
        methods(c)
    progress(c, f - 1, STEPS, CW, CH, w=300, fs=FS_MIN)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(1, 9)), [2400] + [2800] * 6 + [3200], hold=5500)
    print("revision", REV)
