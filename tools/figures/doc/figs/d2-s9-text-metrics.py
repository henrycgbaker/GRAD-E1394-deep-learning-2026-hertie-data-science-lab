"""S9 LLMs in use: when the output is text, overlap metrics reward the wording, not the meaning.

One reference summary of a climate-plan paragraph (the plan of d2-s7-llm-rag-pipeline: a 45% cut by 2030, half
of it depending on international finance) and two model-written candidates:
  1 a faithful paraphrase that shares few words with the reference;
  2 a copy of the reference with one word added ("not"), which reverses its meaning.
Exact match and ROUGE-1 are computed here: lower-case word tokens (letters, digits, %), ROUGE-1 = clipped
unigram recall = matched reference words / reference words. Candidate 1: 3/10 = 0.30; candidate 2: 10/10 = 1.00.
The human verdict is the reading of the two sentences (it is the point of the slide, not a measurement).

Frames: 1 reference and two candidates  2 exact match: 0 and 0  3 ROUGE-1: matched words shaded,
0.30 against 1.00  4 a human reader: the paraphrase is right, the copy says the opposite (the one word marked)
5 the four ways to score text, as a summary table.
Outputs: d2-s9-text-metrics-1.png ... -5.png, .gif, and the static .png/.svg (= last frame)."""
import re
import sys
from collections import Counter
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, SAGE, TERRA, GHOST, BF, DARK, txt, rbox, width, progress,
                              render, tint)

NAME = "d2-s9-text-metrics"
REF = "The 45% cut by 2030 is conditional on international finance."
CANDS = ["The 2030 target of 45% holds only if foreign funding arrives.",
         "The 45% cut by 2030 is not conditional on international finance."]
HUMAN = [("right", "faithful"), ("wrong", "the opposite")]


def toks(s):
    return re.findall(r"[a-z0-9%]+", s.lower())


def rouge1(cand, ref):
    c, r = Counter(toks(cand)), Counter(toks(ref))
    return sum(min(n, c[w]) for w, n in r.items()) / sum(r.values())


EM = [int(toks(c) == toks(REF)) for c in CANDS]
R1 = [rouge1(c, REF) for c in CANDS]
NREF = len(toks(REF))
MATCH = [sum(min(n, Counter(toks(c))[w]) for w, n in Counter(toks(REF)).items()) for c in CANDS]
assert EM == [0, 0] and MATCH == [3, 10] and NREF == 10

CW, CH = 2800, 1500
X0, XW = 60, 1790                                 # text cards
YC = [215, 420, 610]                              # card tops: reference, candidate 1, candidate 2
HC = 150
XS = [2010, 2320, 2630]                           # score columns: exact match, ROUGE-1, human
FS = 28


def card(c, y, label, s, ec, fc, f, which=None):
    rbox(c, X0, y, XW, HC, ec=ec, fc=fc, lw=3.2, r=14)
    txt(c, X0 + 24, y + 40, label, fs=24, ha="left", color=MUTED)
    # the sentence word by word, so words can be shaded
    x, yy = X0 + 24, y + 100
    refw = Counter(toks(REF))
    used = Counter()
    for w in s.split(" "):
        tw = width(c, w, FS)
        key = toks(w)[0] if toks(w) else ""
        hit = which is not None and f >= 3 and key in refw and used[key] < refw[key]
        if which is not None and key in refw:
            used[key] += 1
        if hit:
            c.ax.add_patch(Rectangle((x - 5, yy - 27), tw + 10, 54, fc=tint(SAGE, 0.45), ec="none", zorder=4))
        if which == 1 and key == "not" and f >= 4:
            c.ax.add_patch(Rectangle((x - 7, yy - 30), tw + 14, 60, fc="none", ec=TERRA, lw=4.5, zorder=6))
        txt(c, x, yy, w, fs=FS, ha="left", z=7)
        x += tw + width(c, "a", FS) * 0.75


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 50, 70, "when the output is text, which summary is right?", fs=34, ha="left")
    txt(c, 50, 128, "a climate plan's paragraph, summarised", fs=24, ha="left", color=MUTED)
    card(c, YC[0], "reference (written by a person)", REF, "#8a8a8a", "white", f)
    for k, s in enumerate(CANDS):
        card(c, YC[k + 1], f"model output {k + 1}", s, OCHRE, tint(OCHRE, 0.12), f, which=k)
    # score columns
    heads = ["exact\nmatch", "ROUGE-1", "human"]
    for j, h in enumerate(heads):
        on = f >= j + 2
        txt(c, XS[j], YC[1] - 50, h, fs=26, color=INK if on else GHOST, va="bottom", linespacing=1.1)
    for k in range(2):
        ym = YC[k + 1] + HC / 2
        if f >= 2:
            txt(c, XS[0], ym, f"{EM[k]}", fs=34)
        if f >= 3:
            txt(c, XS[1], ym - 22, f"{R1[k]:.2f}", fs=34, fam=BF)
            txt(c, XS[1], ym + 30, f"{MATCH[k]}/{NREF} words", fs=21, color=MUTED)
        if f >= 4:
            verdict, why = HUMAN[k]
            txt(c, XS[2], ym - 22, verdict, fs=34, fam=BF, color=INK if k == 0 else TERRA)
            txt(c, XS[2], ym + 30, why, fs=21, color=MUTED)
    if f >= 3:
        txt(c, X0 + 24, YC[2] + HC + 50, "shaded: words that also appear in the reference", fs=22, ha="left",
            color=MUTED)
    # summary table
    if f >= 5:
        yt = 960
        cols = [X0 + 24, 640, 1620]
        for j, h in enumerate(["score", "what it compares", "the catch"]):
            txt(c, cols[j], yt, h, fs=25, ha="left", color=MUTED)
        c.ax.plot([X0, CW - 60], [yt + 32, yt + 32], color="#9a9a9a", lw=2, zorder=3)
        rows = [("exact match", "the identical string", "almost never fires on free text"),
                ("ROUGE / BLEU", "word overlap with a reference", "rewards the wording, not the meaning"),
                ("LLM-as-judge", "a second model, with a rubric", "the judge has its own biases"),
                ("human rating", "people, with a rubric", "slow; the standard to validate against")]
        for n, row in enumerate(rows):
            y = yt + 90 + n * 72
            for j, s in enumerate(row):
                txt(c, cols[j], y, s, fs=27, ha="left", fam=BF if j == 0 else "cmr10",
                    color=INK if j < 2 else DARK)
    progress(c, f - 1, ["three texts", "exact match", "ROUGE-1", "human", "summary"], CW, CH, w=440, fs=20)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4, 5], 2600, hold=5500)
    print("exact", EM, "rouge1", [round(r, 2) for r in R1], "tokens ref", toks(REF))
