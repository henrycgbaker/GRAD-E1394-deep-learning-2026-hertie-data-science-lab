"""S9 LLMs in use: decode greedily, log everything. A run log as a picture.

Top: one sentence, the model's next-token probabilities over three labels (softmax of fixed logits [2.0, 1.4,
0.7]: welfare 0.55, economy 0.30, society 0.15), the same call made three times. Sampled at temperature 1, the
three runs disagree (the draws are real, numpy seed SEED, the first seed whose three draws are not all the same);
at temperature 0 (greedy) every run takes the top label.
Bottom: the run log that goes with every call: date, model, revision, prompt file and hash, examples, schema,
decoding, seed, raw output. A year later, a re-run with the same log fields can be compared field by field.

All names are generic: `<family>/<size>-Instruct`, revision a3f9c21, prompt_v3.txt (sha 9e41b07).

Frames: 1 sampled vs greedy  2 + the run log  3 + a re-run a year later, every field matched.
Outputs: d2-s9-run-log-1.png ... -3.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s7_llm_common import (Canvas, INK, MUTED, SAGE, TERRA, OCHRE, TT, BF, txt, rbox, hbars, progress,
                              render, softmax, tint)

NAME = "d2-s9-run-log"
LABELS = ["welfare", "economy", "society"]
P = softmax([2.0, 1.4, 0.7])
SEED = next(s for s in range(100) if len(set(np.random.default_rng(s).choice(3, 3, p=P))) > 1)
DRAWS = [LABELS[i] for i in np.random.default_rng(SEED).choice(3, 3, p=P)]
GREEDY = [LABELS[int(np.argmax(P))]] * 3
assert len(set(DRAWS)) > 1 and GREEDY == ["welfare"] * 3
SENT = "Every pensioner will get free bus travel."

LOG = [("date", "2026-11-23"), ("model", "<family>/<size>-Instruct"), ("revision", "a3f9c21"),
       ("prompt", "prompt_v3.txt  sha 9e41b07"), ("examples", "5, fixed, chosen on dev"),
       ("schema", "Coding: 7 labels"), ("decoding", "temperature 0 (greedy)"), ("seed", "0"),
       ("output", '{"label": "welfare"}')]
RERUN = [("date", "2027-11-23")] + LOG[1:]

CW, CH = 2500, 1480
YT = 330                                       # first row of the top band
RH = 64
XC1, XC2 = 60, 1440                            # the two log cards
CARD_W, KEY_W = 960, 220
YC0 = 640                                      # card top
LH = 54                                        # card line height


def tick(c, x, y, col=SAGE, s=18):
    c.ax.plot([x - s, x - s * 0.3, x + s], [y, y + s * 0.7, y - s * 0.8], color=col, lw=5, zorder=8,
              solid_capstyle="round", solid_joinstyle="round")


def runs(c, x0, title, sub, outs, hot):
    txt(c, x0, YT - 95, title, fs=25, ha="left", fam=BF)
    txt(c, x0, YT - 52, sub, fs=21, ha="left", color=MUTED)
    for k, o in enumerate(outs):
        y = YT + k * RH
        txt(c, x0, y, f"run {k + 1}", fs=22, ha="left", color=MUTED)
        w = 30 + 24 * len(o)
        col = INK if o == "welfare" else TERRA
        rbox(c, x0 + 125, y - 25, w, 50, ec=OCHRE, fc=tint(OCHRE, 0.15), lw=2.4, r=10)
        txt(c, x0 + 125 + w / 2, y, o, fs=22, fam=TT, color=col)


def card(c, x0, title, rows, on=True):
    h = 80 + LH * len(rows)
    rbox(c, x0, YC0, CARD_W, h, ec=INK if on else "#9a9a9a", fc="#fbfbfb", lw=2.8, r=14)
    txt(c, x0 + 24, YC0 + 42, title, fs=24, ha="left", fam=BF)
    for k, (key, val) in enumerate(rows):
        y = YC0 + 100 + k * LH
        txt(c, x0 + 24, y, key, fs=22, ha="left", color=MUTED)
        txt(c, x0 + 24 + KEY_W, y, val, fs=22, ha="left", fam=TT)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 62, "decode greedily, log everything", fs=32, ha="left")
    txt(c, 40, 118, "the same call, three times:  " + SENT, fs=22, ha="left", color=MUTED)

    # top band: the distribution, then sampled against greedy runs
    txt(c, 60, YT - 95, "the model's probabilities", fs=25, ha="left", fam=BF)
    txt(c, 60, YT - 52, "at the label position", fs=21, ha="left", color=MUTED)
    hbars(c, 100, YT, LABELS, P, L=330, rh=RH, bh=36, hot=0, fs=22, vfs=21, label_w=150, lab_fam=TT)
    runs(c, 790, "temperature 1: sample", "the runs disagree", DRAWS, False)
    runs(c, 1640, "temperature 0: greedy", "always the top label", GREEDY, True)
    tick(c, 1640 + 125 + 30 + 24 * 7 + 50, YT + RH)
    txt(c, 1640 + 125 + 30 + 24 * 7 + 85, YT + RH, "agree", fs=22, ha="left", color=SAGE)
    txt(c, 1640, YT + 3 * RH + 4, "still check that repeated runs agree", fs=21, ha="left", color=MUTED)

    if f >= 2:
        card(c, XC1, "run log, every call", LOG)
    if f >= 3:
        card(c, XC2, "re-run a year later", RERUN)
        xm = (XC1 + CARD_W + XC2) / 2
        for k, ((_, a), (_, b)) in enumerate(zip(LOG, RERUN)):
            y = YC0 + 100 + k * LH
            if k == 0:
                txt(c, xm, y, "new", fs=21, color=MUTED)
            elif a == b:
                tick(c, xm, y)
        txt(c, XC1, YC0 + 80 + LH * len(LOG) + 70, "every field the same: so compare the raw outputs, item by item",
            fs=24, ha="left")
    progress(c, f - 1, ["sample or greedy", "log the run", "re-run, compare"], CW, CH, w=520, fs=21, y=CH - 105)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], 2800, hold=5000)
    print("P", P.round(2), "| seed", SEED, DRAWS)
