"""S6 Go deeper (the historical route to attention): four steps from 2014 to 2017 on one line, each with a small
glyph in the S5/S6 grammar (recurrence terracotta, attention plum, states as circles).
Dates and papers checked against the arXiv records (first versions and the venues in their comments):
  2014  Sutskever, Vinyals & Le, "Sequence to Sequence Learning with Neural Networks" (arXiv Sep 2014, NIPS 2014);
        Cho et al. 2014 (EMNLP 2014): encoder-decoder RNNs, one fixed context c
  2015  Bahdanau, Cho & Bengio, "Neural Machine Translation by Jointly Learning to Align and Translate"
        (arXiv Sep 2014, ICLR 2015): attention added to the RNN translator, additive score;
        Luong, Pham & Manning, "Effective Approaches to Attention-based Neural Machine Translation" (EMNLP 2015):
        dot-product and multiplicative scores
  2016  Cheng, Dong & Lapata, "Long Short-Term Memory-Networks for Machine Reading" (EMNLP 2016);
        Parikh et al., "A Decomposable Attention Model for Natural Language Inference" (EMNLP 2016):
        attention within one sequence (Cheng: inside an LSTM; Parikh: no RNN at all, two sentences attending
        to each other, with optional intra-sentence attention)
  2017  Vaswani et al., "Attention Is All You Need" (arXiv Jun 2017, NeurIPS 2017): the RNN removed,
        scaled dot-product self-attention throughout
Writes d2-s6-history-timeline.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from d2_common import Canvas, OUT, TERRA, PLUM, MUTED, INK, tint
from d2_s5_attn_common import W

WD, HT = 2640, 1010
CX = [345, 995, 1645, 2295]
CWID = 610
YL = 120                       # the time line
YG = 380                       # glyph centre line
STEPS = [
    ("2014", ["one fixed context"],
     ["an encoder RNN reads", "the source into one", "vector $c$; a decoder", "writes from it"],
     ["Sutskever, Vinyals and Le", "2014; Cho et al. 2014"]),
    ("2015", ["attention added", "to the translator"],
     ["each output word looks", "back at every encoder", "state: additive score"],
     ["Bahdanau, Cho and Bengio", "(ICLR 2015); Luong et al.", "2015: dot product"]),
    ("2016", ["attention within", "one sequence"],
     ["words attend to their", "own sentence: inside", "an LSTM, or with", "no RNN at all"],
     ["Cheng, Dong and Lapata", "2016 (LSTM); Parikh et al.", "2016 (no RNN)"]),
    ("2017", ["the RNN removed"],
     ["self-attention", "throughout, scaled", "dot product"],
     ["Vaswani et al. 2017,", "Attention Is All", "You Need"]),
]


def node(c, x, y, r=17, ec=INK):
    c.ax.add_patch(Circle((x, y), r, fc="white", ec=ec, lw=3, zorder=4))


def chain(c, xs, y, col=TERRA):
    for a, b in zip(xs[:-1], xs[1:]):
        c.ax.add_patch(FancyArrowPatch((a + 18, y), (b - 20, y), arrowstyle="-|>", mutation_scale=16, lw=3, color=col,
                                       shrinkA=0, shrinkB=0, zorder=3))
    for x in xs:
        node(c, x, y)


def arc(c, p, q, lw=2.6, rad=-0.45, alpha=1.0):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=lw, color=tint(PLUM, alpha),
                                   shrinkA=0, shrinkB=0, zorder=2, connectionstyle=f"arc3,rad={rad}"))


def glyph(c, k, x):
    if k in (0, 1):
        enc = [x - 250 + 62 * i for i in range(4)]
        dec = [x + 70 + 62 * i for i in range(3)]
        chain(c, enc, YG + 40)
        chain(c, dec, YG + 40)
        if k == 0:
            c.ax.add_patch(Rectangle((x - 33, YG + 22), 44, 36, fc="#d9d9d9", ec=INK, lw=3, zorder=4))
            c.text(x - 11, YG - 12, r"$c$", fs=24)
            c.ax.add_patch(FancyArrowPatch((enc[-1] + 18, YG + 40), (x - 35, YG + 40), arrowstyle="-|>",
                                           mutation_scale=14, lw=3, color=TERRA, shrinkA=0, shrinkB=0, zorder=3))
            c.ax.add_patch(FancyArrowPatch((x + 13, YG + 40), (dec[0] - 20, YG + 40), arrowstyle="-|>",
                                           mutation_scale=14, lw=3, color=TERRA, shrinkA=0, shrinkB=0, zorder=3))
        else:
            c.ax.add_patch(FancyArrowPatch((enc[-1] + 18, YG + 40), (dec[0] - 20, YG + 40), arrowstyle="-|>",
                                           mutation_scale=14, lw=3, color=TERRA, shrinkA=0, shrinkB=0, zorder=3))
            for i, e in enumerate(enc):
                arc(c, (e, YG + 22), (dec[1], YG + 20), lw=1.6 + 1.6 * (i == 2), rad=-0.35,
                    alpha=1.0 if i == 2 else 0.45)
        c.text((enc[0] + enc[-1]) / 2, YG + 90, W("encoder"), fs=20, color=MUTED)
        c.text((dec[0] + dec[-1]) / 2, YG + 90, W("decoder"), fs=20, color=MUTED)
    elif k == 2:
        xs = [x - 200 + 80 * i for i in range(6)]
        chain(c, xs, YG + 40)
        for i in range(4):
            arc(c, (xs[i], YG + 22), (xs[4], YG + 20), lw=1.6 + 1.6 * (i == 1), rad=-0.5, alpha=1.0 if i == 1 else 0.45)
        c.text(x, YG + 90, W("one sequence, in an LSTM"), fs=20, color=MUTED)
    else:
        xs = [x - 200 + 80 * i for i in range(6)]
        for i in range(6):
            for j in range(6):
                if i != j and abs(i - j) <= 5:
                    pass
        for j in (1, 4):
            for i in range(6):
                if i != j:
                    arc(c, (xs[i], YG + 22), (xs[j], YG + 20), lw=1.8, rad=-0.45 if i < j else 0.45, alpha=0.5)
        for xx in xs:
            node(c, xx, YG + 40)
        c.text(x, YG + 90, W("no recurrence: attention only"), fs=20, color=MUTED)


def draw():
    c = Canvas(WD, HT)
    c.ax.add_patch(FancyArrowPatch((40, YL), (WD - 30, YL), arrowstyle="-|>", mutation_scale=26, lw=3.4,
                                   color="#9a9a9a", shrinkA=0, shrinkB=0, zorder=1))
    for k, (x, (yr, head, body, cite)) in enumerate(zip(CX, STEPS)):
        c.ax.add_patch(FancyBboxPatch((x - CWID / 2, YL + 70), CWID, HT - YL - 110,
                                      boxstyle="round,pad=0,rounding_size=18", fc="#fafafa",
                                      ec=PLUM if k == 3 else "#d6d6d6", lw=3 if k == 3 else 2, zorder=0))
        c.ax.add_patch(Circle((x, YL), 14, fc=PLUM if k == 3 else "white", ec=INK, lw=3, zorder=3))
        c.text(x, YL - 50, rf"$\mathbf{{{yr}}}$", fs=32)
        for i, h in enumerate(head):
            c.text(x, YL + 112 + 50 * i, W(h), fs=28, color=PLUM if k else TERRA)
        glyph(c, k, x)
        for i, line in enumerate(body):
            parts = line.split("$")
            s = "".join((W(p) if p.strip() else "") if j % 2 == 0 else f"$\\ {p}$" for j, p in enumerate(parts))
            c.text(x, 560 + 52 * i, s, fs=25)
        for i, line in enumerate(cite):
            c.text(x, 800 + 46 * i, W(line), fs=22, color=MUTED)
    return c


if __name__ == "__main__":
    draw().save("d2-s6-history-timeline", OUT)
    print("history timeline written")
