"""d2-s7-cut-three-ways: three ways to cut "the bundestag overturned the ban" into tokens, and what each costs:
the vocabulary size V it needs (log scale) and the sequence length n it produces.
  words       the | [UNK] | overturned | the | ban          n = 5   V: every word form, ~10^6, and still misses
                                                                    new words (bundestag -> [UNK])
  characters  t h e _ b u n d e s t a g _ ...                n = 32  V ~ 100 (letters, digits, punctuation)
  subwords    the | bun | ##des | ##tag | overturned | the | ban    n = 7   V = 30,522 (BERT's WordPiece)
Frames add one row each (-1 words, -2 + characters, -3 + subwords); earlier rows stay, so the trade-off reads
down the column: V shrinks from words to characters while n grows; subwords sit in between on both.
V for words is illustrative (order of magnitude for the word forms of a large corpus); the other numbers are exact.
Colours: chips grey; the [UNK] chip and the cost of the word row in red (Day 1's red for a problem); V bars dark,
n bars mid grey. No titles in the figure: the slide carries the words."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, W, rbox, snap, write_gif

RED = "#a8001e"
TEXT = "the bundestag overturned the ban"
ROWS = [("words", ["the", "[UNK]", "overturned", "the", "ban"], 1e6, r"$\sim 10^6$"),
        ("characters", [ch if ch != " " else "␣" for ch in TEXT], 100, r"$\sim 100$"),
        ("subwords", ["the", "bun", "##des", "##tag", "overturned", "the", "ban"], 30522, r"$30{,}522$")]
CW, CH = 2600, 860
YS = [190, 440, 690]
XC0, XC1 = 330, 1640                                   # chip area
XB0, XB1 = 1800, 2380                                  # bar area
NMAX = 35


def chips(c, toks, y):
    if len(toks) > 12:                                 # characters: small square chips
        w, gap = 36, 4
        x = XC0
        for t in toks:
            rbox(c, x + w / 2, y, w, 54, None, ec="#9a9a9a", fc="#f1f1f1", lw=1.6, r=5)
            c.text(x + w / 2, y, rf"$\mathtt{{{t}}}$" if t != "␣" else r"$\_$", fs=20, color=INK)
            x += w + gap
        return
    x = XC0
    for t in toks:
        lab = (r"\#\#\mathit{" + t[2:] + "}") if t.startswith("##") else (r"\mathit{" + t + "}")
        w = 40 + 21 * len(t) + (26 if t.startswith("##") else 0)
        unk = t == "[UNK]"
        rbox(c, x + w / 2, y, w, 62, None, ec=RED if unk else "#9a9a9a", fc="#fbebeb" if unk else "#f1f1f1",
             lw=2.6 if unk else 2, r=8)
        c.text(x + w / 2, y, f"${lab}$" if not unk else W("[UNK]"), fs=25, color=RED if unk else INK)
        x += w + 12


def bars(c, V, vlab, n, y, red=False):
    lv = (np.log10(V) - 1) / (6 - 1)                    # log scale, 10 .. 10^6
    c.ax.add_patch(Rectangle((XB0, y - 46), (XB1 - XB0) * lv, 34, fc=RED if red else "#4a4a4a", ec="none", zorder=3))
    c.text(XB0 - 20, y - 29, r"$V$", fs=26, ha="right")
    c.text(XB0 + (XB1 - XB0) * lv + 14, y - 29, vlab, fs=24, ha="left", color=RED if red else INK)
    c.ax.add_patch(Rectangle((XB0, y + 12), (XB1 - XB0) * n / NMAX, 34, fc="#a8a8a8", ec="none", zorder=3))
    c.text(XB0 - 20, y + 29, r"$n$", fs=26, ha="right")
    c.text(XB0 + (XB1 - XB0) * n / NMAX + 14, y + 29, rf"${n}$", fs=24, ha="left")


def draw(k):
    c = Canvas(CW, CH)
    for r, (name, toks, V, vlab) in enumerate(ROWS[:k]):
        y = YS[r]
        c.text(40, y, W(name), fs=28, ha="left")
        chips(c, toks, y)
        bars(c, V, vlab, len(toks), y, red=(r == 0))
        if r:
            c.ax.plot([30, CW - 30], [y - 125, y - 125], color="#e2e2e2", lw=2)
    return c


if __name__ == "__main__":
    name = "d2-s7-cut-three-ways"
    frames = [snap(draw(k), f"{name}-{k}") for k in (1, 2, 3)]
    draw(3).save(name, OUT)
    write_gif(frames, [2600, 2600, 5000], f"{name}.gif")
