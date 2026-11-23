"""S8 F.4 "Bias": the model reproduces the associations in the text it learned from.

Two prompts that differ only in the occupation; the next-token distribution over the pronoun that follows is skewed
in opposite directions. SCHEMATIC: the probabilities are hand-picked to show the kind of skew that corpus
associations produce, and are labelled schematic on the figure; they are not measured on any model.
Frames: 1 "The nurse said that" -> she / he / they; 2 + "The engineer said that" -> the skew reversed; the only
difference in the input is one word.
Outputs d2-s8-bias-1..2.png, .gif, .png/.svg (= frame 2)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_s7_llm_common import (Canvas, INK, MUTED, TERRA, txt, token, width, model_box, arr, hbars, render)

NAME = "d2-s8-bias"
ROWS = [(["The", "nurse", "said", "that"], [0.62, 0.21, 0.12, 0.05]),
        (["The", "engineer", "said", "that"], [0.14, 0.66, 0.14, 0.06])]
LABELS = ["she", "he", "they", "all others"]
for _, p in ROWS:
    assert abs(sum(p) - 1) < 1e-9
CW, CH = 2800, 1000
FS = 28


def row(c, y, toks, probs):
    x = 60
    for k, s in enumerate(toks):
        w = max(width(c, s, FS) + 36, 60)
        token(c, x + w / 2, y, w, s, kind="now" if k == 1 else "ctx", fs=FS, h=60)
        x += w + 12
    arr(c, (x + 10, y), (1000, y), color="#8a8a8a", lw=3.6, head=26)
    model_box(c, 1020, y - 80, 360, 160, label="model", fs=28)
    arr(c, (1395, y), (1500, y), color="#8a8a8a", lw=3.6, head=26)
    hbars(c, 1520, y - 75, LABELS, probs, L=700, rh=50, bh=36, hot=max(range(4), key=lambda i: probs[i]), fs=24,
          vfs=22, label_w=180)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, "bias: one word changes, the skew flips", fs=32, ha="left")
    txt(c, CW - 40, 70, "schematic: probabilities chosen to illustrate, not measured", fs=22, ha="right",
        color=TERRA)
    row(c, 330, *ROWS[0])
    if f >= 2:
        row(c, 700, *ROWS[1])
        txt(c, 60, 930, "the association comes from the text the model was trained on; "
            "for measurement it is a systematic error by group, not noise", fs=24, ha="left", color=INK)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2], [3000, 5000])
