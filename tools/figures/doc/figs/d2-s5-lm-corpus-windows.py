"""d2-s5-lm-corpus-windows: a corpus cut into training sequences and a batch (toy: 14 tokens, context T = 6).
Three documents joined into one token stream by <eos>. One canvas, nothing moves:
  -1  the stream
  -2  cut into windows of T = 6 tokens, each window its own colour (ochre, teal), kept in the batch rows, the last 2 tokens left over (dashed)
  -3  the windows stacked as the rows of a batch (N, T) = (2, 6)
Figure holds the diagram and its labels only."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_s5_lm_common import *  # noqa: F401,F403
from d2_s5_lm_common import Canvas, OUT, INK, MUTED, DARK, LIGHT, BLUE, tint, STREAM, T, CW, BW, xc, token_box, window, W, arr

from d2_s6_common import OCHRE

NAME = "d2-s5-lm-corpus-windows"
TEAL = "#5f9c92"
WINS = [OCHRE, TEAL]                                 # one colour per window, the same in the stream and the batch
CH = 800
Y_S, Y_B1, Y_B2 = 150, 440, 630
N_WIN = len(STREAM) // T


def draw(k):
    c = Canvas(CW, CH)
    for i in range(len(STREAM)):
        left = i >= N_WIN * T
        token_box(c, i, Y_S, ec=LIGHT if (k >= 2 and left) else INK, color="#a0a0a0" if (k >= 2 and left) else INK,
                  ls=(0, (4, 3)) if (k >= 2 and left) else "-")
    if k >= 2:
        for w in range(N_WIN):
            cx = window(c, w * T, w * T + T - 1, Y_S, ec=WINS[w], fc=tint(WINS[w], 0.12))
            c.text(cx, Y_S - 100, rf"$\mathrm{{window}}\ {w + 1}$", fs=27, color=WINS[w])
        c.text(xc(N_WIN * T) + (BW + 10) / 2, Y_S + 95, W("left over"), fs=26, color=MUTED)
    if k >= 3:
        for w in range(N_WIN):
            y = Y_B1 + w * (Y_B2 - Y_B1)
            window(c, 0, T - 1, y, h=124, ec=WINS[w], fc=tint(WINS[w], 0.12))
            for t in range(T):
                token_box(c, t, y, word=STREAM[w * T + t])
            c.text(xc(T - 1) + BW / 2 + 40, y, rf"$\mathrm{{window}}\ {w + 1}$", fs=27, color=WINS[w], ha="left")
        c.text(xc(T - 1) + BW / 2 + 330, (Y_B1 + Y_B2) / 2, r"$(N,\,T) = (2,\,6)$", fs=32, color=DARK, ha="left")
    return c


if __name__ == "__main__":
    for k in (1, 2, 3):
        draw(k).save(f"{NAME}-{k}", OUT)
    draw(3).save(NAME, OUT)
