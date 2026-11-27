"""d2-s5-lm-beyond-window: what happens beyond the context window (toy: T = 6, the 14-token stream of
d2-s5-lm-corpus-windows). One canvas, nothing moves:
  -1  training, non-overlapping windows: nothing crosses the cut between window 1 and window 2
  -2  overlapping windows (stride 3): the cut is covered, every token is read in a window of its own
  -3  generation: the context is the last T tokens; older tokens fall out of reach, the next token is ???
Figure holds the diagram and its labels only."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2_s5_lm_common import Canvas, OUT, INK, MUTED, DARK, LIGHT, BLUE, tint, STREAM, T, CW, BW, xc, token_box, window, W, arr

NAME = "d2-s5-lm-beyond-window"
CH = 560
Y_S = 150


def draw(k):
    c = Canvas(CW, CH)
    n = len(STREAM) if k < 3 else 9                       # generation: only 9 tokens exist so far
    for i in range(n):
        out = k == 3 and i < n - T
        token_box(c, i, Y_S, ec=LIGHT if out else INK, color="#a0a0a0" if out else INK, ls=(0, (4, 3)) if out else "-")
    if k == 1:
        cx0 = window(c, 0, T - 1, Y_S, fc=tint(BLUE, 0.10))
        cx1 = window(c, T, 2 * T - 1, Y_S, fc=tint(BLUE, 0.10))
        c.text(cx0, Y_S - 100, W("window 1"), fs=27, color=BLUE)
        c.text(cx1, Y_S - 100, W("window 2"), fs=27, color=BLUE)
        xm = (xc(T - 1) + xc(T)) / 2
        arr(c, (xc(T - 1) - 20, Y_S + 100), (xc(T) + 20, Y_S + 100), color="#9a9a9a", lw=3.2, head=22, rad=0.0)
        c.text(xm, Y_S + 100, r"$\times$", fs=46, color=DARK, z=8)
    if k == 2:
        for j, s in enumerate((0, 3, 6)):
            y = Y_S + 125 + j * 115
            window(c, s, s + T - 1, y, h=100, lw=4.2, fc=tint(BLUE, 0.10))
            for i in range(s, s + T):
                token_box(c, i, y)
            c.text(xc(s) - BW / 2 - 18, y, rf"${j + 1}$", fs=27, color=BLUE, ha="right")
    if k == 3:
        window(c, n - T, n - 1, Y_S, fc=tint(BLUE, 0.10))
        token_box(c, n, Y_S, word="???", ec=DARK, ls=(0, (4, 3)))
        arr(c, (xc(n - 1) + 60, Y_S + 78), (xc(n) - 30, Y_S + 60), color="#9a9a9a", lw=3.2, head=22)
        c.text(xc((n - T) // 2 + 1), Y_S + 95, W("out of reach"), fs=26, color=MUTED)
        c.text(xc(n - 1) - 2.5 * (BW + 12), Y_S - 100, rf"$\mathrm{{context}}\ (T = {T})$", fs=27, color=BLUE)
    return c


if __name__ == "__main__":
    for k in (1, 2, 3):
        draw(k).save(f"{NAME}-{k}", OUT)
    draw(3).save(NAME, OUT)
