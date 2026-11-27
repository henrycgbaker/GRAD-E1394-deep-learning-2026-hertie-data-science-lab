"""S5 limits (Henry, 2026-11-26): one fixed context. The decoder of d2-s5-seq2seq-run (same states, same c, same
words) gets the same c however it is fed:
   1  only as its first state, s_0 = c (c -> the chain)
   2  or, in addition, at every step (a copy of c beside each input: [y_{t-1}, c]; Cho et al. 2014): still one fixed c, the same for every word
No text inside beyond names; the point is the slide's. Writes d2-s5-static-context-1..2.png, .gif, .png (= frame 2).
Colours as in d2-s5-seq2seq-run: input blue, recurrence terracotta, output ochre, c greyscale (data) and its
arrows dark grey."""
import importlib.util
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import FancyArrowPatch
from d2_common import Canvas, OUT, BLUE, TERRA, OCHRE, INK, MUTED

spec = importlib.util.spec_from_file_location("s2s", os.path.join(HERE, "d2-s5-seq2seq-run.py"))
s2s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2s)                    # only computes; drawing runs under __main__
strip, arr, tok, C, S_, TGT, SC = s2s.strip, s2s.arr, s2s.tok, s2s.C, s2s.S_, s2s.TGT, s2s.SC

NAME = "d2-s5-static-context"
W_, H_ = 2300, 820
N = 6                                           # decoder steps shown: <bos> .. Verbot -> das .. auf
XC, YS = 190, 420
XS = [520 + 290 * k for k in range(N)]
Y_IN, Y_OUT = 640, 205
DARK = "#4a4a4a"
INS = ["<bos>"] + TGT[:N - 1]


def frame(k):
    c = Canvas(W_, H_)
    c.fig.canvas.draw()
    strip(c, XC, YS, C, S=SC * 1.25, numbers=False)
    c.text(XC, YS - 62, r"$c$", fs=30, color=INK)
    prev = XC + 2 * SC * 1.25
    for t in range(N):
        x = XS[t]
        arr(c, (prev + 6, YS), (x - 2 * SC - 6, YS), DARK if t == 0 else TERRA)
        strip(c, x, YS, S_[t + 1])
        c.text(x - 2 * SC + 2, YS - 46, rf"$s_{t + 1}$", fs=24, ha="left", color=INK)
        c.text(x, Y_IN, tok(INS[t]), fs=24, color=INK)
        arr(c, (x, Y_IN - 30), (x, YS + SC / 2 + 6), BLUE)
        arr(c, (x, YS - SC / 2 - 6), (x, Y_OUT + 30), OCHRE)
        c.text(x, Y_OUT, tok(TGT[t]), fs=24, color=INK)
        prev = x + 2 * SC
    c.text((XC + XS[0]) / 2 - 20, YS - 40, r"$s_0 = c$", fs=22, color=MUTED)
    if k == 2:                                  # a copy of the same c joins every step's input, [y_{t-1}, c]
        for t in range(N):
            x = XS[t] + 92
            strip(c, x, Y_IN - 105, C, S=SC * 0.6)
            c.text(x + 52, Y_IN - 105, r"$c$", fs=20, color=DARK, ha="left")
            arr(c, (x - 20, Y_IN - 105 - SC * 0.3 - 4), (XS[t] + 2 * SC - 14, YS + SC / 2 + 6), DARK, lw=2.6, head=18)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = []
    for k in (1, 2):
        cv = frame(k)
        cv.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(cv))
    frame(2).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2600, 4200], loop=0, optimize=True)
    print("ok")
