"""S5: the path-length argument on an encoder-decoder, matching the sentence "information from source word 3 reached
output word 10 only by passing through the rest of the encoder and then through the decoder; with attention it is
one step".  The running example is too short for an output word 10, so the lengths are schematic (6 source words,
10 output words), and the figure says so.
d2-s5-path-length-encdec-1..5.png (+ .gif, which also plays every single hop; d2-s5-path-length-encdec.png = frame 5):
   1   encoder states h_1..h_6 (top), decoder states s_1..s_10 (bottom), the recurrent chains in grey;
       source word 3 and output word 10 marked
   2   through the rest of the encoder: h_3 -> h_4 -> h_5 -> h_6, 3 hops
   3   the context c (the last encoder state) starts the decoder: -> s_1, 4 hops
   4   through the decoder: s_1 -> ... -> s_10, 13 hops in all
   5   with attention: one cross-attention edge h_3 -> s_10, 1 hop (the recurrent path stays, faded)
Every hop is one step of the recurrence (one tanh through W_hh); the number above a state is the hops taken to reach it.
Colours: recurrence terracotta (W_hh), attention plum, states black outlines; data grey."""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from d2_common import Canvas, OUT, TERRA, PLUM, MUTED, EDGE, INK, tint

NE, ND, SRC, DST = 6, 10, 3, 10
WD, HT = 2000, 1100
DXN = 162
X0 = 330
XE = [X0 + DXN * i for i in range(NE)]
XD = [X0 + DXN * i for i in range(ND)]
YE, YD = 330, 900
R = 50
YC = 615                                   # the context's route between the rows
XC = XE[-1] + 190                          # where it turns down
GH = "#d0d0d0"
HOPS_E = NE - SRC                          # 3 encoder hops
HOPS = HOPS_E + 1 + (DST - 1)              # + c -> s_1 + 9 decoder hops = 13
PATH = [("e", i) for i in range(SRC + 1, NE + 1)] + [("d", j) for j in range(1, DST + 1)]   # states in hop order


def title(c, x, y, s, tail="", tail_color=INK, fs=30):
    c.text(x, y, s, fs=fs, color=INK, ha="left")
    if tail:
        c.text(x + 420, y, tail, fs=fs, color=tail_color, ha="left")


def W(s):
    s = s.replace(" ", r"\ ").replace(",", "{,}").replace("-", r"}\text{-}\mathrm{")
    return rf"$\mathrm{{{s}}}$"


def frame(hops, attn=False):
    c = Canvas(WD, HT)
    fade = attn                                     # the recurrent path fades once attention arrives
    reached = set(PATH[:hops])
    rc = tint(TERRA, 0.4) if fade else TERRA

    def on(p):
        return p in reached

    title(c, 40, 62, W("recurrence"), (W(f"{hops} hop" + ("s" if hops != 1 else ""))) if hops else "",
          tint(TERRA, 0.55) if fade else TERRA)
    if attn:
        title(c, 40, 120, W("with attention"), W("1 hop"), PLUM)
    c.text(WD - 40, 62, W("schematic lengths: 6 source words, 10 output words"), fs=23, color=MUTED, ha="right")

    # chains
    for i in range(NE - 1):
        hot = on(("e", i + 2))
        c.arrow((XE[i], YE), (XE[i + 1], YE), R, R, color=rc if hot else GH, lw=6 if hot else 3.4,
                head=30 if hot else 22)
    for j in range(ND - 1):
        hot = on(("d", j + 2))
        c.arrow((XD[j], YD), (XD[j + 1], YD), R, R, color=rc if hot else GH, lw=6 if hot else 3.4,
                head=30 if hot else 22)
    # the context: h_6 -> c -> s_1
    hot = on(("d", 1))
    col, lw = (rc, 6) if hot else (GH, 3.4)
    pts = [(XE[-1] + R, YE), (XC, YE), (XC, YC), (XD[0], YC)]
    for p, q in zip(pts[:-1], pts[1:]):
        c.ax.plot([p[0], q[0]], [p[1], q[1]], color=col, lw=lw, zorder=1, solid_capstyle="round")
    c.arrow((XD[0], YC), (XD[0], YD), 0, R, color=col, lw=lw, head=30 if hot else 22)
    cx = XD[0] + 330
    c.ax.add_patch(FancyBboxPatch((cx - 48, YC - 34), 96, 68, boxstyle="round,pad=0,rounding_size=14",
                                  fc="white", ec=INK if hot and not fade else "#9a9a9a", lw=3.4, zorder=4))
    c.text(cx, YC, r"$c$", fs=32, z=6)
    c.text(cx, YC + 66, W("context = last encoder state"), fs=23, color=MUTED)

    # attention edge
    if attn:
        # leaves h_3 below "source word 3"'s end and drops onto s_10 through the gap between hop numbers 12 and 13
        # (angles and bend found by a clearance search over the labels, numbers and nodes)
        ts, te = np.radians(60), np.radians(75)
        a = (XE[SRC - 1] + R * np.cos(ts), YE + R * np.sin(ts))
        b = (XD[DST - 1] - (R + 8) * np.cos(te), YD - (R + 8) * np.sin(te))
        c.ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=38, lw=7, color=PLUM, shrinkA=0,
                                       shrinkB=0, zorder=5, joinstyle="miter", connectionstyle="arc3,rad=-0.1"))
        c.text(1365, 505, W("cross-attention"), fs=27, color=PLUM, ha="left")

    # states
    for i, x in enumerate(XE):
        p = i + 1
        c.node((x, YE), R, label=rf"$h_{{{p}}}$", fs=28, ec=EDGE,
               fc=tint("#9a9a9a", 0.25) if p == SRC else "white")
    for j, x in enumerate(XD):
        p = j + 1
        c.node((x, YD), R, label=rf"$s_{{{p}}}$" if p < 10 else r"$s_{10}$", fs=28, ec=EDGE,
               fc=tint("#9a9a9a", 0.25) if p == DST else "white")
    c.text(XE[SRC - 1] + 15, YE + R + 45, W("source word 3"), fs=26, ha="right")
    c.text(XD[DST - 1] + 40, YD + R + 45, W("output word 10"), fs=26, ha="right")
    c.text(40, YE, W("encoder"), fs=29, ha="left")
    c.text(40, YD, W("decoder"), fs=29, ha="left")
    c.text(XE[SRC - 1], YE - R - 34, r"$0$", fs=24, color=rc)
    for k, (row, i) in enumerate(PATH[:hops], 1):  # hops taken to reach each state on the path
        x, y = (XE[i - 1], YE) if row == "e" else (XD[i - 1], YD)
        last = k == HOPS
        dx = -48 if (row, i) == ("d", 1) else (24 if last else 0)   # s_1: beside the context arrow; 13: clear of the arc
        c.text(x + dx, y - R - 34, rf"${k}$", fs=28 if last else 24, color=rc)
    return c


if __name__ == "__main__":
    name = "d2-s5-path-length-encdec"
    stills = [(0, False), (HOPS_E, False), (HOPS_E + 1, False), (HOPS, False), (HOPS, True)]
    for k, (h, a) in enumerate(stills, 1):
        frame(h, a).save(f"{name}-{k}", OUT)
    frame(HOPS, True).save(name, OUT)
    # GIF: every hop, holding on the three stills of the recurrent path and on the attention frame
    seq = [(h, False) for h in range(HOPS + 1)] + [(HOPS, True)]
    durs = [1500 if h in (0, HOPS_E, HOPS_E + 1) else 450 for h in range(HOPS + 1)] + [4500]
    durs[HOPS] = 2200
    ims = []
    for h, a in seq:
        c = frame(h, a)
        buf = io.BytesIO()
        c.fig.savefig(buf, format="png", dpi=90, facecolor="white")
        plt.close(c.fig)
        buf.seek(0)
        ims.append(Image.open(buf).convert("RGB"))
    q = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in ims]
    q[0].save(os.path.join(OUT, f"{name}.gif"), save_all=True, append_images=q[1:], duration=durs, loop=0,
              optimize=True)
    print(name, len(stills), "stills,", len(seq), "GIF frames, hops", HOPS)
