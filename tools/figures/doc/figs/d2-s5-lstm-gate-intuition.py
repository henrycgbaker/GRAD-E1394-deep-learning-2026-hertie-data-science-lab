"""S5: the one idea behind gating, not a full LSTM diagram (those are d2-s5-lstm-cell / gru-cell).
Top: a plain RNN rewrites the whole state every step (through W_hh and tanh), so going back one step multiplies the
gradient by a factor (0.6, as in d2-s5-bptt): 1, 0.6, 0.36, 0.22, 0.13 after 4 steps.
Bottom: a gated cell carries its state c along a straight conveyor belt. Each step only multiplies it by a keep
gate f (x, the sage node f: a number between 0 and 1 per entry) and adds new content (+), so going back one step multiplies the gradient by f alone: with f = 0.97,
1, 0.97, 0.94, 0.91, 0.89. The same idea as the residual connection of Day 1 (s3-residual-block): an additive path.
Frames: d2-s5-lstm-gate-intuition-1.png (top only), -2.png (both); .gif plays them; .png = frame 2.
Colours: recurrence / carried state terracotta, gate sage, write path grey, activations red."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import os
import numpy as np
from PIL import Image
from matplotlib.patches import Circle
from d2_common import Canvas, OUT, ACT, TERRA, SAGE, MUTED, ARROW, INK, tint

STEPS = 4
PLAIN, KEEP = 0.6, 0.97
GP = PLAIN ** np.arange(STEPS + 1)            # gradient reaching h_4, h_3, ..., h_0
GK = KEEP ** np.arange(STEPS + 1)             # ... reaching c_4, ..., c_0
X0, XS, XEND = 110, [420, 800, 1180, 1560], 1880
R, RS, RG, RB = 54, 32, 38, 46
Y1, YB1 = 250, 430                            # plain RNN row and its gradient strip
Y2, YG, YB2 = 900, 730, 1080                  # belt, gates above it, gradient strip


def strip(c, xs, g, y, factor_label):
    """Gradient strip read right to left: xs[i] carries g[i] (i = 0 is the last state)."""
    for i in range(len(xs)):
        if i:
            ink = tint(TERRA, 0.22 + 0.78 * g[i])
            c.arrow((xs[i - 1], y), (xs[i], y), RB, RB, color=ink, lw=1.6 + 9 * g[i], head=16 + 18 * g[i])
            c.text((xs[i] + xs[i - 1]) / 2, y - 40, factor_label, fs=22, color=MUTED)
        ink = tint(TERRA, 0.22 + 0.78 * g[i])
        c.ax.add_patch(Circle((xs[i], y), RB, fc=tint(TERRA, 0.08 + 0.5 * g[i]), ec=ink, lw=2 + 3 * g[i], zorder=3))
        c.text(xs[i], y, f"${round(g[i], 2):g}$", fs=21, color=INK)


def frame(both):
    c = Canvas(2000, 1180)
    # ---- plain RNN: every step goes through W_hh and tanh
    c.text(40, 70, r"$\mathrm{plain\ RNN}$", fs=28, ha="left")
    c.text(470, 70, r"$\mathrm{rewrites\ the\ state\ every\ step}$", fs=24, color=MUTED, ha="left")
    c.node((X0, Y1), 44, label=r"$h_0$", fs=26, lw=4)
    prev, rp = X0, 44
    for t, x in enumerate(XS):
        c.arrow((prev, Y1), (x, Y1), rp, R, color=TERRA, lw=5.0, head=30)
        c.text((prev + x) / 2, Y1 - 44, r"$\times W_{hh}$", fs=24, color=TERRA)
        prev, rp = x, R
    for t, x in enumerate(XS):
        c.node((x, Y1), R, icon="sigmoid", icon_color=ACT)
        c.text(x + 80, Y1 + 62, rf"$h_{{{t + 1}}}$", fs=24)
    strip(c, XS[::-1] + [X0], GP, YB1, rf"$\times {PLAIN:g}$")
    c.text(XEND, YB1, r"$\dfrac{\partial h_4}{\partial h_t}$", fs=24, ha="center")

    if both:
        # ---- gated: the state rides a straight belt; a gate decides keep, a unit writes new content
        c.text(40, Y2 - 330, r"$\mathrm{gated\ (LSTM)}$", fs=28, ha="left")
        c.text(470, Y2 - 330, r"$\mathrm{keeps\ the\ state,\ adds\ to\ it}$", fs=24, color=MUTED, ha="left")
        cx = [X0] + list(XS)                   # c_0 .. c_4 sit under h_0 .. h_4: the same spacing as the plain RNN
        c.node((X0, Y2), 44, label=r"$c_0$", fs=26, lw=4)
        c.arrow((X0, Y2), (XEND, Y2), 44, 0, color=TERRA, lw=9.0, head=40)   # one straight belt; nodes sit on it
        for t, x in enumerate(XS):
            gx, wx = x - 200, x - 70             # keep and write just before c_t
            c.node((gx, Y2), RS, label=r"$\times$", fs=28, lw=4)
            c.node((wx, Y2), RS, label=r"$+$", fs=28, lw=4)
            c.node((gx, YG), RG, label=r"$f$", fs=28, lw=4, ec=SAGE, label_color=SAGE)
            c.node((wx, YG), RG, icon="sigmoid", icon_color=ACT, lw=4)
            c.arrow((gx, YG), (gx, Y2), RG, RS, color=SAGE, lw=4.2, head=24)
            c.arrow((wx, YG), (wx, Y2), RG, RS, color=ARROW, lw=4.2, head=24)
            if t == 0:
                c.text(gx - 52, (YG + Y2) / 2, r"$\mathrm{keep}$", fs=22, color=SAGE, ha="right")
                c.text(wx + 52, (YG + Y2) / 2, r"$\mathrm{write}$", fs=22, color=MUTED, ha="left")
            c.text(cx[t + 1], Y2 + 50, rf"$c_{{{t + 1}}}$", fs=24)
        strip(c, cx[::-1], GK, YB2, rf"$\times {KEEP:g}$")
        c.text(XEND, YB2, r"$\dfrac{\partial c_4}{\partial c_t}$", fs=24, ha="center")
    return c


stems = []
for f, both in enumerate((False, True), 1):
    stems.append(f"d2-s5-lstm-gate-intuition-{f}")
    frame(both).save(stems[-1], OUT)
frame(True).save("d2-s5-lstm-gate-intuition", OUT)
ims = [Image.open(os.path.join(OUT, s + ".png")).convert("RGB") for s in stems]
ims = [im.resize((1500, round(1500 * im.height / im.width)), Image.LANCZOS) for im in ims]
ims[0].save(os.path.join(OUT, "d2-s5-lstm-gate-intuition.gif"), save_all=True, append_images=ims[1:],
            duration=[2500, 5000], loop=0, optimize=True)
