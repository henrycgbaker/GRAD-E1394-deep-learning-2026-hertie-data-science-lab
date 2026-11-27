"""v2 of d2-s5-lstm-gate-intuition.py (S6 doc notes, rev 12631): the same picture built in four frames, so each row
shows its forward pass first and its backward pass (the gradient strip, below it) on the next click.
   1   plain RNN, forward pass only
   2   + its gradient strip: 1, 0.6, 0.36, 0.22, 0.13
   3   + gated (LSTM), forward pass only
   4   + its gradient strip: 1, 0.97, 0.94, 0.91, 0.89 (= the original's frame 2)
One canvas for all frames (2000 x 1180, as the original). Writes d2-s5-lstm-gate-intuition-v2-1..4.png, the .gif,
and d2-s5-lstm-gate-intuition-v2-tight-1..4.png: the four frames cut to the union of their ink (white margin 24 px,
as d2-s5-crops.py does for the original), so they click through in place.
The frame function is copied from d2-s5-lstm-gate-intuition.py (that script builds its frames at import), then
split into stages; layout, colours and numbers unchanged."""
import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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


def frame(stage):
    """stage 1: plain forward; 2: + plain backward; 3: + gated forward; 4: + gated backward."""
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
    if stage >= 2:
        strip(c, XS[::-1] + [X0], GP, YB1, rf"$\times {PLAIN:g}$")
        c.text(XEND, YB1, r"$\dfrac{\partial h_4}{\partial h_t}$", fs=24, ha="center")

    if stage >= 3:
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
        if stage >= 4:
            strip(c, cx[::-1], GK, YB2, rf"$\times {KEEP:g}$")
            c.text(XEND, YB2, r"$\dfrac{\partial c_4}{\partial c_t}$", fs=24, ha="center")
    return c


stems = [f"d2-s5-lstm-gate-intuition-v2-{k}" for k in range(1, 5)]
for k, stem in enumerate(stems, 1):
    frame(k).save(stem, OUT)

ims = [Image.open(os.path.join(OUT, s + ".png")).convert("RGB") for s in stems]
small = [im.resize((1500, round(1500 * im.height / im.width)), Image.LANCZOS) for im in ims]
small[0].save(os.path.join(OUT, "d2-s5-lstm-gate-intuition-v2.gif"), save_all=True, append_images=small[1:],
              duration=[2000, 2000, 2000, 5000], loop=0, optimize=True)

# tight crops: the union of the four frames' ink, so the frames stay aligned
_spec = importlib.util.spec_from_file_location("d2_s5_crops", os.path.join(OUT, "d2-s5-crops.py"))
crops = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crops)
crops.tight(stems, lambda s: s.replace("intuition-v2-", "intuition-v2-tight-"))
print("wrote 4 frames, gif and tight crops")
