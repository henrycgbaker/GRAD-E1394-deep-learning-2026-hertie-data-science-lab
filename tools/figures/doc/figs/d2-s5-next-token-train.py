"""S5 D2: next-token training on one chain, in English. The layout and style of the TRAINING row of
d2-s5-teacher-forcing, without the encoder: one RNN, h_0 = 0, no context vector.

Inputs  <bos> the court overturned the ban   (6 steps)
Targets the court overturned the ban <eos>   (the inputs shifted by one: the text is its own label)
At every step the model gives a distribution p_t over a toy vocabulary of 8 words; the loss is -log p_t(y_t),
and L is the mean over the 6 steps. All 6 steps run in one forward pass, because every input is known.

Frames (one canvas, nothing moves):
  1  the inputs
  2  + the targets, with the shift-by-one arrows
  3  + the RNN chain and a prediction p_t at every step, with p_t(y_t) (the dark bar = the target)
  4  + the loss per step and the mean
Numbers: the p_t rows are hand-specified (each sums to 1). Step 2 and step 5 both read 'the', but their p_t differ:
the state carries what came before ('court' is already taken by step 5). The states are computed by a small
random RNN (h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h), d_x = 3, d_h = 4, seed 5); they only shade the cells.
Outputs: d2-s5-next-token-train-1.png ... -4.png, d2-s5-next-token-train.gif, d2-s5-next-token-train.png (= last)."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from PIL import Image
from d2_common import Canvas, OUT, BLUE, TERRA, OCHRE, MUTED, INK

NAME = "d2-s5-next-token-train"
INP = ["<bos>", "the", "court", "overturned", "the", "ban"]
TGT = ["the", "court", "overturned", "the", "ban", "<eos>"]
VOCAB = ["the", "a", "court", "ban", "law", "overturned", "upheld", "<eos>"]
P = np.array([
    [.46, .22, .06, .05, .07, .03, .03, .08],    # after <bos>
    [.03, .02, .41, .24, .21, .03, .03, .03],    # the -> court? ban? law?
    [.04, .02, .03, .03, .03, .38, .33, .14],    # court -> overturned or upheld
    [.55, .27, .03, .02, .04, .02, .02, .05],    # overturned -> the / a
    [.02, .02, .18, .47, .26, .02, .01, .02],    # the (second) -> ban; court is less likely now
    [.04, .02, .02, .02, .02, .03, .03, .82],    # ban -> <eos>
])
T = len(INP)
assert np.allclose(P.sum(1), 1)
assert [VOCAB[i] for i in P.argmax(1)] == TGT
PY = P[np.arange(T), [VOCAB.index(w) for w in TGT]]                  # p_t(y_t)
LOSS = -np.log(PY)
LOSS_R = np.round(LOSS, 2)
assert round(LOSS_R.mean(), 2) == round(LOSS.mean(), 2)             # the shown terms agree with the shown mean

# ---- hidden states of a small random RNN, h_0 = 0 (they only shade the state cells)
rng = np.random.default_rng(5)
DX, DH = 3, 4
E = {w: rng.normal(0, 1.0, DX) for w in dict.fromkeys(INP)}
W_xh, W_hh, b_h = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)
H0 = np.zeros(DH)
STATES, h = [], H0
for w in INP:
    h = np.tanh(E[w] @ W_xh + h @ W_hh + b_h)
    STATES.append(h)

# ---- layout (the teacher-forcing training row, one extra row for p_t(y_t))
CW, CH = 2400, 850
XS = [720 + 300 * k for k in range(T)]
XC = 470
SC = 30
R = dict(head=48, loss=135, word=220, prob=300, bars=420, s=520, inp=720)
BW, BH = 12, 90


def tok(w, bold=False):
    f = "mathbf" if bold else "mathrm"
    if w.startswith("<"):
        return rf"$\langle\{f}{{{w[1:-1]}}}\rangle$"
    return rf"$\{f}{{{w}}}$"


def shade(v):
    g = 0.94 - 0.62 * (v + 1) / 2
    return (g, g, g)


def strip(c, x, y, vals, S=SC):
    x0 = x - len(vals) * S / 2
    for j, v in enumerate(vals):
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc=shade(v), ec="#9a9a9a", lw=1.6, zorder=3))


def arr(c, p, q, color, lw=4.0, head=22, z=2, ls="-"):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter"))


def bars(c, x, ybase, p, hi):
    x0 = x - len(p) * BW / 2
    c.ax.plot([x0 - 6, x0 + len(p) * BW + 6], [ybase, ybase], color="#9a9a9a", lw=1.6, zorder=3)
    for i, v in enumerate(p):
        c.ax.add_patch(Rectangle((x0 + i * BW + 1, ybase - BH * v), BW - 2, BH * v,
                                 fc="#3a3a3a" if i == hi else "#cfcfcf", ec="none", zorder=3))


def chain(c):
    """h_0 -> h_1 ... h_T with the blue input and ochre output arrows."""
    strip(c, XC, R["s"], H0)
    c.text(XC, R["s"] - 46, r"$h_0 = 0$", fs=22)
    prev = XC
    for t, x in enumerate(XS):
        arr(c, (prev + 2 * SC + 4, R["s"]), (x - 2 * SC - 6, R["s"]), TERRA)
        strip(c, x, R["s"], STATES[t])
        c.text(x - 2 * SC - 2, R["s"] - 44, rf"$h_{t + 1}$", fs=21, ha="left")
        arr(c, (x, R["inp"] - 30), (x, R["s"] + SC / 2 + 6), BLUE)
        arr(c, (x, R["s"] - SC / 2 - 6), (x, R["bars"] + 8), OCHRE)
        prev = x


def label(c, y, s):
    c.text(40, y, s, fs=21, ha="left", color=MUTED)


def draw(k):
    """k = 1 inputs, 2 + targets and shift, 3 + predictions, 4 + losses and the mean."""
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    c.text(40, R["head"], r"$\mathbf{TRAINING}\ \ \mathrm{(next\ token):\ the\ text\ is\ its\ own\ label}$",
           fs=25, ha="left", color=INK)
    label(c, R["inp"], r"$\mathrm{input}$")
    for t, x in enumerate(XS):
        c.text(x, R["inp"], tok(INP[t]), fs=23, color=INK)
    if k >= 2:
        label(c, R["word"], r"$\mathrm{target}\ y_t$")
        for t, x in enumerate(XS):
            c.text(x, R["word"], tok(TGT[t], bold=k == 4), fs=23, color=INK)
            if t < T - 1:
                arr(c, (x + 52, R["word"] + 26), (XS[t + 1] - 52, R["inp"] - 32), "#9a9a9a", lw=2.6, head=20,
                    z=4, ls=(0, (5, 4)))
    if k == 2:
        c.text((XS[0] + XS[-1]) / 2, R["inp"] + 66,
               r"$\mathrm{shifted\ by\ one:\ the\ target\ at\ step}\ t\ \mathrm{is\ the\ input\ at\ step}\ t{+}1$",
               fs=22, color=INK)
    if k >= 3:
        chain(c)
        label(c, R["bars"] - 40, r"$\mathrm{prediction}\ p_t$")
        label(c, R["prob"], r"$p_t(y_t)$")
        for t, x in enumerate(XS):
            bars(c, x, R["bars"], P[t], VOCAB.index(TGT[t]))
            c.text(x, R["prob"], rf"${PY[t]:.2f}$", fs=21, color=INK if k == 3 else "#555555")
        if k == 3:
            c.text(CW - 40, R["head"], r"$\mathrm{all\ 6\ steps\ in\ one\ forward\ pass}$", fs=23, ha="right")
        c.text((XS[0] + XS[-1]) / 2, R["inp"] + 66,
               r"$\mathrm{bars:\ }p_t\ \mathrm{over\ a\ toy\ vocabulary\ of\ 8\ words;\ dark\ bar:\ the\ target}\ y_t$",
               fs=20, color=MUTED)
    if k >= 4:
        label(c, R["loss"], r"$\mathrm{loss}\ {-\log p_t(y_t)}$")
        for t, x in enumerate(XS):
            c.text(x, R["loss"], rf"${LOSS_R[t]:.2f}$", fs=22, color=INK)
        c.text(CW - 40, R["head"], rf"$\mathcal{{L}} = \mathrm{{mean}} = {LOSS.mean():.2f}$", fs=25, ha="right")
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    N = 4
    durs = [2200, 2800, 3000, 5000]
    frames = []
    for k in range(1, N + 1):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(N).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print("p_t(y_t)", PY, "loss terms", LOSS_R, "mean", round(LOSS.mean(), 3), "| frames", N)
