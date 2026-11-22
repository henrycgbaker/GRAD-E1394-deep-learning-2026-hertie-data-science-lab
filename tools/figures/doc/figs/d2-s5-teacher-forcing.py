"""S5: teacher forcing (training) versus free-running generation, on the same decoder.

TRAINING: the input at step t is the TRUE previous word (the target shifted by one: <bos> das Gericht ... auf ->
das Gericht ... auf <eos>). Every step's distribution p_t is scored against the true next word in one pass:
loss_t = -log p_t(y_t), L = mean over the 7 steps.
GENERATION: the input at step t is the model's OWN previous output, so step t has to wait for step t-1; one early
mistake ('Gesetz' picked at step 2, p = 0.14) is fed back and the rest is conditioned on it:
'das Gesetz hob das Gericht auf' = 'the law overturned the court'.

The p_t for the correct prefix are the same hand-specified distributions as d2-s5-seq2seq-run (rows sum to 1);
those after the mistake are hand-specified too. The decoder states are computed by the same small random RNN.
Outputs: d2-s5-teacher-forcing-1.png ... -11.png, d2-s5-teacher-forcing.gif, d2-s5-teacher-forcing.png (= last)."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
from PIL import Image
from d2_common import Canvas, OUT, BLUE, TERRA, OCHRE, MUTED, INK, tint

NAME = "d2-s5-teacher-forcing"
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf", "<eos>"]
BAD = ["das", "Gesetz", "hob", "das", "Gericht", "auf", "<eos>"]      # one early mistake, then derailed
VOCAB = ["das", "die", "Gericht", "hob", "auf", "Verbot", "Gesetz", "<eos>"]
P = np.array([                       # same as d2-s5-seq2seq-run: p_t given the TRUE prefix
    [.52, .21, .08, .03, .02, .05, .07, .02],
    [.03, .02, .61, .04, .03, .11, .14, .02],
    [.16, .08, .03, .48, .09, .06, .05, .05],
    [.57, .24, .02, .01, .04, .06, .04, .02],
    [.02, .02, .07, .02, .05, .58, .22, .02],
    [.04, .03, .02, .03, .71, .02, .03, .12],
    [.05, .03, .02, .02, .02, .02, .01, .83],
])
P_BAD = P.copy()                     # after 'das Gesetz': steps 3..7 conditioned on the mistake
P_BAD[2:] = [
    [.17, .10, .07, .41, .09, .06, .04, .06],
    [.52, .27, .06, .01, .03, .05, .04, .02],
    [.03, .02, .46, .02, .05, .31, .09, .02],
    [.05, .03, .02, .04, .66, .03, .03, .14],
    [.06, .03, .02, .02, .03, .02, .02, .80],
]
assert np.allclose(P.sum(1), 1) and np.allclose(P_BAD.sum(1), 1)
assert [VOCAB[i] for i in P.argmax(1)] == TGT
assert [VOCAB[i] for i in P_BAD[2:].argmax(1)] == BAD[2:]
LOSS = -np.log(P[np.arange(7), [VOCAB.index(w) for w in TGT]])
LOSS_R = np.round(LOSS, 2)
assert round(LOSS_R.mean(), 2) == round(LOSS.mean(), 2)          # the shown terms agree with the shown mean

# ---- decoder states from a small random RNN (same recipe and seed as d2-s5-seq2seq-run)
rng = np.random.default_rng(32)
DX, DH = 3, 4
SRC = ["the", "court", "overturned", "the", "ban"]
E_src = {w: rng.normal(0, 1.0, DX) for w in dict.fromkeys(SRC)}
W_xh, W_hh, b_h = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)
h = np.zeros(DH)
for w in SRC:
    h = np.tanh(E_src[w] @ W_xh + h @ W_hh + b_h)
C = h
E_tgt = {w: rng.normal(0, 1.0, DX) for w in ["<bos>"] + VOCAB}
W_ys, W_ss, b_s = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)


def run(inputs):
    s, out = C, []
    for w in inputs:
        s = np.tanh(E_tgt[w] @ W_ys + s @ W_ss + b_s)
        out.append(s)
    return out


S_TF = run(["<bos>"] + TGT[:-1])
S_BAD = run(["<bos>"] + BAD[:-1])

# ---- layout
CW, CH = 2720, 1500
XS = [720 + 300 * k for k in range(7)]
XC = 470
SC = 30
GHOST = "#c4c4c4"
FEED = "#8a8a8a"
# row geometry: (y_top_label, y_loss, y_word, y_bars_base, y_state, y_input)
R1 = dict(head=48, loss=128, word=205, bars=330, s=440, inp=640)
R2 = dict(head=765, word=885, bars=1005, s=1110, inp=1305)
BW, BH = 12, 90                      # mini bar width, height for p = 1


def tok(w, bold=False):
    f = "mathbf" if bold else "mathrm"
    if w.startswith("<"):
        return rf"$\langle\{f}{{{w[1:-1]}}}\rangle$"
    return rf"$\{f}{{{w}}}$"


def shade(v):
    g = 0.94 - 0.62 * (v + 1) / 2
    return (g, g, g)


def strip(c, x, y, vals, S=SC, cur=False, muted=False):
    n = len(vals)
    x0 = x - n * S / 2
    for j, v in enumerate(vals):
        fc = shade(v)
        if muted:
            fc = tuple(1 - 0.45 * (1 - np.array(fc)))
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc=fc, ec="#9a9a9a", lw=1.6, zorder=3))
    if cur:
        c.ax.add_patch(Rectangle((x0 - 3, y - S / 2 - 3), n * S + 6, S + 6, fc="none", ec=INK, lw=4.5, zorder=5))


def arr(c, p, q, color, lw=4.0, head=22, z=2, ls="-"):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter"))


def bars(c, x, ybase, p, hi, dark="#3a3a3a"):
    n = len(p)
    x0 = x - n * BW / 2
    c.ax.plot([x0 - 6, x0 + n * BW + 6], [ybase, ybase], color="#9a9a9a", lw=1.6, zorder=3)
    for i, v in enumerate(p):
        c.ax.add_patch(Rectangle((x0 + i * BW + 1, ybase - BH * v), BW - 2, BH * v,
                                 fc=dark if i == hi else "#cfcfcf", ec="none", zorder=3))


def chain(c, R, states, n, cur=None, muted=False):
    """c -> s_1 ... s_n with the blue input and ochre output arrows."""
    strip(c, XC, R["s"], C)
    c.text(XC, R["s"] - 46, r"$c$", fs=24)
    prev, pr = XC, 2 * SC
    for t in range(n):
        x = XS[t]
        arr(c, (prev + pr + 4, R["s"]), (x - 2 * SC - 6, R["s"]), TERRA)
        strip(c, x, R["s"], states[t], cur=cur == t)
        c.text(x - 2 * SC - 2, R["s"] - 44, rf"$s_{t + 1}$", fs=21, ha="left")
        arr(c, (x, R["inp"] - 30), (x, R["s"] + SC / 2 + 6), BLUE)
        arr(c, (x, R["s"] - SC / 2 - 6), (x, R["bars"] + 8), OCHRE)
        prev, pr = x, 2 * SC


def shift_arrow(c, R, t, color, lw, dashed=False, head=20):
    arr(c, (XS[t] + 52, R["word"] + 26), (XS[t + 1] - 52, R["inp"] - 32), color, lw=lw, head=head, z=4,
        ls=(0, (5, 4)) if dashed else "-")


def row_labels(c, R, top):
    kw = dict(fs=21, ha="left", color=MUTED)
    if "loss" in R:
        c.text(40, R["loss"], r"$\mathrm{loss}\ {-\log p_t(y_t)}$", **kw)
    c.text(40, R["word"], top, **kw)
    c.text(40, R["bars"] - 40, r"$\mathrm{prediction}\ p_t$", **kw)
    c.text(40, R["inp"], r"$\mathrm{input}$", **kw)


def draw(k):
    """k = 1..3 training build, 4..10 generation steps 1..7, 11 one mistake derails the rest."""
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    tr_on = k <= 3
    # ---------------- TRAINING row
    c.text(40, R1["head"], r"$\mathbf{TRAINING}\ \ \mathrm{(teacher\ forcing):\ input\ =\ the\ TRUE\ previous\ word}$",
           fs=25, ha="left", color=INK if tr_on else MUTED)
    row_labels(c, R1, r"$\mathrm{target}\ y_t$")
    for t in range(7):
        x = XS[t]
        inp = "<bos>" if t == 0 else TGT[t - 1]
        c.text(x, R1["inp"], tok(inp), fs=23, color=INK)
        c.text(x, R1["word"], tok(TGT[t], bold=k == 3), fs=23, color=INK)
        if t < 6:
            shift_arrow(c, R1, t, "#9a9a9a", 2.6, dashed=True)
    if k == 1:
        c.text((XS[0] + XS[-1]) / 2, R1["inp"] + 62,
               r"$\mathrm{shifted\ by\ one:\ the\ target\ at\ step}\ t\ \mathrm{is\ the\ input\ at\ step}\ t{+}1$",
               fs=22, color=INK)
    if k >= 2:
        chain(c, R1, S_TF, 7)
        for t in range(7):
            bars(c, XS[t], R1["bars"], P[t], VOCAB.index(TGT[t]))
        if k == 2:
            c.text(CW - 40, R1["head"], r"$\mathrm{all\ 7\ steps\ in\ one\ forward\ pass}$", fs=23, ha="right")
    if k >= 3:
        for t in range(7):
            c.text(XS[t], R1["loss"], rf"${LOSS_R[t]:.2f}$", fs=22, color=INK if k == 3 else "#555555")
        c.text(CW - 40, R1["head"], rf"$\mathcal{{L}} = \mathrm{{mean}} = {LOSS.mean():.2f}$", fs=25, ha="right",
               color=INK if k == 3 else "#555555")

    # ---------------- GENERATION row
    gen_on = k >= 4
    c.text(40, R2["head"], r"$\mathbf{GENERATION}\ \ \mathrm{(free\ running):\ input\ =\ its\ OWN\ previous\ output}$",
           fs=25, ha="left", color=INK if gen_on else GHOST)
    if gen_on:
        row_labels(c, R2, r"$\mathrm{output}\ \hat{y}_t$")
        bad = k == 11
        words, PP, SS = (BAD, P_BAD, S_BAD) if bad else (TGT, P, S_TF)
        n = 7 if bad else k - 3
        cur = None if bad else n - 1
        if bad:                                    # everything after the mistake is conditioned on it
            x0 = XS[2] - 120
            c.ax.add_patch(FancyBboxPatch((x0, R2["word"] - 50), XS[6] + 120 - x0, R2["inp"] + 40 - R2["word"] + 50,
                                          boxstyle="round,pad=0,rounding_size=20", fc="#f3f3f3", ec="none", zorder=0))
        chain(c, R2, SS, n, cur=cur)
        for t in range(n):
            x = XS[t]
            inp = "<bos>" if t == 0 else words[t - 1]
            c.text(x, R2["inp"], tok(inp), fs=23, color=INK)
            hi = VOCAB.index(words[t])
            bars(c, x, R2["bars"], PP[t], hi)
            wrong = words[t] != TGT[t]
            c.text(x, R2["word"], tok(words[t], bold=(t == cur) or wrong), fs=23, color=INK)
            if wrong:
                c.ax.add_patch(FancyBboxPatch((x - 96, R2["word"] - 30), 192, 62, boxstyle="round,pad=0,rounding_size=12",
                                              fc="none", ec=INK, lw=3.2, ls=(0, (4, 3)), zorder=5))
                c.text(x, R2["word"] - 54, rf"$\mathrm{{true:\ {TGT[t]}}}$", fs=17, color="#8a8a8a")
            if t < 6 and t < n:
                last = t == cur
                if t < n - 1 or last:
                    shift_arrow(c, R2, t, INK if (last or (bad and t == 1)) else FEED,
                                4.2 if (last or (bad and t == 1)) else 2.4, head=26 if last else 20)
                if last:
                    c.text(XS[t + 1], R2["inp"], tok(words[t]), fs=23, color=INK)
        if bad:
            c.text((XS[0] + XS[6]) / 2, R2["inp"] + 66,
                   r"$\mathrm{one\ unlucky\ pick\ (}p = 0.14\mathrm{)\ is\ fed\ back;\ every\ later\ step\ is\ conditioned\ on\ it}"
                   r"\ \ \to\ \ \mathit{the\ law\ overturned\ the\ court}$", fs=20, color=INK)
        elif n == 7:
            c.text(CW - 40, R2["head"], r"$\mathrm{one\ step\ at\ a\ time:\ step}\ t\ \mathrm{waits\ for}\ \hat{y}_{t-1}$",
                   fs=23, ha="right")
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    N = 11
    durs = [2600, 2400, 2800] + [1500] * 6 + [2400, 5000]
    frames = []
    for k in range(1, N + 1):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(N).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print("loss terms", LOSS_R, "mean", round(LOSS.mean(), 3), "| frames", N)
