"""d2-s7-weight-tying: the embedding matrix E (V x d) reused, transposed, as a decoder's output head.
Toy model of d2_s6_common: V = 8 tokens, d = 4, E_TOY (the S6 embedding table). Laid out like s1-matmul: the last row
h of X_N on the left, the head matrix above the result, the V scores under its columns.
  -1  input side: E turns the last token id ("the") into its row; the body hands back h, the last row of X_N
  -2  an untied head: a second, separate table W_U (d x V, ochre) gives one score per vocabulary token
  -3  tied: W_U = E^T, the same numbers as E (column "ban" of E^T = row "ban" of E): score_v = h . E[v];
      softmax over the 8 tokens; "ban" wins
Numbers: E is E_TOY; h = [1.2, -1.0, 0.6, 1.2] is hand-picked (it stands for the body's last output row for
"the court overturned the"); scores h E^T and the softmax are computed here (scores shown to 1 decimal,
probabilities rounded to sum to 1). GPT-2 small: V = 50,257, d = 768, so E has 50,257 x 768 = 38,597,376 numbers
(38.6M): tying saves that many. Colours: E blue, an untied head ochre, data grey.
C3 style (c3_style.block): square cells, light shading, E and E^T in E's colour, W_U ochre, h / scores / probabilities
grey (probabilities as non-negative data); worked numbers kept; softmax a red activation arrow; dims symbolic."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_E, C_HEAD, tint, W, T, arr, cells,
                          outline, snap, write_gif, softmax, rows1, num, VOCAB, E_TOY)
from c3_style import block, ACT as C_ACT
from c3_2b import SUF, LIFT, pglow, ncol


def c3(c, x0, y0, vals, S, weight=None, prob=False, dec=1, fs=21, nums=True):
    vals = np.atleast_2d(vals)
    block(c, x0, y0, vals, weight=weight, S=S, prob=prob)
    if nums:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                c.text(x0 + (j + .5) * S, y0 + (i + .5) * S, num(vals[i, j], dec), fs=fs, z=8)

V, D = E_TOY.shape
H = np.array([1.2, -1.0, 0.6, 1.2])
SCORES = H @ E_TOY.T
PROBS = rows1(softmax(SCORES[None]))[0]
LAST = VOCAB.index("the")
BEST = int(np.argmax(SCORES))
GPT2 = 50_257 * 768

CW, CH = 2660, 1260
FS_MIN = 24
XE, YE, SE, SYE = 300, 230, 100, 100           # E: left edge, top, cell w, cell h
XH, SH = 960, 100                             # h: left edge, cell width
XU, SU, SYU = 1500, 100, 100                  # head matrix (d x V): left edge, cell w, cell h
YU = 330                                      # head matrix top
YS = YU + D * SYU + 40                        # the score row (also h's row)
YP = YS + SYU + 110                           # probabilities
CAPS = ["input: $E$ turns the last token into its row; the body hands back $h$",
        "an untied head: a second table $W_U$, $d \\times V$, one score per token",
        "tied: the head is $E^{\\top}$, the same numbers: score = $h$ dotted with each token's row"]


def tok(w):
    return rf"$\mathit{{{w}}}$"


def prob_fill(i, j, v):
    """Probabilities are data (2026-11-25, softened): greyscale, 0 -> 0.94, 1 -> 0.55; text always ink."""
    g = 0.94 - 0.39 * float(np.clip(v, 0, 1))
    return (g, g, g)


def prob_ink(i, j, v):
    return INK


def efill(i, j, v):
    return tint(C_E, .12 + .6 * min(1, abs(v) / .9))


def draw(k):
    c = Canvas(CW, CH)
    # ---- E with its vocabulary
    c3(c, XE, YE, E_TOY, SE, weight=C_E)
    for i, w in enumerate(VOCAB):
        c.text(XE - 16, YE + (i + .5) * SYE, tok(w), fs=26, ha="right")
    c.text(XE + D * SE / 2, YE - 40, r"$E$", fs=32, color=C_E)
    c.text(XE + D * SE / 2, YE + V * SYE + 40, r"$V \times d$", fs=FS_MIN, color=MUTED)
    outline(c, XE, YE + LAST * SYE, 1, D, SE, color=INK, lw=4, Sy=SYE)
    # ---- the body and h
    arr(c, (XE + D * SE + 14, YE + (LAST + .5) * SYE), (XH - 14, YS + SYU / 2), color="#6a6a6a", lw=3.2, head=22,
        ls=(0, (6, 4)))
    c.text(XE + D * SE + 110, YE + 1.6 * SYE, W("body"), fs=27, ha="left")
    c.text(XE + D * SE + 110, YE + 1.6 * SYE + 52, r"$N$" + W(" blocks"), fs=FS_MIN, ha="left", color=MUTED)
    c3(c, XH, YS, H, SH)
    c.text(XH + D * SH / 2, YS - 34, r"$h$" + W(", last row of ") + r"$X_N$", fs=26)
    c.text(XH + D * SH / 2, YS + SYU + 36, r"$1 \times d$", fs=FS_MIN, color=MUTED)
    if k == 0:
        return c
    # ---- the head matrix (d x V) above the score row
    tied = k >= 2
    for j, w in enumerate(VOCAB):
        c.ax.text(XU + (j + .5) * SU - 10, YU - 14, tok(w), fontsize=24, ha="left", va="bottom", rotation=40,
                  rotation_mode="anchor", color=INK if j == BEST and tied else MUTED, zorder=7)
    if tied:
        c3(c, XU, YU, E_TOY.T, SU, weight=C_E)
        outline(c, XU + BEST * SU, YU, D, 1, SU, color=C_E, lw=4.4, Sy=SYU)
        outline(c, XE, YE + BEST * SYE, 1, D, SE, color=C_E, lw=4.4, Sy=SYE)
        c.text(XU - 30, YU + D * SYU / 2, r"$E^{\top}$", fs=32, color=C_E, ha="right")
        c.text(XU - 30, YU + D * SYU / 2 + 46, r"$d \times V$", fs=FS_MIN, color=MUTED, ha="right")
    else:
        rng = np.random.default_rng(5)
        block(c, XU, YU, rng.uniform(-1, 1, (D, V)), weight=C_HEAD, S=SU)
        c.text(XU - 30, YU + D * SYU / 2, r"$W_U$", fs=32, color=C_HEAD, ha="right")
        c.text(XU - 30, YU + D * SYU / 2 + 46, r"$d \times V$", fs=FS_MIN, color=MUTED, ha="right")
    # the score row, under the columns
    c.text(XH + D * SH + 50, YS + SYU / 2, r"$\times$", fs=30, color=DARK)
    if tied:
        pglow(c, XU, YS, V * SU, SYU, C_E)                  # 2b: scores = h E^T, a product of the (tied) table
        c3(c, XU, YS, SCORES, SU)
        arr(c, (XU + V * SU / 2, YS + SYU + 14), (XU + V * SU / 2, YP - 14), color=C_ACT, lw=3.6, head=24)
        c.text(XU + V * SU / 2 + 20, (YS + SYU + YP) / 2, W("softmax"), fs=FS_MIN, color=C_ACT, ha="left")
        c3(c, XU, YP, PROBS, SU, prob=True, dec=2, fs=20)
        outline(c, XU + BEST * SU, YP, 1, 1, SU, color=INK, lw=4, Sy=SYU)
        c.text(XU + (BEST + .5) * SU, YP + SYU + 40, tok(VOCAB[BEST]), fs=28)
        c.text(XU + V * SU + 18, YP + SYU / 2, W("probabilities"), fs=FS_MIN, color=MUTED, ha="left")
    else:
        block(c, XU, YS, np.zeros((1, V)), S=SU, show=False)
    c.text(XU + V * SU + 18 + (LIFT // 2 if tied else 0), YS + SYU / 2, W("scores"), fs=FS_MIN, color=ncol(C_E, MUTED) if tied else MUTED, ha="left")
    if not tied:
        c.text(XU + V * SU / 2, YS + SYU + 36, r"$1 \times V$", fs=FS_MIN, color=MUTED)
    return c


def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


draw = _crop(draw, 90, 1185)


if __name__ == "__main__":
    name = "d2-s7-weight-tying" + SUF
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(3)]
    draw(2).save(name, OUT)
    write_gif(frames, [2800, 2800, 5000], f"{name}.gif")
    print(name, "3 frames; scores", np.round(SCORES, 2), "probs", PROBS)
