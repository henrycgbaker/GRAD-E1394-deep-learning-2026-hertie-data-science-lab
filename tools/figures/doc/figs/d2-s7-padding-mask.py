"""d2-s7-padding-mask: the attention mask hides the padding, with real numbers.
Two texts batched with the bert-base-uncased tokeniser (ids checked with the cached tokeniser):
  text 1 "the court overturned the ban"      -> [CLS] the court overturned the ban [SEP]          7 ids, padded to 9
  text 2 "The Bundestag overturned the ban"  -> [CLS] the bun ##des ##tag overturned the ban [SEP]  9 ids
[PAD] has id 0; attention_mask is 1 for a real token, 0 for padding.
The scores of text 1 come from the S6 toy model (d2_s6_common.py): token rows of E_TOY (d = 4) for the words, three
hand-picked rows for [CLS], [SEP] and [PAD], plus the sinusoidal P for 9 positions, projected with one toy head's
W^Q, W^K (4 x 2, written below; picked among seeded draws so the weights are varied and, without the mask, the two
padding columns would take about a fifth of each row):  S = Q K^T / sqrt(2), rounded to 1 decimal.  The mask turns the attention_mask row into
M = 0 for a real key, -inf for a padding key, added to every row of S; softmax row by row gives A, with the padding
columns exactly 0 and every row summing to 1 (rounded with rows1).  The two [PAD] query rows are computed too (a real
model does) but nothing downstream reads them (the loss and the pooling skip them), so they are drawn faint.
Frames (one canvas):
  -1  the batch: two texts as tokens, input_ids and attention_mask, padded to n = 9
  -2  the scores of text 1 with the mask added: padding columns -inf
  -3  softmax row by row: padding columns get weight 0, rows still sum to 1
  -4  the same trick as the causal mask: padding mask, causal mask, and both (a decoder with padding)
  -alt (separate canvas): one query row (the first "the") as horizontal bars: score, + M, e^(s+M), weight; and,
       computed from the same row, what goes wrong without -inf: unmasked the [PAD] keys take 0.28 of the weight,
       and zeroing them after the softmax leaves a row that sums to 0.72.
Colours (S6 grammar): data grey, masked cells pale grey with -inf, attention weights plum tints.
C3 style (c3_style) for frames -2..-4: square C3 blocks; S + M grey with its numbers (the figure is about them), A grey
as non-negative data with a plum glow (decision 1b) and its numbers; the attention_mask and M rows and the three mask
grids are C3 data blocks with the masked cells hatched. Frame -1 (the tokeniser's table) and -alt are unchanged."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_A, tint, W, T, arr, cells, outline, snap, write_gif,
                          softmax, rows1, num, r2, E_TOY, VOCAB, sinusoid)
from c3_style import block, glow

TOK1 = ["[CLS]", "the", "court", "overturned", "the", "ban", "[SEP]", "[PAD]", "[PAD]"]
TOK2 = ["[CLS]", "the", "bun", "##des", "##tag", "overturned", "the", "ban", "[SEP]"]
IDS1 = [101, 1996, 2457, 17068, 1996, 7221, 102, 0, 0]
IDS2 = [101, 1996, 21122, 6155, 15900, 17068, 1996, 7221, 102]
MASK1 = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0])
MASK2 = np.ones(9, int)
n = 9
SPECIAL = {"[CLS]": [0.3, 0.2, 0.1, 0.4], "[SEP]": [-0.2, 0.1, 0.3, 0.2], "[PAD]": [0.0, 0.0, 0.0, 0.0]}
WQ1 = np.array([[0.9, -0.2], [-0.4, -0.7], [0.5, -1.3], [0.0, 0.4]])     # one toy head (normal draws, seed 1438,
WK1 = np.array([[2.2, -0.7], [-0.6, -1.9], [0.5, 0.6], [-0.2, 2.0]])     # rounded to 1 decimal), d x d_k = 4 x 2
X1 = r2(np.array([SPECIAL[t] if t in SPECIAL else E_TOY[VOCAB.index(t)] for t in TOK1]) + r2(sinusoid(n, 4)))
SC = r2((X1 @ WQ1) @ (X1 @ WK1).T / np.sqrt(2), 1)
PADK = MASK1 == 0
M_ROW = np.where(PADK, -np.inf, 0.0)
A = rows1(softmax(SC + M_ROW[None, :]))
PADQ = PADK.copy()

CW, CH = 2600, 1960
S = 118
XS, XA = 280, 280 + 9 * S + 140   # scores, weights: left edges
Y0 = 700                           # top of both matrices
YMASK, YM = 190, 320               # attention_mask row, M row (cell tops; C3 square cells)
MASKC = "#f0f0f0"
FAINT = "#b5b5b5"
FS = 24                            # numbers in cells (canvas 2600 wide -> minimum 24)


AM, II = r"$\mathrm{attention\_mask}$", r"$\mathrm{input\_ids}$"


def tok(w, color=INK):
    if w.startswith("##"):
        return r"$\#\#\mathrm{" + w[2:] + "}$"
    if w.startswith("["):
        return W(w.replace("[", "{[}").replace("]", "{]}"))
    return rf"$\mathit{{{w}}}$"


def hatch(c, x, y, w, h, z=3, fc=MASKC, border=True):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="#d2d2d2", lw=0, hatch="//", zorder=z))
    if border:
        c.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="white", lw=3, zorder=z + 1))


def key_labels(c, x0, y0, lift=0):
    for j, w in enumerate(TOK1):
        c.ax.text(x0 + (j + .5) * S - 8, y0 - 14 - lift, tok(w), fontsize=24, ha="left", va="bottom", rotation=50,
                  rotation_mode="anchor", color=FAINT if PADK[j] else MUTED, zorder=7)


def query_labels(c, x0, y0):
    for i, w in enumerate(TOK1):
        c.text(x0 - 16, y0 + (i + .5) * S, tok(w), fs=26, ha="right", color=FAINT if PADQ[i] else INK)


def mask_rows(c, x0, show_m):
    """attention_mask row of text 1 above the key columns, and M (0 / -inf) under it: two C3 data vectors."""
    c.text(x0, YMASK - 30, AM + T(" of text 1"), fs=24, ha="left", color=MUTED)
    block(c, x0, YMASK, 0.3 * MASK1[None].astype(float), S=S, prob=True, scale=1)
    for j in range(n):
        if PADK[j]:
            hatch(c, x0 + j * S + 2, YMASK + 2, S - 4, S - 4, z=3, border=False)
        c.text(x0 + (j + .5) * S, YMASK + S / 2, rf"$\mathbf{{{MASK1[j]}}}$", fs=26, z=8)
    if show_m:
        c.text(x0 - 16, YM + S / 2, r"$M$", fs=28, ha="right")
        block(c, x0, YM, np.zeros((1, n)), S=S, prob=True, scale=1)
        for j in range(n):
            if PADK[j]:
                hatch(c, x0 + j * S + 2, YM + 2, S - 4, S - 4, z=3, border=False)
            c.text(x0 + (j + .5) * S, YM + S / 2, r"$-\infty$" if PADK[j] else r"$0$", fs=25,
                   color="#8a8a8a" if PADK[j] else INK, z=8)


def grid(c, x0, vals, color, fmt, prob=False):
    """n x n C3 block; padding-key columns hatched with their own label (fmt(None)); padding query rows faded."""
    v = np.where(np.isfinite(vals), vals, 0.0)
    block(c, x0, Y0, v, S=S, prob=prob, scale=None if prob else float(np.abs(v[~PADQ][:, ~PADK]).max()))
    for i in range(n):
        if PADQ[i]:                                   # nothing downstream reads these rows: fade them
            c.ax.add_patch(Rectangle((x0, Y0 + i * S), n * S, S, fc="white", ec="none", alpha=.5, zorder=3))
        for j in range(n):
            x, y = x0 + j * S, Y0 + i * S
            if PADK[j]:
                hatch(c, x + 2, y + 2, S - 4, S - 4, z=3, border=False)
                c.text(x + S / 2, y + S / 2, fmt(None), fs=FS, color=color(i, j, None), z=7)
            else:
                c.text(x + S / 2, y + S / 2, fmt(vals[i, j]), fs=FS, color=color(i, j, vals[i, j]), z=7)


def scores(c):
    grid(c, XS, SC, lambda i, j, v: "#8a8a8a" if v is None else (FAINT if PADQ[i] else INK),
         lambda v: r"$-\infty$" if v is None else num(v, 1))
    query_labels(c, XS, Y0)
    key_labels(c, XS, Y0)
    c.text(XS + n * S / 2, Y0 + n * S + 42, r"$S + M$", fs=30)


def weights(c):
    glow(c, XA, Y0, n * S, n * S, C_A)
    grid(c, XA, A, lambda i, j, v: (FAINT if PADQ[i] else INK),
         lambda v: r"$\mathbf{0}$" if v is None else num(v, 2), prob=True)
    key_labels(c, XA, Y0, lift=18)
    c.text(XA + n * S / 2, Y0 + n * S + 50, r"$A = \mathrm{softmax}(S + M)$", fs=30, color=C_A)


def batch_frame(c):
    """Frame 1: the two texts as the tokeniser returns them."""
    x0, cw = 500, 230
    blocks = [("text 1", TOK1, IDS1, MASK1, 360), ("text 2", TOK2, IDS2, MASK2, 1010)]
    for name, toks, ids, mask, y in blocks:
        c.text(70, y - 80, W(name, bf=True), fs=30, ha="left")
        c.text(x0 - 24, y, W("tokens"), fs=25, ha="right", color=MUTED)
        c.text(x0 - 24, y + 100, II, fs=25, ha="right", color=MUTED)
        c.text(x0 - 24, y + 190, AM, fs=25, ha="right", color=MUTED)
        for j in range(n):
            pad = toks[j] == "[PAD]"
            xc = x0 + (j + .5) * cw
            c.text(xc, y, tok(toks[j]), fs=27, color=FAINT if pad else INK)
            for yy, val in ((y + 65, ids[j]), (y + 155, mask[j])):
                if pad:
                    hatch(c, x0 + j * cw + 4, yy, cw - 8, 70)
                else:
                    c.ax.add_patch(Rectangle((x0 + j * cw + 4, yy), cw - 8, 70, fc=DATA if yy == y + 65 else "white",
                                             ec="#9a9a9a", lw=1.6, zorder=3))
                lab = rf"$\mathbf{{{val}}}$" if yy == y + 155 else rf"${val}$"
                c.text(xc, yy + 35, lab, fs=27, z=8)
    # bracket: the padding of text 1
    xp0, xp1 = x0 + 7 * cw + 4, x0 + 9 * cw - 4
    c.ax.plot([xp0, xp0, xp1, xp1], [360 + 250, 360 + 270, 360 + 270, 360 + 250], color=DARK, lw=3, zorder=4)
    c.text(xp1, 360 + 318, T("[PAD]: id 0, mask 0"), fs=26, color=DARK, ha="right")


def mini_mask(c, x0, y0, s, masked, title, sub):
    block(c, x0, y0, np.zeros((n, n)), S=s, prob=True, scale=1)
    for i in range(n):
        for j in range(n):
            if masked[i, j]:
                hatch(c, x0 + j * s + 2, y0 + i * s + 2, s - 4, s - 4, z=3, border=False)
    c.text(x0 + n * s / 2, y0 - 60, W(title, bf=True), fs=29)


def same_trick(c):
    s = 78
    pad = np.tile(PADK, (n, 1))
    causal = np.triu(np.ones((n, n), bool), 1)
    xs = [70, 950, 1830]
    y0 = 430
    mini_mask(c, xs[0], y0, s, pad, "padding mask", "$-\\infty$ on padding keys")
    mini_mask(c, xs[1], y0, s, causal, "causal mask", "$-\\infty$ on future keys")
    mini_mask(c, xs[2], y0, s, pad | causal, "both", "a decoder reading a padded batch")
    c.text((xs[0] + n * s + xs[1]) / 2, y0 + n * s / 2, r"$+$", fs=50, color=DARK)
    c.text((xs[1] + n * s + xs[2]) / 2, y0 + n * s / 2, r"$=$", fs=50, color=DARK)


CAPS = ["two texts in one batch: the short one is padded with [PAD] to the same length",
        "inside attention: add $M$ to the scores: $-\\infty$ in every padding column",
        "softmax row by row: the padding columns get weight 0, every row still sums to 1",
        "the same trick as the causal mask: only the pattern of $-\\infty$ differs"]


def draw(k):
    c = Canvas(CW, CH)
    if k == 0:
        batch_frame(c)
        return c
    if k == 3:
        same_trick(c)
        return c
    mask_rows(c, XS, True)
    scores(c)
    arr(c, (XS + n * S + 30, Y0 + 4.5 * S), (XA - 30, Y0 + 4.5 * S), color="#6a6a6a", lw=3.6, head=26)
    if k >= 2:
        weights(c)
        c.text(XA + n * S / 2, Y0 + n * S + 108, T("$n \\times n$"), fs=24, color=MUTED)
    else:
        block(c, XA, Y0, np.zeros((n, n)), S=S, show=False)
        key_labels(c, XA, Y0)
    c.text(XS + n * S / 2, Y0 + n * S + 92, T("$n \\times n$"), fs=24, color=MUTED)
    return c


# ---------------------------------------------------------------- alternate: one query row as bars
ROW = 1                                    # the query "the" (first one)
EX = np.where(PADK, 0.0, np.exp(SC[ROW]))
ADD0 = rows1(softmax(SC[ROW][None]))[0]                    # mask ignored: padding keeps weight
AFTER0 = np.where(PADK, 0.0, ADD0)                         # zero the padding weights after the softmax


def hbars(c, x0, w, vals, scale, color, fmt, masked=None, signed=False, y0=330, rh=104):
    """Horizontal bars, one per key (rows), axis at x0 (+ w/2 if signed)."""
    xa = x0 + (w * .5 if signed else 0)
    c.ax.plot([xa, xa], [y0 - 10, y0 + n * rh + 10], color="#7a7a7a", lw=2.2, zorder=4)
    for j, v in enumerate(vals):
        yc = y0 + (j + .5) * rh
        if masked is not None and masked[j]:
            hatch(c, x0, yc - rh * .34, xa - x0, rh * .68, z=3)
            c.text(x0 - 6, yc, r"$-\infty$", fs=25, color=DARK, ha="right", z=8)
            continue
        L = v * scale
        c.ax.add_patch(Rectangle((xa + min(L, 0), yc - rh * .34), abs(L), rh * .68, fc=color, ec="none", zorder=3))
        if v >= 0:
            c.text(xa + L + 12, yc, fmt(v), fs=25, ha="left", z=8)
        else:
            c.text(xa + L - 12, yc, fmt(v), fs=25, ha="right", z=8)


def alt():
    cw, ch = 2600, 1560
    c = Canvas(cw, ch)
    y0, rh = 330, 104
    for j, w in enumerate(TOK1):
        c.text(290, y0 + (j + .5) * rh, tok(w), fs=26, ha="right", color=FAINT if PADK[j] else INK)
    c.text(290, y0 - 40, W("key"), fs=25, ha="right", color=MUTED)
    xs, w = [390, 950, 1560, 2070], 470
    heads = ["1  score $s$", "2  $s + M$", "3  $e^{s + M}$", "4  weight"]
    for x, hd in zip(xs, heads):
        c.text(x + (w * .5 if hd[0] in "12" else 0), 185, T(hd), fs=29)
    hbars(c, xs[0], w, SC[ROW], 90, DATA, lambda v: num(v, 1), signed=True, y0=y0, rh=rh)
    hbars(c, xs[1], w, SC[ROW], 90, DATA, lambda v: num(v, 1), masked=PADK, signed=True, y0=y0, rh=rh)
    hbars(c, xs[2], w, EX, 62, "#bdbdbd", lambda v: num(v, 2), y0=y0, rh=rh)
    hbars(c, xs[3], w, A[ROW], 620, tint(C_A, .75), lambda v: num(v, 2), y0=y0, rh=rh)
    c.text(xs[2] + 20, 255, T("$e^{-\\infty} = 0$"), fs=25, color=DARK, ha="left")
    c.text(xs[3] + 20, 255, T("divide by the sum"), fs=25, color=DARK, ha="left")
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


draw = _crop(draw, 100)
alt = _crop(alt, 140, 1330)


if __name__ == "__main__":
    name = "d2-s7-padding-mask"
    frames, durs = [], []
    for k in range(4):
        frames.append(snap(draw(k), f"{name}-{k + 1}"))
        durs.append([3000, 3000, 3000, 4500][k])
    draw(2).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    alt().save(f"{name}-alt", OUT)
    print("X1\n", X1, "\nS\n", SC, "\nA\n", A, "\nrow sums", A.sum(1))
