"""S5 bridge into d2-s5-seq2seq-run: the encoder-decoder is one network doing two phases, read then write.

Running example "the court overturned the ban" -> "das Gericht hob das Verbot auf". Same drawing language as
d2-s5-seq2seq-run (state strips, tokens, feedback arrows) on one common canvas.

  1  one RNN that writes: it has read "the court" and continues, each prediction fed back as the next input
  2  attempt 1: one output per input word (the many-to-many shape)
  3  ... fails: "hob ... auf" both come from "overturned", so the writer needs the whole sentence first;
     second and smaller: 5 words in, 6 out (the explanation sits in the otherwise empty right half)
  4  attempt 2: the same single chain reads the five words, then <sep>, then writes with feedback until <eos>;
     one set of weights W_xh, W_hh, W_hy at every step; the state after "ban" is all the writer knows
  5  the same picture, the reading half and the writing half with their own weights: encoder (reads) and decoder
     (writes); the hand-over state is c = h_5 and <sep> is the decoder's <bos>. One model, one loss.
The inset echoing Day 1 "big body, small head" (the decoder is a head that is itself an RNN) is its own small
static picture, d2-s5-read-then-write-body-head.png, so the main frames use the whole canvas.

States are computed by the small random RNN of d2-s5-seq2seq-run (same seed and draw order): the reading states and
c are cell-for-cell those of that figure, and so are the decoder states in frames 5-6 (its own weights W_ys, W_ss).
In frame 4 the writing states use the one shared weight set (W_xh, W_hh), so their shades differ from frame 5:
different weights, different states. <sep> uses the <bos> embedding.
Encoder tint TEAL, decoder tint SAGE (plum is kept for attention weights in the figures that follow). In the
body-head picture the Day 1 row keeps Day 1's colours (body teal, head plum); the encoder-decoder row uses this
figure's (encoder teal, decoder sage). Weights keep their roles' colours: input blue, recurrence terracotta,
output ochre.

Frames 4-6 (Henry, 2026-11-26): 4 attempt 2 with no weights named; 5 the same with the one shared set W_xh, W_hh,
W_hy named; 6 the split, each phase with its own (encoder W_xh, W_hh; decoder W_ys, W_ss, W_o).
Outputs d2-s5-read-then-write-1..6.png, d2-s5-read-then-write.gif, d2-s5-read-then-write.png (= frame 6),
d2-s5-read-then-write-body-head.png.
v2 of that inset (Henry, 2026-11-26): no title, no notes, split into two pictures, one row each; the titles are slide
text now: d2-s5-read-then-write-body-head-v2-day1.png (x -> body -> h -> head -> y-hat) and
d2-s5-read-then-write-body-head-v2-day2.png (source -> encoder -> c -> decoder -> target) and
d2-s5-read-then-write-body-head-v2-cnn.png (image -> conv + pool -> h -> head -> y-hat)."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch
from PIL import Image
from d2_common import Canvas, OUT, BLUE, TERRA, OCHRE, TEAL, PLUM, SAGE, MUTED, INK, tint

NAME = "d2-s5-read-then-write"
SRC = ["the", "court", "overturned", "the", "ban"]
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf", "<eos>"]
VOCAB = ["das", "die", "Gericht", "hob", "auf", "Verbot", "Gesetz", "<eos>"]

# ---- the small random RNN of d2-s5-seq2seq-run (same seed, same draw order -> same numbers)
rng = np.random.default_rng(32)
DX, DH = 3, 4
E_src = {w: rng.normal(0, 1.0, DX) for w in dict.fromkeys(SRC)}
W_xh, W_hh, b_h = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)
H = [np.zeros(DH)]
for w in SRC:
    H.append(np.tanh(E_src[w] @ W_xh + H[-1] @ W_hh + b_h))
E_tgt = {w: rng.normal(0, 1.0, DX) for w in ["<bos>"] + VOCAB}
W_ys, W_ss, b_s = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)
S_ = [H[-1]]                                 # decoder with its own weights (frames 5-6), s_0 = c = h_5
for w in ["<bos>"] + TGT[:-1]:
    S_.append(np.tanh(E_tgt[w] @ W_ys + S_[-1] @ W_ss + b_s))
SH = [H[-1]]                                 # one chain, one weight set (frame 4): writing reuses W_xh, W_hh
for w in ["<bos>"] + TGT[:-1]:
    SH.append(np.tanh(E_tgt[w] @ W_xh + SH[-1] @ W_hh + b_h))

# ---- layout (y grows downward)
CW, CH = 2700, 880
Y_HEAD = 62
Y_NOTE, Y_OUT, Y_S, Y_IN, Y_CAP, Y_CAP2 = 150, 245, 460, 675, 772, 836
SC = 32
X0 = 86
X = [252 + 205 * k + (40 if k >= 5 else 0) for k in range(12)]
FEED = "#8a8a8a"
GREY_T = "#b0b0b0"
XR = X[5] + 150                              # frame 3: the failure explained in the empty right half


def tok(w, bold=False):
    f = r"\mathbf" if bold else r"\mathrm"
    if w.startswith("<"):
        return rf"$\langle{f}{{{w[1:-1]}}}\rangle$"
    return rf"${f}{{{w}}}$"


def shade(v):
    g = 0.94 - 0.62 * (v + 1) / 2
    return (g, g, g)


def strip(c, x, y, vals, S=SC, muted=False, empty=False):
    n = 4 if vals is None else len(vals)
    x0 = x - n * S / 2
    for j in range(n):
        if empty:
            c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc="white", ec="#9a9a9a", lw=1.6, ls=(0, (3, 2)),
                                     zorder=3))
            continue
        fc = shade(vals[j])
        if muted:
            fc = tuple(1 - 0.45 * (1 - np.array(fc)))
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc=fc, ec="#d0d0d0" if muted else "#9a9a9a",
                                 lw=1.6, zorder=3))


def arr(c, p, q, color, lw=4.2, head=24, z=2, ls="-"):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter"))


def width(c, s, fs):
    t = c.ax.text(0, 0, s, fontsize=fs)
    bb = t.get_window_extent(c.fig.canvas.get_renderer())
    t.remove()
    inv = c.ax.transData.inverted()
    return inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]


def ctext(c, x, y, pieces, fs=24, ha="left"):
    """Mathtext in coloured pieces laid out left to right; returns the total width."""
    ws = [width(c, s, fs) for s, _ in pieces]
    xx = x - sum(ws) / 2 if ha == "center" else x
    for (s, col), w in zip(pieces, ws):
        c.ax.text(xx, y, s, fontsize=fs, color=col, ha="left", va="center", zorder=7)
        xx += w
    return sum(ws)


def m(s):
    """Plain words as upright maths text (Computer Modern), spaces kept."""
    return r"$\mathrm{" + s.replace(" ", r"\ ").replace(":", r"\colon") + "}$"


def headline(c, s, struck=False):
    return                                   # no in-figure titles: the slide text says it (Henry, 2026-11-24)
    """In-figure titles removed (2026-11-23): the slide text carries each frame's sentence."""
    return
    c.text(60, Y_HEAD, m(s), fs=30, ha="left", color=GREY_T if struck else INK)
    if struck:
        w = width(c, m(s), 30)
        c.ax.plot([55, 65 + w], [Y_HEAD + 2, Y_HEAD + 2], color=INK, lw=3.5, zorder=8)


def h0(c):
    strip(c, X0, Y_S, H[0], muted=True)
    c.text(X0, Y_S + 56, r"$h_0 = 0$", fs=22, color=MUTED)


def column(c, k, inp, state, out=None, lab=None, muted=False, in_col=INK, out_col=INK, empty=False, prev=None,
           out_bold=False):
    """One time step at column k: input token -> state strip -> (output token); recurrent arrow from prev x."""
    x = X[k]
    px = X0 if prev is None else prev
    tcol = (lambda col: tint(col, 0.35)) if muted else (lambda col: col)      # noqa: E731
    c.text(x, Y_IN, inp, fs=25, color=in_col)
    arr(c, (x, Y_IN - 30), (x, Y_S + SC / 2 + 6), tcol(BLUE))
    arr(c, (px + 2 * SC + 4, Y_S), (x - 2 * SC - 6, Y_S), tcol(TERRA))
    strip(c, x, Y_S, state, muted=muted, empty=empty)
    if lab:
        c.text(x - 2 * SC + 2, Y_S - 48, lab, fs=24, ha="left", color="#9a9a9a" if muted else INK)
    if out is not None:
        arr(c, (x, Y_S - SC / 2 - 6), (x, Y_OUT + 30), tcol(OCHRE))
        c.text(x, Y_OUT, tok(out, out_bold), fs=26, color=out_col)


def feed(c, k):
    """The word emitted at column k becomes the input at column k + 1 (grey arrow, as in seq2seq-run)."""
    arr(c, (X[k] + 20, Y_OUT + 28), (X[k + 1] - 20, Y_IN - 32), FEED, lw=2.4, head=20, z=4)


def frame_lm(c):
    headline(c, "one RNN: predict the next token, feed it back")
    h0(c)
    gen = SRC[2:] + ["<eos>"]
    for k in range(5):
        column(c, k, tok(SRC[k]), H[k + 1], out=gen[k - 1] if k >= 1 else None, lab=rf"$h_{k + 1}$")
    for k in range(1, 4):
        feed(c, k)
    c.text((X[0] + X[1]) / 2, Y_CAP, m("given"), fs=24, color=MUTED)
    c.text((X[2] + X[4]) / 2, Y_CAP, m("its own predictions, fed back"), fs=24, color=MUTED)


def frame_attempt1(c, failed):
    headline(c, "attempt 1: one output per input word", struck=failed)
    if False:                                       # sentences moved to the slide text
        w = width(c, m("attempt 1: one output per input word"), 30)
        c.text(110 + w, Y_HEAD, r"$\mathbf{fails}$", fs=30, ha="left", color=INK)
        # first: the word order; second and smaller: the count
        c.text(XR, Y_S - 120, r"$\mathit{hob}\ \ldots\ \mathit{auf}\mathrm{\ both\ come\ from\ }\mathit{overturned}"
               r"\mathrm{\colon}$", fs=30, ha="left", color=INK)
        c.text(XR, Y_S - 50, m("the writer needs the whole sentence first"), fs=30, ha="left", color=INK)
        c.text(XR, Y_S + 50, m("and: 5 words in, 6 out"), fs=24, ha="left", color=MUTED)
    h0(c)
    hot = {2, 5}                                     # hob, auf
    for k in range(6):
        out_col = INK if (not failed or k in hot) else GREY_T
        in_col = INK if (not failed or k in (2, 5)) else GREY_T
        if k < 5:
            column(c, k, tok(SRC[k]), H[k + 1], out=TGT[k], lab=rf"$h_{k + 1}$", muted=failed,
                   in_col=in_col, out_col=out_col, prev=X[k - 1] if k else None, out_bold=failed and k in hot)
        else:
            column(c, k, r"$?$", None, out=TGT[k], lab=r"$h_6$", muted=failed, in_col=in_col, out_col=out_col,
                   empty=True, prev=X[4], out_bold=failed)
    if failed:
        # overturned -> hob ... auf
        for k in (2,):
            wv = width(c, tok(SRC[k]), 25)
            c.ax.add_patch(FancyBboxPatch((X[k] - wv / 2 - 14, Y_IN - 36), wv + 28, 72,
                                          boxstyle="round,pad=0,rounding_size=12", fc="none", ec=INK, lw=3, zorder=6))
        yb = Y_OUT - 60
        c.ax.plot([X[2], X[2], X[5], X[5]], [yb + 26, yb, yb, yb + 26], color=INK, lw=3, zorder=6)


def frame_attempt2(c, split, show_w=True):
    if split:
        headline(c, "one model, two phases, trained together with one loss")
    else:
        headline(c, "attempt 2: read everything first, then write")
    if split:
        ex0, ex1 = X[0] - 100, X[4] + 100
        dx0, dx1 = X[5] - 100, X[11] + 100
        c.ax.add_patch(FancyBboxPatch((ex0, Y_S - 112), ex1 - ex0, Y_IN + 48 - (Y_S - 112),
                                      boxstyle="round,pad=0,rounding_size=22", fc=tint(TEAL, 0.13), ec=TEAL, lw=3.5,
                                      zorder=0))
        c.ax.add_patch(FancyBboxPatch((dx0, Y_OUT - 50), dx1 - dx0, Y_IN + 48 - (Y_OUT - 50),
                                      boxstyle="round,pad=0,rounding_size=22", fc=tint(SAGE, 0.15), ec=SAGE, lw=3.5,
                                      zorder=0))
    h0(c)
    for k in range(5):
        column(c, k, tok(SRC[k]), H[k + 1], lab=rf"$h_{k + 1}$", prev=X[k - 1] if k else None)
    states = S_ if split else SH
    ins = ["<bos>" if split else "<sep>"] + TGT[:-1]
    for j in range(7):
        k = 5 + j
        lab = rf"$s_{j + 1}$" if split else rf"$h_{{{k + 1}}}$"
        column(c, k, tok(ins[j]), states[j + 1], out=TGT[j], lab=lab, prev=X[k - 1])
        if j < 6:
            feed(c, k)
    # the hand-over state
    main = m("everything the writer knows about the source")      # fixed pixels; frame 5 only prepends "c = h_5:"
    xl = X[4] - 60 - width(c, main, 26) / 2
    if split:
        pre = r"$\mathbf{the\ context}\ c = h_5\mathrm{\ (the\ bottleneck)}$"
        ctext(c, X[4] - 60 - width(c, pre, 28) / 2, Y_NOTE, [(pre, INK)], fs=28)
    else:
        ctext(c, xl, Y_NOTE, [(main, INK)], fs=26)
    arr(c, (X[4] + 24, Y_NOTE + 30), (X[4] + 24, Y_S - SC / 2 - 10), INK, lw=3, head=20, z=5)
    if split:                                       # the hand-over: the context, and the bottleneck
        c.ax.add_patch(FancyBboxPatch((X[4] - 2 * SC - 22, Y_S - SC / 2 - 22), 4 * SC + 44, SC + 44,
                                      boxstyle="round,pad=0,rounding_size=14", fc="none", ec="#ef7f7a", lw=5,
                                      zorder=9))

    if show_w:
        weights(c, split)
    if split:
        c.text((X[0] + X[4]) / 2, Y_CAP, r"$\mathbf{encoder}\ \mathrm{(reads)}$", fs=26, color=TEAL)
        c.text((X[5] + X[11]) / 2, Y_CAP, r"$\mathbf{decoder}\ \mathrm{(writes)}$", fs=26, color=SAGE)
    else:
        for a, b in ((X[0] - 100, X[4] + 100), (X[5] - 100, X[11] + 100)):      # the phases, pre-drawn (dashed)
            c.ax.add_patch(FancyBboxPatch((a, Y_S - 112), b - a, Y_IN + 48 - (Y_S - 112),
                                          boxstyle="round,pad=0,rounding_size=22", fc="none", ec="#9a9a9a", lw=2.6,
                                          ls=(0, (6, 5)), zorder=0))
        c.text((X[0] + X[4]) / 2, Y_CAP, r"$\mathbf{read}$", fs=27, color=INK)
        c.text((X[5] + X[11]) / 2, Y_CAP, r"$\mathbf{write}$", fs=27, color=INK)



def weights(c, split):
    """Name the weights on one step of each phase (Henry, 2026-11-26): input arrow (blue), recurrent arrow
    (terracotta), output arrow (ochre). Attempt 2: one set W_xh, W_hh, W_hy for both phases; split: the encoder's
    W_xh, W_hh and the decoder's own W_ys, W_ss, W_o."""
    rd, wr = 1, 6                                      # label the step into h_2 and the step into h_7 / s_2
    names = ((r"$W_{xh}$", r"$W_{hh}$", None), (r"$W_{ys}$", r"$W_{ss}$", r"$W_{o}$")) if split else \
        ((r"$W_{xh}$", r"$W_{hh}$", None), (r"$W_{xh}$", r"$W_{hh}$", r"$W_{hy}$"))
    bgs = (tint(TEAL, 0.13), tint(SAGE, 0.15)) if split else ("white", "white")   # label backing = panel fill
    for k, (wi, wh, wo), bg in zip((rd, wr), names, bgs):
        x = X[k]
        c.text(x + 16, Y_S + 95, wi, fs=23, color=BLUE, ha="left", z=7, bbox=dict(fc=bg, ec="none", pad=1.5))
        xm = (X[k - 1] + x) / 2
        c.text(xm, Y_S + 40, wh, fs=23, color=TERRA, z=7, bbox=dict(fc=bg, ec="none", pad=1.5))
        if wo:
            c.text(x - 16, Y_S - 95, wo, fs=23, color=OCHRE, ha="right", z=7, bbox=dict(fc=bg, ec="none", pad=1.5))


def ibox(c, x, y, w, h, label, col):
    c.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=14",
                                  fc=tint(col, 0.15), ec=col, lw=3.2, zorder=4))
    c.text(x, y, label, fs=22, color=INK, z=6)


def draw_body_head():
    """The Day 1 echo as its own small picture: body -> h -> head, then encoder -> c -> decoder."""
    c = Canvas(1160, 470)
    c.fig.canvas.draw()
    x0, y0 = 20, 10
    c.text(580, y0 + 45, m("Day 1: big body, small head"), fs=26, color=INK)
    xa, xb, xs, xh, xo = x0 + 85, x0 + 310, x0 + 555, x0 + 790, x0 + 1030
    bw, bh, S = 210, 64, 26
    ya, yb = y0 + 160, y0 + 320
    ar = lambda p, q: arr(c, p, q, "#555555", lw=3, head=18, z=3)                 # noqa: E731
    for y, a, body, rep, head, out, hcol in [(ya, r"$x$", m("body"), r"$h$", m("head"), r"$\hat{y}$", PLUM),
                                             (yb, m("source"), m("encoder"), r"$c$", m("decoder"), m("target"), SAGE)]:
        wa, wo = width(c, a, 22), width(c, out, 22)
        c.text(xa, y, a, fs=22, color=INK)
        ar((xa + wa / 2 + 12, y), (xb - bw / 2 - 8, y))
        ibox(c, xb, y, bw, bh, body, TEAL)
        ar((xb + bw / 2 + 8, y), (xs - 2 * S - 8, y))
        strip(c, xs, y, H[5], S=S)
        c.text(xs, y - 42, rep, fs=22, color=INK)
        ar((xs + 2 * S + 8, y), (xh - bw / 2 - 8, y))
        ibox(c, xh, y, bw, bh, head, hcol)
        ar((xh + bw / 2 + 8, y), (xo - wo / 2 - 12, y))
        c.text(xo, y, out, fs=22, color=INK)
    c.text(xh, ya + 62, m("one label"), fs=20, color=MUTED)
    c.text(xh, yb + 58, m("the head is an RNN:"), fs=20, color=MUTED)
    c.text(xh, yb + 96, m("the answer is a sequence"), fs=20, color=MUTED)
    return c


def draw_body_head_row(which):
    """v2: one row of the Day 1 echo on its own canvas, no title or notes."""
    c = Canvas(1160, 150)
    c.fig.canvas.draw()
    x0 = 20
    xa, xb, xs, xh, xo = x0 + 85, x0 + 310, x0 + 555, x0 + 790, x0 + 1030
    bw, bh, S = 210, 64, 26
    y = 85
    ar = lambda p, q: arr(c, p, q, "#555555", lw=3, head=18, z=3)                 # noqa: E731
    a, body, rep, head, out, hcol = {
        1: (r"$x$", m("body"), r"$h$", m("head"), r"$\hat{y}$", PLUM),
        2: (m("source"), m("encoder"), r"$c$", m("decoder"), m("target"), SAGE),
        3: (m("image"), r"$\mathrm{conv\ {+}\ pool}$", r"$h$", m("dense layers"), r"$\hat{y}$", PLUM)}[which]
    wa, wo = width(c, a, 22), width(c, out, 22)
    bwb = 260 if which == 3 else bw                  # the CNN body label is longer
    if which == 3:
        xa -= 40
    c.text(xa, y, a, fs=22, color=INK)
    ar((xa + wa / 2 + 12, y), (xb - bwb / 2 - 8, y))
    ibox(c, xb, y, bwb, bh, body, TEAL)
    ar((xb + bwb / 2 + 8, y), (xs - 2 * S - 8, y))
    strip(c, xs, y, H[5], S=S)
    c.text(xs, y - 42, rep, fs=22, color=INK)
    ar((xs + 2 * S + 8, y), (xh - bwb / 2 - 8, y))
    ibox(c, xh, y, bwb, bh, head, hcol)
    ar((xh + bwb / 2 + 8, y), (xo - wo / 2 - 12, y))
    c.text(xo, y, out, fs=22, color=INK)
    return c


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    if k == 1:
        frame_lm(c)
    elif k in (2, 3):
        frame_attempt1(c, failed=k == 3)
    else:                                           # 4 no weights, 5 one shared set, 6 each phase its own
        frame_attempt2(c, split=k >= 6, show_w=k >= 5)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    N = 6
    frames = []
    for k in range(1, N + 1):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(N).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=[2600, 2400, 3600, 3000, 3600, 5500],
              loop=0, optimize=True)
    draw_body_head().save(f"{NAME}-body-head", OUT)
    draw_body_head_row(1).save(f"{NAME}-body-head-v2-day1", OUT)
    draw_body_head_row(2).save(f"{NAME}-body-head-v2-day2", OUT)
    draw_body_head_row(3).save(f"{NAME}-body-head-v2-cnn", OUT)
    print("c = h_5 =", np.round(H[5], 2), "| frames", N)
