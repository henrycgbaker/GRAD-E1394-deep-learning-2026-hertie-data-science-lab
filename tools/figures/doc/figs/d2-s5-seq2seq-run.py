"""S5: the encoder-decoder, run step by step on "the court overturned the ban" -> "das Gericht hob das Verbot auf".

Encoder (row vectors): h_t = tanh(x_t W_xh + h_{t-1} W_hh + b_h), h_0 = 0; context c = h_5.
Decoder: s_0 = c, s_t = tanh(y_{t-1} W_ys + s_{t-1} W_ss + b_s), p_t = softmax(s_t W_o + b_o), y_t = argmax p_t.
d_x = 3, d_h = 4. The states are computed by a small random RNN (fixed seed): the cell shades are real.
The next-word probabilities are hand-specified (an untrained random RNN would not translate); each row sums to 1.
Each emitted word is fed back as the next input (dark arrow) until <eos> wins and generation stops.

v2 (Henry, 2026-11-26): the encoder panel stacks x_t W_xh above h_{t-1} W_hh; a 14th, last frame boxes c = h_5 in red,
'the bottleneck'.
Outputs: d2-s5-seq2seq-run-1.png ... -14.png (click-through, one canvas), d2-s5-seq2seq-run.gif, and the
finished picture d2-s5-seq2seq-run.png (= last frame).
Colours: W_xh / W_ys blue (input), W_hh / W_ss terracotta (recurrence), W_o ochre (output); states grey."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, TERRA, OCHRE, MUTED, INK, tint

NAME = "d2-s5-seq2seq-run"
SRC = ["the", "court", "overturned", "the", "ban"]
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf", "<eos>"]
VOCAB = ["das", "die", "Gericht", "hob", "auf", "Verbot", "Gesetz", "<eos>"]
# hand-specified next-word distributions p_t over VOCAB (rows sum to 1); greedy pick = TGT[t]
P = np.array([
    # das  die  Ger  hob  auf  Verb Ges  eos
    [.52, .21, .08, .03, .02, .05, .07, .02],   # after <bos>
    [.03, .02, .61, .04, .03, .11, .14, .02],   # after das
    [.16, .08, .03, .48, .09, .06, .05, .05],   # after Gericht
    [.57, .24, .02, .01, .04, .06, .04, .02],   # after hob
    [.02, .02, .07, .02, .05, .58, .22, .02],   # after das
    [.04, .03, .02, .03, .71, .02, .03, .12],   # after Verbot
    [.05, .03, .02, .02, .02, .02, .01, .83],   # after auf
])
assert np.allclose(P.sum(1), 1) and [VOCAB[i] for i in P.argmax(1)] == TGT

# ---- a small RNN with fixed random weights: the states drawn below are computed, not invented
rng = np.random.default_rng(32)
DX, DH = 3, 4
E_src = {w: rng.normal(0, 1.0, DX) for w in dict.fromkeys(SRC)}
W_xh, W_hh, b_h = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)
H = [np.zeros(DH)]
for w in SRC:
    H.append(np.tanh(E_src[w] @ W_xh + H[-1] @ W_hh + b_h))
C = H[-1]
E_tgt = {w: rng.normal(0, 1.0, DX) for w in ["<bos>"] + VOCAB}
W_ys, W_ss, b_s = rng.normal(0, 0.6, (DX, DH)), rng.normal(0, 0.45, (DH, DH)), rng.normal(0, 0.1, DH)
S_ = [C]
for w in ["<bos>"] + TGT[:-1]:
    S_.append(np.tanh(E_tgt[w] @ W_ys + S_[-1] @ W_ss + b_s))

# ---- layout (y grows downward)
CW, CH = 2800, 1400
Y_OUT, Y_S, Y_IN, Y_CAP = 670, 880, 1100, 1205
SC = 30                                    # state cell size
XE = [266 + 184 * k for k in range(5)]     # encoder columns
X0 = 92                                   # h_0
XC, SCC = 1320, 100                         # context c (bigger cells, with numbers)
XD = [1620 + 180 * k for k in range(7)]    # decoder columns
BUB = (1530, 25, 2770, 548)                # bubble chart x0, y0, x1, y1
FEED = "#8a8a8a"
GHOST = "#c4c4c4"


def tok(w):
    if w.startswith("<"):
        return rf"$\langle\mathrm{{{w[1:-1]}}}\rangle$"
    return rf"$\mathrm{{{w}}}$"


def btok(w):
    if w.startswith("<"):
        return rf"$\langle\mathbf{{{w[1:-1]}}}\rangle$"
    return rf"$\mathbf{{{w}}}$"


def shade(v):
    """tanh value in [-1, 1] -> grey: light for -1, dark for +1."""
    g = 0.94 - 0.62 * (v + 1) / 2
    return (g, g, g)


def strip(c, x, y, vals, S=SC, cur=False, muted=False, numbers=False, fs=15):
    n = len(vals)
    x0 = x - n * S / 2
    for j, v in enumerate(vals):
        fc = shade(v)
        if muted:
            fc = tuple(1 - 0.45 * (1 - np.array(fc)))
        c.ax.add_patch(Rectangle((x0 + j * S, y - S / 2), S, S, fc=fc, ec="#9a9a9a" if not muted else "#d0d0d0",
                                 lw=1.6, zorder=3))
        if numbers:
            col = "white" if fc[0] < 0.6 else INK
            c.text(x0 + j * S + S / 2, y, rf"${v:.2f}$", fs=fs, color=col, z=6)
    if cur:
        c.ax.add_patch(Rectangle((x0 - 3, y - S / 2 - 3), n * S + 6, S + 6, fc="none", ec=INK, lw=4.5, zorder=5))


def arr(c, p, q, color, lw=4.2, head=24, z=2, ls="-"):
    c.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                   shrinkA=0, shrinkB=0, zorder=z, ls=ls, joinstyle="miter"))


def ctext(c, x, y, pieces, fs=26, ha="left"):
    """Mathtext in coloured pieces, laid out left to right from x (data units)."""
    r = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    arts, widths = [], []
    for s, col in pieces:
        t = c.ax.text(x, y, s, fontsize=fs, color=col, ha="left", va="baseline", zorder=7)
        bb = t.get_window_extent(r)
        (a, _), (b, _) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        arts.append(t)
        widths.append(b - a)
    total = sum(widths)
    xx = x - total / 2 if ha == "center" else x
    for t, w in zip(arts, widths):
        t.set_x(xx)
        xx += w


def formula_panel(c, phase):
    """Top-left: the equations, the active one in black."""
    on = lambda p: INK if phase == p else GHOST                          # noqa: E731
    wc = lambda col, p: col if phase == p else tint(col, 0.35)           # noqa: E731
    y0, dy, x = 190, 86, 60
    ctext(c, x, y0, [(r"$\mathrm{encoder}\quad h_t = \tanh(x_t\,$", on("enc")), (r"$W_{xh}$", wc(BLUE, "enc")),
                     (r"$\,+\,h_{t-1}\,$", on("enc")), (r"$W_{hh}$", wc(TERRA, "enc")),
                     (r"$\,+\,b_h),\quad h_0 = 0$", on("enc"))])
    ctext(c, x, y0 + dy, [(r"$\mathrm{context}\quad c = h_5$", on("ctx"))])
    ctext(c, x, y0 + 2 * dy, [(r"$\mathrm{decoder}\quad s_t = \tanh(y_{t-1}\,$", on("dec")),
                              (r"$W_{ys}$", wc(BLUE, "dec")), (r"$\,+\,s_{t-1}\,$", on("dec")),
                              (r"$W_{ss}$", wc(TERRA, "dec")), (r"$\,+\,b_s),\quad s_0 = c$", on("dec"))])
    ctext(c, x, y0 + 3 * dy, [(r"$\mathrm{output}\quad\ \ p_t = \mathrm{softmax}(s_t\,$", on("dec")),
                              (r"$W_o$", wc(OCHRE, "dec")), (r"$\,+\,b_o),\quad y_t = \arg\max\ p_t$", on("dec"))])


def mat(c, x0, yc, M, S, fc_fn, name=None, ncol=INK, shape=None, hl=False):
    """Matrix of cells, left edge x0, vertically centred on yc; returns its width."""
    r, k = M.shape
    y0 = yc - r * S / 2
    for i in range(r):
        for j in range(k):
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc_fn(M[i, j]), ec="#8a8a8a", lw=1.4,
                                     zorder=3))
    if hl:
        c.ax.add_patch(Rectangle((x0 - 3, y0 - 3), k * S + 6, r * S + 6, fc="none", ec=INK, lw=4.0, zorder=5))
    if name:
        c.text(x0 + k * S / 2, yc - 72 - 3 * S / 2 + (3 - r) * 0, name, fs=22, color=ncol)
    if shape:
        c.text(x0 + k * S / 2, yc + 4 * S / 2 + 48, shape, fs=18, color=MUTED)
    return k * S


def enc_panel(c, t):
    """Fixed panel during encoding: step t as matrices with the real numbers' shades. v2 (Henry, 2026-11-26): the two
    products stacked, x_t W_xh above h_{t-1} W_hh (inputs and weights in aligned columns), summed, + b_h, tanh."""
    x0, y0, x1, y1 = BUB
    c.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=22",
                                  fc="white", ec="#8a8a8a", lw=3, zorder=2))
    ctext(c, (x0 + x1) / 2, y0 + 50, [(rf"$\mathrm{{step}}\ {t + 1}\mathrm{{:\ read}}\ $", INK),
                                       ("\u201c" + rf"$\mathit{{{SRC[t]}}}$" + "\u201d", INK)], fs=24, ha="center")
    S, op = 32, "#555555"
    wfc = lambda col, Wm: (lambda v: tint(col, 0.2 + 0.7 * min(abs(v) / np.abs(Wm).max(), 1)))   # noqa: E731
    afc = lambda v: shade(max(-1, min(1, v)))                                                      # noqa: E731

    def lab(xm, top, bot, name, ncol, shape):
        c.text(xm, top - 30, name, fs=21, color=ncol)
        c.text(xm, bot + 26, shape, fs=16, color=MUTED)

    yc1, yc2 = y0 + 178, y0 + 382                      # the two products, one above the other
    xa = x0 + 110                                       # column of the inputs (x_t, h_{t-1})
    xw = xa + 4 * S + 90                               # column of the weights (W_xh, W_hh)
    # row 1: x_t W_xh
    mat(c, xa, yc1, E_src[SRC[t]][None, :], S, afc)
    lab(xa + 3 * S / 2, yc1 - S / 2, yc1 + S / 2, rf"$x_{t + 1}$", INK, r"$1\times 3$")
    c.text(xw - 35, yc1, r"$\times$", fs=24, color=op)
    mat(c, xw, yc1, W_xh, S, wfc(BLUE, W_xh))
    lab(xw + 2 * S, yc1 - 1.5 * S, yc1 + 1.5 * S, r"$W_{xh}$", BLUE, r"$3\times 4$")
    # row 2: h_{t-1} W_hh
    mat(c, xa, yc2, H[t][None, :], S, afc)
    lab(xa + 2 * S, yc2 - S / 2, yc2 + S / 2, rf"$h_{t}$", INK, r"$1\times 4$")
    c.text(xw - 35, yc2, r"$\times$", fs=24, color=op)
    mat(c, xw, yc2, W_hh, S, wfc(TERRA, W_hh))
    lab(xw + 2 * S, yc2 - 2 * S, yc2 + 2 * S, r"$W_{hh}$", TERRA, r"$4\times 4$")
    c.text(xw - 35, (yc1 + yc2) / 2 + 4, r"$+$", fs=28, color=op)       # the two products are added
    # bracket round both, then + b_h, tanh, h_t
    xr = xw + 4 * S + 30
    ym = (yc1 + yc2) / 2
    c.ax.plot([xr, xr + 16, xr + 16, xr], [yc1 - 1.5 * S - 8, yc1 - 1.5 * S - 8, yc2 + 2 * S + 8,
                                           yc2 + 2 * S + 8], color=op, lw=2.4, zorder=3)
    c.ax.plot([xa - 18, xa - 34, xa - 34, xa - 18], [yc1 - 1.5 * S - 8, yc1 - 1.5 * S - 8, yc2 + 2 * S + 8,
                                                     yc2 + 2 * S + 8], color=op, lw=2.4, zorder=3)
    x = xr + 60
    c.text(x, ym, r"$+$", fs=26, color=op); x += 40
    mat(c, x, ym, b_h[None, :], S, lambda v: tint(MUTED, 0.2))
    lab(x + 2 * S, ym - S / 2, ym + S / 2, r"$b_h$", MUTED, r"$1\times 4$"); x += 4 * S
    c.text(x + 55, ym, r"$\longrightarrow$", fs=26, color=op)
    c.text(x + 55, ym - 38, r"$\tanh$", fs=22, color=ACT); x += 110
    mat(c, x, ym, H[t + 1][None, :], S, afc, hl=True)
    lab(x + 2 * S, ym - S / 2 - 8, ym + S / 2 + 4, rf"$h_{t + 1}$", INK, r"$1\times 4$")


def ctx_panel(c):
    x0, y0, x1, y1 = BUB
    c.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=22",
                                  fc="white", ec="#8a8a8a", lw=3, zorder=2))
    ctext(c, (x0 + x1) / 2, y0 + 62, [(r"$\mathrm{the\ context}\ c = h_5$", INK)], fs=24, ha="center")
    strip(c, (x0 + x1) / 2, y0 + 225, C, S=170, numbers=True, fs=26)
    c.text((x0 + x1) / 2, y0 + 345, r"$1\times 4\mathrm{:\ the\ whole\ sentence\ as\ four\ numbers}$", fs=22,
           color=MUTED)
    c.text((x0 + x1) / 2, y0 + 420, r"$\mathrm{all\ the\ decoder\ will\ ever\ see\ of\ the\ source}$", fs=22,
           color=INK)


def bubble(c, t, stop=False):
    """Fixed panel: p_t over the toy vocabulary; its tail points at the current output word."""
    x0, y0, x1, y1 = BUB
    c.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=22",
                                  fc="white", ec="#8a8a8a", lw=3, zorder=2))
    xt = XD[t]
    bx = min(max(xt, x0 + 70), x1 - 70)
    c.ax.add_patch(Polygon([(bx - 34, y1 - 2), (bx + 34, y1 - 2), (xt, Y_OUT - 52)], closed=True,
                           fc="white", ec="none", zorder=3))
    c.ax.plot([bx - 34, xt, bx + 34], [y1 - 1.5, Y_OUT - 52, y1 - 1.5], color="#8a8a8a", lw=3, zorder=3,
              solid_joinstyle="miter")
    wr = TGT[t] if TGT[t][0] != "<" else None
    ctext(c, (x0 + x1) / 2, y0 + 62, [(rf"$p_{t + 1} = P(y_{t + 1} \mid y_{{<{t + 1}}},\ c)$", INK)]
          + ([(r"$\mathrm{:\ write}\ $", INK), ("\u201c" + rf"$\mathit{{{wr}}}$" + "\u201d", INK)] if wr else []),
          fs=24, ha="center")
    xl, xb, L, rh = x0 + 250, x0 + 270, 760, 50
    win = int(P[t].argmax())
    for i, w in enumerate(VOCAB):
        yy = y0 + 118 + i * rh
        hot = i == win
        c.text(xl, yy, btok(w) if hot else tok(w), fs=22, ha="right", color=INK if hot else "#555555")
        c.ax.add_patch(Rectangle((xb, yy - 17), L * P[t, i], 34, fc="#3a3a3a" if hot else "#cfcfcf",
                                 ec="none", zorder=3))
        c.text(xb + L * P[t, i] + 14, yy, rf"${P[t, i]:.2f}$", fs=19, ha="left",
               color=INK if hot else "#8a8a8a")
    if stop:
        c.text(x1 - 40, y0 + 118 + 7 * rh, r"$\mathrm{stop}$", fs=24, ha="right", color=INK)


def progress(c, k):
    steps = ["encode", "context", "decode", "stop at <eos>"]
    n, w = len(steps), 420
    x0, y = CW / 2 - n * w / 2, CH - 95
    for i, lab in enumerate(steps):
        on, done = i == k, i < k
        col = "#4a4a4a" if on else ("#9a9a9a" if done else "#d9d9d9")
        c.ax.add_patch(Rectangle((x0 + i * w + 8, y), w - 16, 14, fc=col, ec="none", zorder=2))
        c.ax.text(x0 + i * w + w / 2, y + 50, f"{i + 1}  {lab}", fontsize=17, ha="center", va="center",
                  color=INK if on else "#9a9a9a", fontweight="bold" if on else "normal", family="DejaVu Sans")


def bottleneck(c):
    """Last frame (Henry, 2026-11-26): the context c ringed in red again, as in the context frame: the bottleneck."""
    c.ax.add_patch(FancyBboxPatch((XC - 2 * SCC - 9, Y_S - SCC / 2 - 9), 4 * SCC + 18, SCC + 18,
                                  boxstyle="round,pad=0,rounding_size=10", fc="none", ec="#ef7f7a", lw=5, zorder=9))
    c.text(XC, Y_S + SCC / 2 + 76, r"$\mathrm{the\ bottleneck}$", fs=24, color="#b3302f", z=9)


def draw(phase, k):
    """phase 'enc': encoder has read k tokens (1..5); 'ctx': context shown; 'dec': decoder step k (0..6) done."""
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    enc_n = k if phase == "enc" else 5
    dec_n = k + 1 if phase == "dec" else 0
    mut_enc = phase == "dec"
    formula_panel(c, phase)
    if phase == "enc":
        enc_panel(c, k - 1)
    elif phase == "ctx":
        ctx_panel(c)

    # ---- encoder
    ecol = lambda col: tint(col, 0.4) if mut_enc else col                   # noqa: E731
    strip(c, X0, Y_S, H[0], muted=True)
    c.text(X0, Y_S + 52, r"$h_0 = 0$", fs=20, color=MUTED)
    prev = X0
    for t in range(5):
        x = XE[t]
        read = t < enc_n
        cur = phase == "enc" and t == enc_n - 1
        c.text(x, Y_IN, tok(SRC[t]), fs=22, color=(INK if not mut_enc else "#9a9a9a") if read else "#b8b8b8")
        if read:
            arr(c, (x, Y_IN - 30), (x, Y_S + SC / 2 + 6), ecol(BLUE))
            arr(c, (prev + 2 * SC + 4, Y_S), (x - 2 * SC - 6, Y_S), ecol(TERRA))
            strip(c, x, Y_S, H[t + 1], cur=cur, muted=mut_enc)
            c.text(x - 2 * SC + 2, Y_S - 46, rf"$h_{t + 1}$", fs=22, ha="left",
                   color="#9a9a9a" if mut_enc else INK)
        prev = x
    c.text((XE[0] + XE[-1]) / 2, Y_CAP, r"$\mathrm{encoder\ reads\ the\ source}$", fs=24, color=MUTED)

    # ---- context
    if phase in ("ctx", "dec"):
        arr(c, (XE[-1] + 2 * SC + 4, Y_S), (XC - 2 * SCC - 6, Y_S), ecol(TERRA))
        strip(c, XC, Y_S, C, S=SCC, cur=phase == "ctx", numbers=True, fs=16)
        c.text(XC, Y_S - SCC / 2 - 34, r"$c = h_5$", fs=26, color=INK)
        c.text(XC, Y_S + SCC / 2 + 34, r"$\mathrm{context}$", fs=22, color=MUTED)
        if phase == "ctx":                         # the bottleneck, ringed in red
            c.ax.add_patch(FancyBboxPatch((XC - 2 * SCC - 20, Y_S - SCC / 2 - 20), 4 * SCC + 40, SCC + 40,
                                          boxstyle="round,pad=0,rounding_size=16", fc="none", ec="#ef7f7a", lw=5,
                                          zorder=9))
            c.text(XC + 2 * SCC + 34, Y_S + SCC / 2 + 40, r"$\mathrm{the\ bottleneck}$", fs=22, color="#b3302f",
                   ha="left", z=9)

    # ---- decoder
    if phase == "dec":
        c.text((XD[0] + XD[-1]) / 2, Y_CAP, r"$\mathrm{decoder\ writes,\ one\ word\ at\ a\ time}$", fs=24,
               color=MUTED)
        prev, prev_r = XC, 2 * SCC
        for t in range(dec_n):
            x = XD[t]
            cur = t == dec_n - 1
            inp = "<bos>" if t == 0 else TGT[t - 1]
            c.text(x, Y_IN, tok(inp), fs=23, color=INK)
            arr(c, (x, Y_IN - 30), (x, Y_S + SC / 2 + 6), BLUE)
            arr(c, (prev + prev_r + 4, Y_S), (x - 2 * SC - 6, Y_S), TERRA)
            strip(c, x, Y_S, S_[t + 1], cur=cur)
            c.text(x - 2 * SC + 2, Y_S - 46, rf"$s_{t + 1}$", fs=22, ha="left")
            arr(c, (x, Y_S - SC / 2 - 6), (x, Y_OUT + 30), OCHRE)
            c.text(x, Y_OUT, btok(TGT[t]) if cur else tok(TGT[t]), fs=24, color=INK)
            if t > 0:                              # the previous output is written down into THIS step's input
                arr(c, (XD[t - 1] + 20, Y_OUT + 28), (x - 20, Y_IN - 32), INK if cur else FEED,
                    lw=4.2 if cur else 2.4, head=26 if cur else 20, z=4)
            prev, prev_r = x, 2 * SC
        bubble(c, dec_n - 1, stop=dec_n == 7)
    # the step strip under the figure is gone: the slide text names the phase (2026-11-23)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    states = [("enc", k) for k in range(1, 6)] + [("ctx", 0)] + [("dec", k) for k in range(7)] + [("bot", 6)]
    durs = [1300] * 5 + [2200] + [1900] * 6 + [2600, 4500]
    frames = []
    for i, st in enumerate(states, 1):
        c = draw("dec", 6) if st[0] == "bot" else draw(*st)
        if st[0] == "bot":
            bottleneck(c)
        c.fig.savefig(f"{OUT}/{NAME}-{i}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    cl = draw("dec", 6)
    bottleneck(cl)
    cl.save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print("c =", np.round(C, 2), "| frames", len(frames))
