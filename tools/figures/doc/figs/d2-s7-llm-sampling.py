"""S7 LLMs: sampling. One fixed set of logits for the next token after "the court overturned the",
turned into probabilities at four temperatures (p = softmax(z / tau)), then cut by top-k and top-p,
then sampled for real.

Toy vocabulary: the 8 candidate tokens (a real model has ~150,000; top-k / top-p then cut off thousands).
Every bar is computed here from the logits Z. Top-k (k = 3) and top-p (p = 0.8) are applied at tau = 1 and the
kept probabilities renormalised. The six continuations are numpy draws (seed 7) from the tau = 0.2 and tau = 1.5
distributions. Shown values are rounded to 2 decimals.

One idea per figure (S8 "Choosing the token"): the temperature row is one figure, and the tail cuts and the samples
are a second figure whose frames are single panels on one canvas. No titles, formulas, notes or step strips in the
figures: the slides carry them.
Frames, temperature: 1 logits; 2 tau = 1 (plain softmax); 3 tau = 0.7; 4 tau = 0.2 (nearly greedy); 5 tau = 1.5
(flatter); a temperature not yet shown is a grey panel with a visible ??? placeholder.
Frames, the tail (d2-s7-llm-sampling-tail-1..4): 1 tau = 1, before any cut; 2 top-k; 3 top-p; 4 three samples at
low and at high temperature.
Outputs: d2-s7-llm-sampling-1.png ... -5.png, .gif, static .png/.svg (= frame 5), cropped to one box;
d2-s7-llm-sampling-tail-1..4.png, .gif, .png/.svg. (The old frames -6..-8 are no longer written.)"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, TEAL, BLUE, TERRA, GHOST, BAR, DARK, TT, txt, token,
                              width, rbox, hbars, render, softmax, tint)
from d2_s8_figtools import render_trim

NAME = "d2-s7-llm-sampling"
CTX = "the court overturned the"
W = ["ban", "decision", "ruling", "law", "verdict", "order", "policy", "appeal"]
Z = np.array([2.0, 1.1, 0.8, 0.5, 0.1, -0.1, -0.6, -1.0])
TS = [0.2, 0.7, 1.0, 1.5]
P = {T: softmax(Z, T) for T in TS}
K = 3
TOP_P = 0.8
p1 = P[1.0]
keep_k = np.zeros(8, bool)
keep_k[np.argsort(-p1)[:K]] = True
pk = np.where(keep_k, p1, 0) / p1[keep_k].sum()
cum = np.cumsum(p1)                              # W is sorted by probability already
n_p = int(np.searchsorted(cum, TOP_P) + 1)       # smallest prefix with cumulative mass >= TOP_P
keep_p = np.arange(8) < n_p
pp = np.where(keep_p, p1, 0) / p1[keep_p].sum()
# real draws; the seed is the first one whose three T = 1.5 draws differ (to show the spread on one slide;
# any seed gives three "ban" at T = 0.2 with probability 0.99^3 = 0.97)
for SEED in range(1000):
    rng = np.random.default_rng(SEED)
    SAMPLES = {T: [W[i] for i in rng.choice(8, size=3, p=P[T])] for T in (0.2, 1.5)}
    if len(set(SAMPLES[1.5])) == 3:
        break

CW, CH = 2900, 1620
PW = 548                                          # row-1 panel width
X1 = [40 + PW * i + 10 * i for i in range(5)]     # row-1 panel left edges
Y1, H1 = 200, 600
Y2, H2 = 860, 610
X2 = [40, 900, 1760]                              # row-2 panel left edges
W2 = [830, 830, 1100]
STEPS = ["logits", r"$\tau = 1$", r"$\tau = 0.7$", r"$\tau = 0.2$", r"$\tau = 1.5$", "top-k", "top-p", "samples"]
RH = 56


def panel(c, x, y, w, h, title, sub=None, on=True):
    rbox(c, x, y, w, h, ec="#8a8a8a" if on else "#e2e2e2", fc="white", lw=3, r=20, z=2)
    txt(c, x + w / 2, y + 52, title, fs=28, color=INK if on else GHOST)
    if sub:
        txt(c, x + w / 2, y + 98, sub, fs=20, color=MUTED if on else GHOST)
    if not on:                                      # a panel to be filled on a later click
        txt(c, x + w / 2, y + h / 2 + 30, "???", fs=34, color=GHOST)


def logits_panel(c):
    x, y = X1[0], Y1
    panel(c, x, y, PW, H1, r"logits $z$", "scores from the model")
    x0 = x + 300                                   # zero line
    sc = 75
    for i, (w, z) in enumerate(zip(W, Z)):
        yy = y + 160 + i * RH
        txt(c, x + 175, yy, w, fs=22, ha="right", color="#555555")
        c.ax.add_patch(Rectangle((x0 + min(0, z) * sc, yy - 17), abs(z) * sc, 34, fc=BAR, ec="none", zorder=3))
        txt(c, x0 + max(z, 0) * sc + 12, yy, f"{z:.1f}", fs=19, ha="left", color="#8a8a8a")
    c.ax.plot([x0, x0], [y + 125, y + 160 + 7 * RH + 30], color="#8a8a8a", lw=2, zorder=4)


def temp_panel(c, k, T):
    x = X1[k]
    panel(c, x, Y1, PW, H1, rf"$\tau = {T:g}$", {0.2: "sharper: nearly greedy", 0.7: "sharper", 1.0: "plain softmax",
                                              1.5: "flatter"}[T])
    hbars(c, x + 10, Y1 + 160, W, P[T], L=270, rh=RH, bh=32, fs=22, vfs=19, label_w=175)


def cut_panel(c, k, kind, x=None, w=None, Y2=Y2):
    x, w = (X2[k] if x is None else x), (W2[k] if w is None else w)
    if kind == "none":                              # tau = 1, before any cut
        panel(c, x, Y2, w, H2, r"$\tau = 1$", "before any cut")
        hbars(c, x + 10, Y2 + 195, W, p1, L=300, rh=48, bh=30, fs=21, vfs=18, label_w=175)
        xo = x + w - 230
        txt(c, xo + 110, Y2 + 195 - 48, "sum", fs=18, color=MUTED)
        for i in range(8):
            txt(c, xo + 110, Y2 + 195 + i * 48, f"{cum[i]:.2f}", fs=18, color="#8a8a8a")
        return
    if kind == "k":
        panel(c, x, Y2, w, H2, rf"top-$k$, $k = {K}$", "keep the 3 most probable")
        p, keep = pk, keep_k
    else:
        panel(c, x, Y2, w, H2, rf"top-$p$, $p = {TOP_P:g}$", r"keep the top tokens until their sum $\geq 0.8$")
        p, keep = pp, keep_p
    ghost = {i for i in range(8) if not keep[i]}
    y0 = Y2 + 195
    rh = 48
    hbars(c, x + 10, y0, W, p, L=300, rh=rh, bh=30, fs=21, vfs=18, label_w=175, ghost=ghost)
    txt(c, x + 185 + 150, y0 - 48, "renormalised", fs=18, color=MUTED)
    # the original T = 1 values, for comparison
    xo = x + w - (230 if kind == "p" else 90)
    txt(c, xo, y0 - 48, r"$\tau = 1$", fs=18, color=MUTED)
    for i in range(8):
        txt(c, xo, y0 + i * rh, f"{p1[i]:.2f}", fs=18, color="#b0b0b0" if i in ghost else "#8a8a8a")
    if kind == "p":
        txt(c, xo + 110, y0 - 48, "sum", fs=18, color=MUTED)
        for i in range(8):
            txt(c, xo + 110, y0 + i * rh, f"{cum[i]:.2f}", fs=18, color=INK if i == n_p - 1 else "#b0b0b0")
    yc = y0 + (n_p if kind == "p" else K) * rh - rh / 2
    c.ax.plot([x + 30, x + w - 30], [yc, yc], color=TERRA, lw=2.6, ls=(0, (6, 4)), zorder=5)
    txt(c, x + 560, yc - 2, "cut", fs=20, color=TERRA, ha="center", bbox=dict(fc="white", ec="none", pad=2))


def samples_panel(c, x=None, w=None, Y2=Y2):
    x, w = (X2[2] if x is None else x), (W2[2] if w is None else w)
    panel(c, x, Y2, w, H2, "three samples each", "same logits, same prompt")
    for col, T in enumerate((0.2, 1.5)):
        xc = x + 30 + col * 545
        y = Y2 + 190
        txt(c, xc, y, rf"$\tau = {T:g}$", fs=26, ha="left")
        for s in SAMPLES[T]:
            y += 90
            txt(c, xc, y, "... overturned the", fs=23, ha="left", color="#555555")
            xw = xc + width(c, "... overturned the", 23) + 14
            tw = width(c, s, 23) + 28
            token(c, xw + tw / 2, y, tw, s, kind="out", fs=23, h=48)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    # no title, formula, context line or step strip: the slide carries them
    logits_panel(c)
    order = {1.0: 2, 0.7: 3, 0.2: 4, 1.5: 5}       # frame in which each temperature appears
    for k, T in enumerate(TS, start=1):
        if f >= order[T]:
            temp_panel(c, k, T)
        else:
            panel(c, X1[k], Y1, PW, H1, rf"$\tau = {T:g}$", on=False)
    return c


TW, TH = 1180, 690                                  # the tail figure: one panel at a time, one canvas


def draw_tail(f):
    c = Canvas(TW, TH)
    c.fig.canvas.draw()
    x, w, y = 40, TW - 80, 40
    if f == 4:
        samples_panel(c, x=x, w=w, Y2=y)
    else:
        cut_panel(c, 0, {1: "none", 2: "k", 3: "p"}[f], x=x, w=w, Y2=y)
    return c


if __name__ == "__main__":
    render_trim(NAME, draw, list(range(1, 6)), 2400, hold=5000)
    render(NAME + "-tail", draw_tail, [1, 2, 3, 4], 2800, hold=5000)
    for T in TS:
        print(T, P[T].round(2))
    print("top-k", pk.round(2), "top-p n", n_p, pp.round(2), SAMPLES)
