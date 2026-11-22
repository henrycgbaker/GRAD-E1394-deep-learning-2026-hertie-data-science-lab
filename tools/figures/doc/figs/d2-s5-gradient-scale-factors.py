"""S5: the gradient-scale plot (d2-s5-gradient-scale.py: 0.9 and 1.1 only) widened, then tested on real RNNs.
  d2-s5-gradient-scale-factors-1.png  factor^(T-k) for 0.9 and 1.1 (the slide's two cases) on the wider axes
  d2-s5-gradient-scale-factors-2.png  + 0.5, 0.8, 1.0, 1.25, 2 over 0-100 steps; band = "usable" (1/100 to 100)
  d2-s5-gradient-scale-factors.png    = frame 2;  d2-s5-gradient-scale-factors.gif plays 1 -> 2
  d2-s5-gradient-scale-factors-sim.png  simulation: random tanh RNNs, d_h = 32, h_t = tanh(x_t W_xh + h_{t-1} W_hh),
        W_hh = s * (random orthogonal matrix), so EVERY direction is scaled by s and a linear RNN would give exactly
        s^(T-k) (compare frame 2). Solid = measured size (largest singular value) of d h_T / d h_k, median over 50 seeds,
        band = middle half. x_t ~ N(0, I), W_xh ~ N(0, 1/d_x): the inputs keep the units in tanh's bending range.
        Below 1 it vanishes faster than s^(T-k) (tanh' < 1 adds its own shrink); above 1 tanh saturation tames the
        explosion: 1.1 and 1.5 still vanish, 2 is roughly flat, 4 grows far slower than 4^(T-k).
Blue = factor below 1 (vanishing), terracotta = above 1 (exploding), darker = further from 1; grey = exactly 1."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from plot_style import arrow_axes, LW, GREY
from d2_common import OUT, BLUE, TERRA, MUTED, mtick, tint


def shade(hexcol, f):
    """Blend a colour towards black: f = 0 unchanged, f = 1 black."""
    h = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)])
    return "#%02x%02x%02x" % tuple((h * (1 - f)).astype(int))


COL = {0.5: shade(BLUE, 0.55), 0.8: shade(BLUE, 0.28), 0.9: BLUE, 1.0: GREY,
       1.1: TERRA, 1.25: shade(TERRA, 0.2), 1.5: shade(TERRA, 0.3), 2: shade(TERRA, 0.45), 4: shade(TERRA, 0.62)}


def new_axes():
    fig = plt.figure(figsize=(8.6, 5.0), dpi=150)
    ax = fig.add_axes([0.14, 0.17, 0.70, 0.76])       # fixed: every frame puts the axes on the same pixels
    return fig, ax


def save_fixed(fig, stem):
    fig.savefig(os.path.join(OUT, f"{stem}.svg"), facecolor="white")
    fig.savefig(os.path.join(OUT, f"{stem}.png"), dpi=250, facecolor="white")
    plt.close(fig)


def log_ticks(lo, hi, step):
    e = list(range(lo, hi + 1, step))
    return [10.0 ** k for k in e], [r"$1$" if k == 0 else rf"$10^{{{k}}}$" for k in e]


# ---------------- (a) analytic: factor^steps
n = np.arange(0, 101)
YLO, YHI = 1e-12, 1e12
FACTORS = [0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2]


def analytic(shown, stem):
    fig, ax = new_axes()
    ax.axhspan(1e-2, 1e2, color="#efefef", zorder=0, lw=0)
    ax.text(70, 12, r"$\mathrm{usable}$", fontsize=17, color=MUTED, va="center")
    ax.axhline(1, color=GREY, lw=1.6, ls=(0, (4, 3)), zorder=1)
    for a in FACTORS:
        if a not in shown or a == 1.0:
            continue
        y = a ** n.astype(float)
        ax.plot(n, np.clip(y, YLO / 10, YHI * 10), color=COL[a], lw=LW, zorder=3, clip_on=True)
        if YLO <= y[-1] <= YHI:
            ax.text(102, y[-1], rf"$\times {a:g}$", fontsize=19, color=COL[a], va="center")
        else:                                           # leaves the plot: label where it exits
            k = np.argmax((y < YLO) | (y > YHI))
            ax.text(k + 2, YLO * 4 if y[-1] < YLO else YHI / 4, rf"$\times {a:g}$", fontsize=19, color=COL[a],
                    va="center")
    if 1.0 in shown:
        ax.text(102, 1, r"$\times 1$", fontsize=19, color=MUTED, va="center")
    yt, yl = log_ticks(-12, 12, 4)
    arrow_axes(ax, (0, 100), (YLO, YHI), xticks=[0, 20, 40, 60, 80, 100], yticks=yt, log_y=True,
               xticklabels=mtick([0, 20, 40, 60, 80, 100]), yticklabels=yl,
               xlabel=r"$\mathrm{steps\ back}\ \ T-k$", ylabel=r"$\mathrm{factor}^{\,T-k}$")
    ax.minorticks_off()
    save_fixed(fig, stem)


analytic({0.9, 1.1}, "d2-s5-gradient-scale-factors-1")
analytic(set(FACTORS), "d2-s5-gradient-scale-factors-2")
analytic(set(FACTORS), "d2-s5-gradient-scale-factors")
ims = [Image.open(os.path.join(OUT, f"d2-s5-gradient-scale-factors-{i}.png")).convert("RGB") for i in (1, 2)]
ims = [im.resize((1400, round(1400 * im.height / im.width)), Image.LANCZOS) for im in ims]
ims[0].save(os.path.join(OUT, "d2-s5-gradient-scale-factors.gif"), save_all=True, append_images=ims[1:],
            duration=[2200, 4500], loop=0, optimize=True)

# ---------------- (b) simulation: random tanh RNNs
D, N, BURN, SEEDS = 32, 100, 50, 50
SCALES = [0.5, 0.9, 1.0, 1.1, 1.5, 2, 4]


def grad_norms(s, seed):
    """||d h_T / d h_{T-m}|| (spectral norm) for m = 0..N, one random tanh RNN with W_hh = s * orthogonal."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    W_hh, W_xh = s * Q, rng.standard_normal((D, D)) / np.sqrt(D)
    h, hs = np.zeros(D), []
    for _ in range(BURN + N):                           # burn-in so the state is typical, not h_0 = 0
        h = np.tanh(rng.standard_normal(D) @ W_xh + h @ W_hh)
        hs.append(h)
    hs = hs[BURN:]
    P, out = np.eye(D), [1.0]
    for m in range(1, N + 1):                           # one step back: d h_j / d h_{j-1} = W_hh diag(1 - h_j^2)
        P = (W_hh * (1 - hs[N - m] ** 2)[None, :]) @ P
        out.append(np.linalg.norm(P, 2))
    return np.array(out)


fig, ax = new_axes()
SLO, SHI = 1e-26, 1e20
ax.axhline(1, color=GREY, lw=1.6, ls=(0, (4, 3)), zorder=1)
m = np.arange(N + 1)
for s in SCALES:
    R = np.array([grad_norms(s, k) for k in range(SEEDS)])
    med, lo, hi = np.median(R, 0), np.percentile(R, 25, 0), np.percentile(R, 75, 0)
    ax.fill_between(m, np.clip(lo, SLO / 10, SHI * 10), np.clip(hi, SLO / 10, SHI * 10), color=tint(COL[s], 0.25),
                    lw=0, zorder=2)
    ax.plot(m, np.clip(med, SLO / 10, SHI * 10), color=COL[s], lw=LW, zorder=3)
    y = med[-1]
    if SLO <= y <= SHI:
        ax.text(102, y, rf"${s:g}$", fontsize=19, color=COL[s], va="center")
    else:
        k = np.argmax((med < SLO) | (med > SHI))
        ax.text(k + 1.5, SLO * 60, rf"${s:g}$", fontsize=19, color=COL[s], va="center")
    print(f"s={s:g}: median at 10, 40, 100 steps back = {med[10]:.1e}, {med[40]:.1e}, {med[100]:.1e}")
ax.text(102, 3e17, r"$W_{hh}\ \mathrm{scale}$", fontsize=17, color=MUTED, va="center")
yt, yl = log_ticks(-20, 20, 10)
arrow_axes(ax, (0, 100), (SLO, SHI), xticks=[0, 20, 40, 60, 80, 100], yticks=yt, log_y=True,
           xticklabels=mtick([0, 20, 40, 60, 80, 100]), yticklabels=yl,
           xlabel=r"$\mathrm{steps\ back}\ \ T-k$", ylabel=r"$\|\partial h_T / \partial h_k\|$")
ax.minorticks_off()
save_fixed(fig, "d2-s5-gradient-scale-factors-sim")
