"""S5: why scaled dot-product attention divides by sqrt(d_k).
(a) Dot products q . k of random unit-variance vectors: their spread grows like sqrt(d_k) (measured sd printed:
    about 2, 8 and 22.6 at d_k = 4, 64, 512).  Divided by sqrt(d_k), all three have sd 1.  Each histogram is scaled
    to the same peak height so only the WIDTH is compared.
(b) What the softmax does with scores of that spread: the same 8 scores at sd 1, 8 and 22.6.  At sd 1 the
    weights are a real mixture; at sd 8 or 22.6 they are (almost) one-hot.  Beside each: the size of the softmax
    gradient ||d alpha / d s|| (Frobenius norm of diag(alpha) - alpha alpha^T), near zero once one-hot: the
    weights can no longer be changed by training.
(c) Summary (redrawn from the earlier figure "Average largest attention weight over 16 random keys"): the
    average largest weight over 16 random keys against d_k, unscaled (terracotta) and scaled (plum).
Colours: unscaled = terracotta, scaled = plum (the attention-weight colour).  All numbers computed here, seeded.
Writes d2-s5-sqrt-dk-1..8.png, d2-s5-sqrt-dk.gif, d2-s5-sqrt-dk.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from plot_style import arrow_axes
from d2_s5_attn_common import Anim, AC, TERRA, INK, MUTED, DARK, W, tint, softmax

rng = np.random.default_rng(7)
DKS = [4, 64, 512]
N = 200000
dots = {}
for d in DKS:                      # in chunks, to keep memory small
    dots[d] = np.concatenate([(rng.standard_normal((20000, d)) * rng.standard_normal((20000, d))).sum(1)
                              for _ in range(N // 20000)])
SD = {d: dots[d].std() for d in DKS}
UNS = {4: tint(TERRA, 0.6), 64: tint(TERRA, 0.8), 512: TERRA}
SCL = {4: tint(AC, 0.6), 64: tint(AC, 0.8), 512: AC}

z = np.random.default_rng(19).standard_normal(8)      # the 8 scores (own seed)
z = (z - z.mean()) / z.std()
SPREADS = [1.0, 8.0, SD[512]]
ROWLAB = [r"$\mathrm{sd}\ 1$:  " + W("scaled"), r"$\mathrm{sd}\ 8$:  $d_k = 64$",
          rf"$\mathrm{{sd}}\ {SD[512]:.1f}$:  $d_k = 512$"]


def grad_norm(s):
    a = softmax(s)
    J = np.diag(a) - np.outer(a, a)
    return np.linalg.norm(J)


WTS = [softmax(z * sp) for sp in SPREADS]
GN = [grad_norm(z * sp) for sp in SPREADS]

# (c) average largest weight over 16 random keys
CD = 2 ** np.arange(10)
big_u, big_s = [], []
for d in CD:
    q = rng.standard_normal((3000, 1, d))
    k = rng.standard_normal((3000, 16, d))
    s = (q * k).sum(-1)
    big_u.append(softmax(s).max(1).mean())
    big_s.append(softmax(s / np.sqrt(d)).max(1).mean())

WD, HT = 2500, 1150
FS_T = 21


def hist_line(ax, x, color, lw=3.0, fill=True, z=3):
    sd = x.std()
    bins = np.arange(-4.2 * sd, 4.2 * sd + 1e-9, sd / 5)
    h, e = np.histogram(x, bins=bins)
    h = h / h.max()
    xs = np.repeat(e, 2)[1:-1]
    ys = np.repeat(h, 2)
    if fill:
        ax.fill_between(xs, ys, color=color, alpha=0.18, lw=0, zorder=z)
    ax.plot(xs, ys, color=color, lw=lw, zorder=z + 1)


def panel_a(c, shown, u):
    """shown: how many d_k histograms; u in [0, 1]: how far the division by sqrt(d_k) has gone."""
    ax = c.fig.add_axes([0.04, 0.16, 0.28, 0.64])
    ax.patch.set_alpha(0)
    arrow_axes(ax, (-75, 75), (0, 1.55), xticks=[-60, -30, 0, 30, 60], yticks=[],
               xticklabels=[f"${v}$" for v in (-60, -30, 0, 30, 60)], fs_tick=18)
    ax.set_xlabel(r"$q \cdot k$" if u == 0 else r"$q \cdot k\, /\, \sqrt{d_k}$", fontsize=24)
    for i, d in enumerate(DKS[:shown]):
        f = 1 + u * (np.sqrt(d) - 1)
        if u > 0:
            hist_line(ax, dots[d], tint(UNS[d], 0.35), lw=1.6, fill=False, z=1)
        hist_line(ax, dots[d] / f, UNS[d] if u == 0 else SCL[d], z=3 + i)
        sd_now = SD[d] / f
        col = UNS[d] if u == 0 else SCL[d]
        ax.text(-72, 1.48 - i * 0.12, rf"$d_k = {d}$:   $\mathrm{{sd}} = {sd_now:.1f}$", fontsize=20, color=col,
                ha="left", va="center")
    c.text(0.18 * WD, 130, W("dot products of random vectors"), fs=FS_T)
    if shown == 3 and u == 0:
        ax.text(72, 1.48, W("sd grows like") + r" $\sqrt{d_k}$", fontsize=19, color=DARK, ha="right", va="center")
    if u == 1:
        ax.text(72, 1.48, r"$\div \sqrt{d_k}$:  " + W("all sd 1"), fontsize=19, color=AC, ha="right", va="center")


def panel_b(c, rows):
    c.text(0.535 * WD, 130, W("softmax of 8 scores"), fs=FS_T)
    c.text(0.68 * WD, 130, W("gradient"), fs=FS_T)
    for r in range(3):
        y0 = 0.62 - r * 0.215
        ax = c.fig.add_axes([0.455, y0, 0.17, 0.17])
        ax.set_xlim(-0.7, 7.7)
        ax.set_ylim(0, 1.08)
        ax.axis("off")
        ax.plot([-0.6, 7.6], [0, 0], color="#bbbbbb", lw=1.6)
        ypix = (1 - y0 - 0.085) * HT
        c.text(0.45 * WD, ypix - 8, ROWLAB[r], fs=19, color=INK if r < rows else "#d0d0d0", ha="right")
        if r >= rows:
            for j in range(8):
                ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                    (j - 0.35, 0), 0.7, 0.06, fc="#fbfbfb", ec="#dddddd", lw=1, ls=(0, (3, 3))))
            continue
        w = WTS[r]
        ax.bar(range(8), w, width=0.7, color=tint(AC, 0.75), zorder=3)
        jm = int(w.argmax())
        ax.text(jm, w[jm] + 0.04, f"${w[jm]:.2f}$", ha="center", va="bottom", fontsize=17, color=AC)
        gx = c.fig.add_axes([0.645, y0 + 0.03, 0.07, 0.09])
        gx.set_xlim(0, 0.5)
        gx.set_ylim(0, 1)
        gx.axis("off")
        gx.barh(0.5, GN[r], height=0.55, color="#8a8a8a")
        gx.plot([0, 0], [0.1, 0.9], color="#555555", lw=1.6)
        gx.text(GN[r] + 0.02, 0.5, f"${GN[r]:.2f}$", va="center", ha="left", fontsize=18, color=INK)
        m = w.max()
        desc = W("a real mixture") if m < 0.9 else (W("almost one-hot") if m < 0.99 else W("one-hot"))
        c.text(0.45 * WD, ypix + 40, desc, fs=17, color=MUTED, ha="right")


def panel_c(c, show):
    c.text(0.88 * WD, 130, W("largest of 16 weights"), fs=FS_T, color=INK if show else "white")
    if not show:
        return
    ax = c.fig.add_axes([0.79, 0.16, 0.18, 0.64])
    lx = np.log2(CD)
    ax.axvline(6, color="#c8c8c8", lw=1.6, zorder=1)
    ax.axhline(1 / 16, color="#808080", lw=1.8, ls=(0, (4, 3)), zorder=1)
    ax.plot(lx, big_u, color=TERRA, lw=3.4, marker="o", ms=6, zorder=3)
    ax.plot(lx, big_s, color=AC, lw=3.4, marker="o", ms=6, zorder=3)
    arrow_axes(ax, (-0.3, 9.4), (0, 1.0), xticks=[0, 3, 6, 9], yticks=[0, 0.5, 1],
               xticklabels=[r"$1$", r"$8$", r"$64$", r"$512$"], yticklabels=[r"$0$", r"$0.5$", r"$1$"],
               xlabel=r"$d_k$", fs_tick=18, fs_label=24)
    ax.text(4.6, big_u[5] + 0.05, W("unscaled"), color=TERRA, fontsize=19, ha="right", va="bottom")
    ax.text(9.4, big_s[-1] + 0.05, r"$\div \sqrt{d_k}$", color=AC, fontsize=21, ha="right", va="bottom")
    ax.text(9.4, 1 / 16 + 0.02, W("uniform"), color="#808080", fontsize=16, ha="right", va="bottom")


def frame(n_hist, u, rows, summ):
    def f(c):
        panel_a(c, n_hist, u)
        panel_b(c, rows)
        panel_c(c, summ)
    return f


if __name__ == "__main__":
    an = Anim("d2-s5-sqrt-dk", WD, HT)
    an.add(frame(1, 0, 0, False), 2000)
    an.add(frame(2, 0, 0, False), 2000)
    an.add(frame(3, 0, 0, False), 2600)
    for u in np.linspace(0, 1, 12)[1:-1]:
        an.add(frame(3, float(0.5 - 0.5 * np.cos(np.pi * u)), 0, False), 80, still=False)
    an.add(frame(3, 1, 0, False), 2600)
    an.add(frame(3, 1, 1, False), 2200)
    an.add(frame(3, 1, 2, False), 2200)
    an.add(frame(3, 1, 3, False), 2600)
    an.add(frame(3, 1, 3, True), 4200)
    an.write_gif()
    an.static(frame(3, 1, 3, True))
    an.sheet(cols=2, width=1200)
    print("sd", {d: round(v, 2) for d, v in SD.items()}, "weights max", [w.max().round(3) for w in WTS],
          "grad", np.round(GN, 4), "big64", round(big_u[6], 2), round(big_s[6], 2))
