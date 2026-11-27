"""S5: why scaled dot-product attention divides by sqrt(d_k).  Two figure families, each on its own canvas.

d2-s5-sqrt-dk-spread (4 stills): dot products q . k of random unit-variance vectors.  Their spread grows like
    sqrt(d_k) (measured sd printed: about 2, 8 and 22.6 at d_k = 4, 64, 512); divided by sqrt(d_k), all three have
    sd 1.  Each histogram is scaled to the same peak height so only the WIDTH is compared.
    1: d_k = 4 | 2: + d_k = 64 | 3: + d_k = 512 | 4: all divided by sqrt(d_k) (unscaled outlines left faint).
d2-s5-sqrt-dk-softmax (3 stills): what the softmax does with scores of that spread: the same 8 scores at sd 1, 8
    and 22.6.  At sd 1 the weights are a real mixture; at sd 8 or 22.6 they are (almost) one-hot.  Beside each: the
    size of the softmax gradient ||d alpha / d s|| (Frobenius norm of diag(alpha) - alpha alpha^T), near zero once
    one-hot: the weights can no longer be changed by training.  On the right the summary curve (average largest
    weight over 16 random keys against d_k) builds with the rows:
    1: sd 1 (scaled) row + the scaled curve, flat at every d_k | 2: + sd 8 row, unscaled curve up to d_k = 64 |
    3: + sd 22.6 row, unscaled curve up to d_k = 512.
Colours: unscaled = terracotta, scaled = plum (the attention-weight colour).  All numbers computed here, seeded.
Writes d2-s5-sqrt-dk-spread-1..4.png, d2-s5-sqrt-dk-spread.gif/.png, d2-s5-sqrt-dk-softmax-1..3.png,
d2-s5-sqrt-dk-softmax.gif/.png."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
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
ROWLAB = [r"$\mathrm{sd}\ 1$", r"$\mathrm{sd}\ 8$", rf"$\mathrm{{sd}}\ {SD[512]:.1f}$"]
ROWSUB = [r"$\div\sqrt{d_k}$" + W(", any ") + r"$d_k$", r"$d_k = 64$" + W(", unscaled"),
          r"$d_k = 512$" + W(", unscaled")]
ROWDK = [None, 64, 512]


def grad_norm(s):
    a = softmax(s)
    J = np.diag(a) - np.outer(a, a)
    return np.linalg.norm(J)


WTS = [softmax(z * sp) for sp in SPREADS]
GN = [grad_norm(z * sp) for sp in SPREADS]

# summary: average largest weight over 16 random keys
CD = 2 ** np.arange(10)
big_u, big_s = [], []
for d in CD:
    q = rng.standard_normal((3000, 1, d))
    k = rng.standard_normal((3000, 16, d))
    s = (q * k).sum(-1)
    big_u.append(softmax(s).max(1).mean())
    big_s.append(softmax(s / np.sqrt(d)).max(1).mean())


# ---------------------------------------------------------------- family 1: the spread of q . k
WA, HA = 1500, 900


def hist_line(ax, x, color, lw=3.6, fill=True, z=3):
    sd = x.std()
    bins = np.arange(-4.2 * sd, 4.2 * sd + 1e-9, sd / 5)
    h, e = np.histogram(x, bins=bins)
    h = h / h.max()
    xs = np.repeat(e, 2)[1:-1]
    ys = np.repeat(h, 2)
    if fill:
        ax.fill_between(xs, ys, color=color, alpha=0.18, lw=0, zorder=z)
    ax.plot(xs, ys, color=color, lw=lw, zorder=z + 1)


def spread(shown, u):
    """shown: how many d_k histograms; u in [0, 1]: how far the division by sqrt(d_k) has gone."""
    def f(c):
        ax = c.fig.add_axes([0.07, 0.19, 0.89, 0.76])
        ax.patch.set_alpha(0)
        arrow_axes(ax, (-75, 75), (0, 1.5), xticks=[-60, -30, 0, 30, 60], yticks=[],
                   xticklabels=[f"${v}$" for v in (-60, -30, 0, 30, 60)], fs_tick=22)
        ax.set_xlabel(r"$q \cdot k$" if u == 0 else r"$q \cdot k\, /\, \sqrt{d_k}$", fontsize=30)
        for i, d in enumerate(DKS[:shown]):
            fac = 1 + u * (np.sqrt(d) - 1)
            if u > 0:
                hist_line(ax, dots[d], tint(UNS[d], 0.35), lw=1.8, fill=False, z=1)
            col = UNS[d] if u == 0 else SCL[d]
            hist_line(ax, dots[d] / fac, col, z=3 + i)
            ax.text(-72, 1.41 - i * 0.14, rf"$d_k = {d}$:   $\mathrm{{sd}} = {SD[d] / fac:.1f}$", fontsize=26,
                    color=col, ha="left", va="center")
        if shown == 3 and u == 0:
            ax.text(72, 1.41, W("sd grows like") + r" $\sqrt{d_k}$", fontsize=26, color=DARK, ha="right",
                    va="center")
        if u == 1:
            ax.text(72, 1.41, r"$\div \sqrt{d_k}$:  " + W("all sd 1"), fontsize=26, color=AC, ha="right",
                    va="center")
    return f


# ---------------------------------------------------------------- family 2: softmax of the same 8 scores
WB, HB = 1800, 1000
ROWY = [0.62, 0.355, 0.09]          # bottom of each row's bar axes (figure fraction)
ROWH = 0.2


def softmax_rows(rows):
    def f(c):
        c.text(0.395 * WB, 42, W("softmax of"), fs=24)
        c.text(0.395 * WB, 82, W("the same 8 scores"), fs=24)
        c.text(0.6 * WB, 42, W("gradient"), fs=24)
        c.text(0.6 * WB, 82, W("size"), fs=24)
        c.text(0.862 * WB, 42, W("largest weight,"), fs=24)
        c.text(0.862 * WB, 82, W("16 random keys"), fs=24)
        for r in range(3):
            y0 = ROWY[r]
            ycen = (1 - y0 - ROWH / 2) * HB
            on = r < rows
            c.text(0.25 * WB, ycen - 42, ROWLAB[r], fs=28, color=INK if on else "#d0d0d0", ha="right")
            c.text(0.25 * WB, ycen + 8, ROWSUB[r], fs=21, color=DARK if on else "#d8d8d8", ha="right")
            ax = c.fig.add_axes([0.27, y0, 0.25, ROWH])
            ax.set_xlim(-0.7, 7.7)
            ax.set_ylim(0, 1.18)
            ax.axis("off")
            ax.plot([-0.6, 7.6], [0, 0], color="#bbbbbb", lw=1.8)
            if not on:
                for j in range(8):
                    ax.add_patch(Rectangle((j - 0.35, 0), 0.7, 0.06, fc="#fbfbfb", ec="#dddddd", lw=1,
                                           ls=(0, (3, 3))))
                continue
            w = WTS[r]
            ax.bar(range(8), w, width=0.7, color=tint(AC, 0.75), zorder=3)
            jm = int(w.argmax())
            ax.text(jm, w[jm] + 0.04, f"${w[jm]:.2f}$", ha="center", va="bottom", fontsize=22, color=AC)
            m = w.max()
            desc = W("a real mixture") if m < 0.9 else (W("almost one-hot") if m < 0.99 else W("one-hot"))
            c.text(0.25 * WB, ycen + 52, desc, fs=20, color=MUTED, ha="right")
            gx = c.fig.add_axes([0.555, y0 + 0.04, 0.09, 0.1])
            gx.set_xlim(0, 0.5)
            gx.set_ylim(0, 1)
            gx.axis("off")
            gx.barh(0.5, GN[r], height=0.6, color="#8a8a8a")
            gx.plot([0, 0], [0.05, 0.95], color="#555555", lw=1.8)
            gx.text(GN[r] + 0.02, 0.5, f"${GN[r]:.2f}$", va="center", ha="left", fontsize=24, color=INK)
        # summary curve, building with the rows
        ax = c.fig.add_axes([0.755, 0.15, 0.225, 0.68])
        lx = np.log2(CD)
        ax.axhline(1 / 16, color="#808080", lw=2.0, ls=(0, (4, 3)), zorder=1)
        ax.plot(lx, big_s, color=AC, lw=3.8, marker="o", ms=7, zorder=3)
        upto = {1: 0, 2: 6, 3: 9}[rows]
        if upto:
            ax.plot(lx[:upto + 1], big_u[:upto + 1], color=TERRA, lw=3.8, marker="o", ms=7, zorder=3)
            ax.plot([lx[upto]], [big_u[upto]], "o", ms=15, mfc="none", mec=INK, mew=2.4, zorder=4)
            ax.text(lx[upto] - 0.3, big_u[upto] + 0.03, f"${big_u[upto]:.2f}$", fontsize=21, color=TERRA,
                    ha="right", va="bottom")
            ax.text(5.2, 0.55, W("unscaled"), color=TERRA, fontsize=22, ha="left", va="center")
        arrow_axes(ax, (-0.3, 9.4), (0, 1.0), xticks=[0, 3, 6, 9], yticks=[0, 0.5, 1],
                   xticklabels=[r"$1$", r"$8$", r"$64$", r"$512$"], yticklabels=[r"$0$", r"$0.5$", r"$1$"],
                   xlabel=r"$d_k$", fs_tick=21, fs_label=28)
        ax.text(9.4, big_s[-1] + 0.04, r"$\div \sqrt{d_k}$", color=AC, fontsize=24, ha="right", va="bottom")
        ax.text(9.4, 1 / 16 + 0.015, W("uniform"), color="#808080", fontsize=20, ha="right", va="bottom")
    return f


# ---------------------------------------------------------------- family 3: the softmax saturating, animated
WS, HS = 1800, 900
SD_END = SD[512]
SWEEP = np.geomspace(1, SD_END, 400)                  # the curves on the right, sampled finely
TOP_W = np.array([softmax(z * s).max() for s in SWEEP])
GRAD = np.array([grad_norm(z * s) for s in SWEEP])


def saturate(sd):
    """The same 8 scores spread to standard deviation sd: their softmax (left) and, traced up to sd, the largest
    weight and the size of the softmax gradient (right)."""
    def f(c):
        w = softmax(z * sd)
        g = grad_norm(z * sd)
        m = w.max()
        desc = W("a real mixture") if m < 0.9 else (W("almost one-hot") if m < 0.99 else W("one-hot"))
        c.text(0.05 * WS, 62, W("softmax of the same 8 scores, spread to"), fs=24, ha="left")
        c.text(0.05 * WS, 128, rf"$\mathrm{{sd}}\ {sd:.1f}$", fs=34, ha="left")
        c.text(0.05 * WS + 300, 130, desc, fs=24, color=MUTED, ha="left")
        ax = c.fig.add_axes([0.05, 0.1, 0.44, 0.66])
        ax.set_xlim(-0.6, 7.6)
        ax.set_ylim(0, 1.13)
        ax.axis("off")
        ax.plot([-0.55, 7.55], [0, 0], color="#bbbbbb", lw=1.8)
        ax.bar(range(8), w, width=0.7, color=tint(AC, 0.75), zorder=3)
        for j in range(8):
            ax.text(j, w[j] + 0.02, f"${w[j]:.2f}$", ha="center", va="bottom", fontsize=19,
                    color=AC if j == int(w.argmax()) else DARK)
        # right: largest weight and gradient size against the spread, traced up to sd
        bx = c.fig.add_axes([0.6, 0.17, 0.36, 0.62])
        lx = np.log2(SWEEP)
        on = SWEEP <= sd + 1e-9
        for xv, lab in ((0, r"$\div\sqrt{d_k}$"), (3, r"$d_k = 64$"), (np.log2(SD_END), r"$d_k = 512$")):
            bx.plot([xv, xv], [0, 1.04], color="#cfcfcf", lw=1.6, ls=(0, (4, 3)), zorder=1)
            bx.text(xv, 1.07, lab, fontsize=19, color=MUTED, ha="center", va="bottom")
        bx.plot(lx[on], TOP_W[on], color=AC, lw=3.8, zorder=3)
        bx.plot(lx[on], GRAD[on], color="#6f6f6f", lw=3.8, zorder=3)
        x0 = np.log2(sd)
        bx.plot([x0], [m], "o", ms=11, color=AC, zorder=4)
        bx.plot([x0], [g], "o", ms=11, color="#6f6f6f", zorder=4)
        right = x0 > 3.2                                 # put the readouts on the side with room
        dx, ha = (-0.15, "right") if right else (0.15, "left")
        if m > 0.85 or m < g:                            # near the top, or below the grey dot: readout underneath
            bx.text(x0 + dx, m - 0.05, f"${m:.2f}$", fontsize=22, color=AC, ha=ha, va="top")
        else:
            bx.text(x0 + dx, m + 0.05, f"${m:.2f}$", fontsize=22, color=AC, ha=ha, va="bottom")
        bx.text(x0 + dx, g + 0.05, f"${g:.2f}$", fontsize=22, color="#4a4a4a", ha=ha, va="bottom")
        arrow_axes(bx, (-0.15, 4.75), (0, 1.0), xticks=[0, 1, 2, 3, 4], yticks=[0, 0.5, 1],
                   xticklabels=[r"$1$", r"$2$", r"$4$", r"$8$", r"$16$"],
                   yticklabels=[r"$0$", r"$0.5$", r"$1$"], xlabel=W("spread of the scores (sd)"),
                   fs_tick=21, fs_label=24)
        c.text(0.6 * WS, 52, W("largest weight"), fs=24, color=AC, ha="left")
        c.text(0.6 * WS + 400, 52, W("gradient size"), fs=24, color="#4a4a4a", ha="left")
    return f


if __name__ == "__main__":
    s = Anim("d2-s5-sqrt-dk-saturate", WS, HS)
    s.add(saturate(1.0), 2400)
    for v in np.geomspace(1, 8, 18)[1:-1]:
        s.add(saturate(float(v)), 90, still=False)
    s.add(saturate(8.0), 2400)
    for v in np.geomspace(8, SD_END, 10)[1:-1]:
        s.add(saturate(float(v)), 90, still=False)
    s.add(saturate(SD_END), 4200)
    s.write_gif()
    s.static(saturate(SD_END))
    s.sheet(cols=1, width=1300)

    a = Anim("d2-s5-sqrt-dk-spread", WA, HA)
    a.add(spread(1, 0), 2000)
    a.add(spread(2, 0), 2000)
    a.add(spread(3, 0), 2600)
    for u in np.linspace(0, 1, 12)[1:-1]:
        a.add(spread(3, float(0.5 - 0.5 * np.cos(np.pi * u))), 80, still=False)
    a.add(spread(3, 1), 4200)
    a.write_gif()
    a.static(spread(3, 1))
    a.sheet(cols=2, width=1100)

    b = Anim("d2-s5-sqrt-dk-softmax", WB, HB)
    b.add(softmax_rows(1), 2400)
    b.add(softmax_rows(2), 2400)
    b.add(softmax_rows(3), 4200)
    b.write_gif()
    b.static(softmax_rows(3))
    b.sheet(cols=1, width=1300)
    print("sd", {d: round(v, 2) for d, v in SD.items()}, "weights max", [w.max().round(3) for w in WTS],
          "grad", np.round(GN, 4), "big64", round(big_u[6], 2), round(big_s[6], 2))
