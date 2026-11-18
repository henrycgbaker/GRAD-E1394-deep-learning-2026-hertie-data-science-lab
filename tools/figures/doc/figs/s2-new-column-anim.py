"""s2-new-column-anim: animated, two-view version of s1-new-column-rank, split into two slides.
Same 5 observations (income x1, urban x2) and the same neuron (w = (6, 6), b = -8.4).
Left: the data table, gaining the neuron's column and then a 'rebuilt from x1, x2' check column (best a + b x1 + c x2).
Right: the same rows as points over the (x1, x2) floor; each point rises to its new value.
  s2-no-squash-anim.gif:  z = 6x1 + 6x2 - 8.4.  The points land on a flat, tilted plane: z is just a recipe of x1, x2
      (every row rebuilt exactly, ticks) -> nothing new, the column can be dropped.
  s2-squash-anim.gif:     h = sigma(z).  The points land on a bent sheet; the best flat plane misses them (red gaps,
      crosses) -> no recipe of x1, x2 gives h: a genuinely new column.
The camera starts turning as soon as the check column (ticks / crosses) arrives, so the flat-vs-bent difference is visible.  Also writes the last frame as
s2-no-squash-anim-final.png / s2-squash-anim-final.png (for the slides' final click).
Run: python s2-new-column-anim.py [outdir]"""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import plot_style  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from nn_style import BLUE, MUTED
RED, INK, GREEN, GH = "#b3302f", "#111111", "#5f9c92", "#c8c8c8"
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
w, b = np.array([6.0, 6.0]), -8.4
rows = np.array([(0.15, 0.20), (0.85, 0.30), (0.40, 0.90), (0.80, 0.90), (0.95, 0.75)])
X = np.column_stack([np.ones(len(rows)), rows])
sig = lambda t: 1 / (1 + np.exp(-t))
ease = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def run(kind):
    lin = kind == "z"
    y = rows @ w + b if lin else sig(rows @ w + b)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    col = BLUE if lin else RED
    name = r"$z$" if lin else r"$h$"
    sub = r"$6x_1 + 6x_2 - 8.4$" if lin else r"$\sigma(6x_1 + 6x_2 - 8.4)$"
    zlo, zhi = (-7, 2.5) if lin else (-0.2, 1.1)
    floor = zlo
    g = np.linspace(0, 1, 25); G1, G2 = np.meshgrid(g, g)
    plane = coef[0] + coef[1] * G1 + coef[2] * G2
    true = (G1 * w[0] + G2 * w[1] + b) if lin else sig(G1 * w[0] + G2 * w[1] + b)
    # phases: (name, n frames)
    phases = [("floor", 2), ("rise", 14), ("sheet", 10), ("turn", 26)]   # ticks arrive as the turn starts
    frames = []
    k = 0
    for ph, n in phases:
        for i in range(n):
            t = (i + 1) / n
            frames.append((ph, t, k)); k += 1
    paths = []
    for idx, (ph, t, _) in enumerate(frames):
        order = [p for p, _ in phases]
        done = lambda p: order.index(ph) > order.index(p)
        rise = 1.0 if done("rise") else (ease(t) if ph == "rise" else 0.0)
        sheet = 1.0 if done("sheet") else (ease(t) if ph == "sheet" else 0.0)
        check = ph == "turn"
        verdict = ph == "turn" and t >= 0.55
        azim = -60 + (40 * ease(t) if ph == "turn" else 0)

        fig = plt.figure(figsize=(14, 5.6))
        ax = fig.add_axes([0.0, 0.05, 0.47, 0.9]); ax.axis("off")
        ax.set_xlim(0, 4.6); ax.set_ylim(-1.1, 7.2)
        hdr = [r"$x_1$", r"$x_2$", name, r"$\mathrm{rebuilt\ from}\ x_1, x_2$"]
        subs = [r"$\mathrm{income}$", r"$\mathrm{urban}$", sub,
                rf"${coef[0]:+.1f} {coef[1]:+.1f}x_1 {coef[2]:+.1f}x_2$"]
        strike = lin and verdict
        for j in range(4):
            if j == 3 and not check:
                continue
            c = INK if j < 2 else (col if j == 2 else MUTED)
            if j == 2 and strike:
                c = GH
            ax.text(0.5 + j * 1.15, 6.35, hdr[j], fontsize=20 if j < 3 else 14, ha="center", color=c)
            ax.text(0.5 + j * 1.15, 5.8, subs[j], fontsize=12, ha="center", color=GH if (j == 2 and strike) else MUTED)
        for i, ((a, c2), v, f) in enumerate(zip(rows, y, yhat)):
            yy = 4.8 - i * 1.0
            for j, val in enumerate((a, c2, v)):
                ec, tc = (col if j == 2 else "#8a8a8a"), INK
                if j == 2 and rise < 1:
                    tc = col if rise > 0 else "white"
                if j == 2 and strike:
                    ec, tc = GH, GH
                ax.add_patch(Rectangle((0.05 + j * 1.15, yy - 0.42), 0.9, 0.84, fc="#f4f4f4" if j < 2 else "white",
                                       ec=ec, lw=2.2 if j == 2 else 1.4, ls=(0, (4, 3)) if (j == 2 and strike) else "-"))
                txt = val if j < 2 else (floor + (val - floor) * rise if rise < 1 else val)
                if j < 2 or rise > 0:
                    ax.text(0.5 + j * 1.15, yy, rf"${txt:.2f}$", fontsize=17, ha="center", va="center", color=tc)
            if strike:
                ax.plot([0.05 + 2 * 1.15, 0.95 + 2 * 1.15], [yy, yy], color=GH, lw=2)
            if check:
                ok = abs(f - v) < 1e-9
                ax.add_patch(Rectangle((0.05 + 3 * 1.15, yy - 0.42), 0.9, 0.84, fc="white", ec=MUTED, lw=1.2,
                                       ls=(0, (3, 3))))
                ax.text(0.5 + 3 * 1.15, yy, rf"${f:.2f}$", fontsize=16, ha="center", va="center", color=MUTED)
                ax.text(1.02 + 3 * 1.15, yy, r"$\checkmark$" if ok else r"$\times$", fontsize=20, ha="left",
                        va="center", color=GREEN if ok else RED)
        if verdict:
            msg = (r"$z\ \mathrm{is\ just\ a\ recipe\ of}\ x_1, x_2:\ \mathrm{nothing\ new,\ drop\ it}$" if lin else
                   r"$\mathrm{no\ recipe\ of}\ x_1, x_2\ \mathrm{gives}\ h:\ \mathrm{a\ genuinely\ new\ column}$")
            fig.text(0.5, 0.04, msg, fontsize=17, ha="center", color=col)

        a3 = fig.add_axes([0.47, 0.08, 0.53, 0.9], projection="3d")
        a3.view_init(elev=22, azim=azim)
        a3.set_xlim(0, 1); a3.set_ylim(0, 1); a3.set_zlim(zlo, zhi)
        a3.set_xlabel(r"$x_1$", fontsize=16, labelpad=-6); a3.set_ylabel(r"$x_2$", fontsize=16, labelpad=-6)
        a3.set_zlabel(name, fontsize=18, labelpad=-4, color=col)
        a3.set_xticks([]); a3.set_yticks([]); a3.set_zticks([])
        for axis in (a3.xaxis, a3.yaxis, a3.zaxis):
            axis.pane.set_facecolor((1, 1, 1, 0)); axis.pane.set_edgecolor("#dddddd")
        a3.grid(False)
        zcur = floor + (y - floor) * rise
        # stems + points
        for (x1, x2), zz in zip(rows, zcur):
            a3.plot([x1, x1], [x2, x2], [floor, zz], color="#bbbbbb", lw=1, ls=":")
        a3.scatter(rows[:, 0], rows[:, 1], np.full(len(rows), floor), s=30, c="#bbbbbb", depthshade=False)
        a3.scatter(rows[:, 0], rows[:, 1], zcur, s=90, c=col, edgecolors="white", linewidths=1.2,
                   depthshade=False, zorder=10)
        if sheet > 0:
            if lin:   # the flat plane through every point
                a3.plot_surface(G1, G2, plane, color=BLUE, alpha=0.28 * sheet, linewidth=0, shade=False)
                a3.plot_wireframe(G1, G2, plane, rstride=6, cstride=6, color=BLUE, alpha=0.35 * sheet, lw=0.6)
            else:     # the bent sheet the points really sit on, and the best flat plane
                a3.plot_surface(G1, G2, true, color=RED, alpha=0.18 * sheet, linewidth=0, shade=False)
                a3.plot_wireframe(G1, G2, plane, rstride=6, cstride=6, color="#777777", alpha=0.55 * sheet, lw=0.7)
        if check and not lin:      # gaps between the points and the best flat plane
            for (x1, x2), zz, ff in zip(rows, y, yhat):
                a3.plot([x1, x1], [x2, x2], [ff, zz], color=RED, lw=2.4)
        p = os.path.join(OUT, f"_frames_{kind}_{idx:03d}.png")
        fig.savefig(p, dpi=90, facecolor="white"); plt.close(fig)
        paths.append(p)
    ims = [Image.open(p).convert("RGB") for p in paths]
    stem = "s2-no-squash-anim" if lin else "s2-squash-anim"
    dur = [110] * len(ims); dur[0] = 400; dur[15] = 400; dur[-1] = 3500
    pal = [im.convert("P", palette=Image.ADAPTIVE, colors=128) for im in ims]
    pal[0].save(os.path.join(OUT, stem + ".gif"), save_all=True, append_images=pal[1:], duration=dur, loop=0)
    ims[-1].save(os.path.join(OUT, stem + "-final.png"))
    for q in paths:
        os.remove(q)


run("z"); run("h")
print("wrote", OUT)
