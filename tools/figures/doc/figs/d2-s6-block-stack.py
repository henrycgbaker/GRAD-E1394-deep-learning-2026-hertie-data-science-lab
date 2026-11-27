"""d2-s6-block-stack: N blocks in a row (N = 4 drawn), and one token's vector moving as context is mixed in.
"bank" starts as the same row of E in "the river bank" and "the bank loan"; after each block it has taken in
a little more of its neighbours, so the two uses drift apart, one towards river / shore, the other towards
money / loan.

A 2-D sketch of a 768-D space, but the motion is computed, not placed by hand: each block applies one
attention-like update to the "bank" row,
    alpha = softmax(b . x_j / tau) over the tokens of its sentence,   b <- b + 0.45 (sum_j alpha_j x_j - b),
with the other tokens held fixed (in a real model they move too). Landmarks shore / money are not in the
sentences; they only mark the two neighbourhoods.
Frames -1..-5: before the first block (one point for both sentences) | after block 1 | 2 | 3 | 4.
Colours: E row blue (the static start), data grey/black, the active block in plum + sage."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import FancyBboxPatch
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, LIGHT, LIGHT_FILL, C_E, C_ATT, C_MLP, tint, W, T, rbox,
                          arr, line, snap, write_gif, softmax)

PTS = {"river": (-2.3, 1.7), "shore": (-1.6, 2.3), "the": (0.0, -0.5), "loan": (2.9, -0.5), "money": (1.2, -2.3)}
SENT = {"the river bank": ["the", "river"], "the bank loan": ["the", "loan"]}
N_BLOCKS, STEP, TAU = 4, 0.45, 1.0
B0 = np.array([0.1, 0.15])                      # the row of E for "bank"


def path(ctx):
    b = B0.copy()
    out = [b.copy()]
    for _ in range(N_BLOCKS):
        xs = np.array([PTS[w] for w in ctx] + [b])
        a = softmax(xs @ b / TAU)
        b = b + STEP * (a @ xs - b)
        out.append(b.copy())
    return np.array(out)


PATHS = {s: path(ctx) for s, ctx in SENT.items()}
CW, CH = 2300, 1340
# sketch panel (data coords -> canvas)
PX0, PY0, PW, PH = 450, 540, 1400, 720
XL, YL_ = (-3.2, 3.2), (-2.8, 3.0)


def P(v):
    return (PX0 + (v[0] - XL[0]) / (XL[1] - XL[0]) * PW, PY0 + (YL_[1] - v[1]) / (YL_[1] - YL_[0]) * PH)


def draw(k):
    """k = number of blocks passed (0..N)."""
    c = Canvas(CW, CH)
    # ---- the chain of blocks
    y = 290
    xs = [600 + 360 * i for i in range(N_BLOCKS)]
    c.text(370, y, r"$X_0$", fs=30, color=INK)
    c.text(xs[-1] + 330, y, r"$X_N$", fs=30, color=INK)
    prev = 410
    for i, x in enumerate(xs):
        done, cur = i < k, i == k - 1
        arr(c, (prev, y), (x - 130, y), color="#4a4a4a" if i < k else "#bdbdbd", lw=3.6, head=24)
        rbox(c, x, y, 250, 130, ec="#4a4a4a" if cur else ("#9a9a9a" if done else LIGHT), lw=4.2 if cur else 3,
             r=14)
        for dx, col in ((-55, C_ATT), (55, C_MLP)):
            rbox(c, x + dx, y + 8, 90, 70, ec=col if cur else (tint(col, .45) if done else LIGHT),
                 fc=tint(col, .25) if cur else (tint(col, .1) if done else LIGHT_FILL), lw=3, r=8, z=5)
        c.text(x, y - 92, W(f"block {i + 1}"), fs=22, color=INK if cur else (MUTED if done else LIGHT))
        prev = x + 130
    arr(c, (prev, y), (xs[-1] + 285, y), color="#4a4a4a" if k == N_BLOCKS else "#bdbdbd", lw=3.6, head=24)
    c.text(xs[-1] + 330, y + 52, r"$n \times d$", fs=20, color=MUTED)
    c.text(370, y + 52, r"$n \times d$", fs=20, color=MUTED)

    # ---- the sketch
    c.ax.add_patch(FancyBboxPatch((PX0 - 40, PY0 - 40), PW + 80, PH + 80, boxstyle="round,pad=0,rounding_size=18",
                                  fc="white", ec="#cfcfcf", lw=2.6, zorder=0))
    c.text(PX0 - 30, PY0 - 70, W("2-D sketch of the vector for") + r"$\ \mathbf{bank}$", fs=22, color=MUTED, ha="left")
    for w, v in PTS.items():
        x, yy = P(v)
        c.ax.plot([x], [yy], "o", ms=13, color="#8a8a8a", zorder=3)
        c.text(x, yy - 38, W(w, it=True), fs=22, color=MUTED)
    for s, pth in PATHS.items():
        q = np.array([P(v) for v in pth[:k + 1]])
        if k:
            c.ax.plot(q[:, 0], q[:, 1], color="#3a3a3a", lw=3, zorder=4, solid_capstyle="round")
            for j in range(1, k + 1):
                last = j == k
                c.ax.plot([q[j, 0]], [q[j, 1]], "o", ms=20 if last else 11, color=INK if last else "#6a6a6a",
                          zorder=5, mec="white", mew=2)
    # the static start: one blue point for both sentences
    x0, y0 = P(B0)
    c.ax.plot([x0], [y0], "o", ms=24 if k == 0 else 16, color=C_E, zorder=6, mec="white", mew=2)
    c.text(x0 + 30, y0 - 46, r"$\mathbf{bank}\mathrm{:\ a\ row\ of}\ E$", fs=21,
           color=C_E if k == 0 else tint(C_E, .7), ha="left")
    if k:
        for s, pth in PATHS.items():
            x, yy = P(pth[k])
            left = pth[-1][0] < 0
            lab = r"$\mathit{" + s.replace(" ", r"\ ").replace("bank", r"}\mathbf{bank}\mathit{") + "}$"
            if left:
                c.text(x - 34, yy + 34, lab.replace(r"\mathit{}", ""), fs=24, color=INK, ha="right")
            else:
                c.text(x, yy + 52, lab.replace(r"\mathit{}", ""), fs=24, color=INK)
    # ---- caption
    caps = ["before the blocks: the same row of $E$ in both sentences",
            "after block 1: each use has mixed in a little of its neighbours",
            "after block 2", "after block 3", "after block 4: two vectors for one word"]
    # no title: the slide carries caps[k] as its text
    return c


if __name__ == "__main__":
    name = "d2-s6-block-stack"
    frames, durs = [], []
    for k in range(N_BLOCKS + 1):
        frames.append(snap(draw(k), f"{name}-{k + 1}"))
        durs.append(2200 if k < N_BLOCKS else 4500)
    draw(N_BLOCKS).save(name, OUT)
    write_gif(frames, durs, f"{name}.gif")
    for s, p in PATHS.items():
        print(s, np.round(p, 2).tolist())
