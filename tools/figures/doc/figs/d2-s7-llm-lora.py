"""S7 LLMs: LoRA in Day 1 matmul style, row form as in the session text:
    h = x W0 + x A B,   W0 frozen (d x d), A (d x r, down), B (r x d, up, starts at 0).
Drawn with d = 8, r = 2 so every cell is visible; the counts are for one d = 768 matrix at r = 8:
d^2 = 589,824 trained numbers for full fine-tuning against 2 d r = 12,288 for LoRA (2.1 %). The two sizes are
kept visibly apart: a "drawn small: d = 8, r = 2" line under the title on every frame, and the counts in their
own framed panel headed "counted at real size: d = 768, r = 8".

Cell shades are real seeded numbers: W0 ~ N(0, 1) in grey; the full fine-tuning update dW ~ N(0, 0.3)
and the LoRA factors A, B in blue. The adapted matrix W is drawn as W0's grey with a blue wash whose
strength is |change| / max|change|, so full fine-tuning changes every cell independently while A B
gives a rank-2 (plaid) pattern.

Frames: 1 full fine-tuning  2 freeze W0  3 add A and B (B = 0, so W = W0)  4 train A and B  5 merge.
Outputs: d2-s7-llm-lora-1.png ... -5.png, .gif, and the static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s7_llm_common import Canvas, BLUE, INK, MUTED, GHOST, txt, rbox, progress, render, tint

NAME = "d2-s7-llm-lora"
D, R = 8, 2                       # drawn
D_REAL, R_REAL = 768, 8           # counted
N_FULL, N_LORA = D_REAL ** 2, 2 * D_REAL * R_REAL
assert (N_FULL, N_LORA) == (589_824, 12_288)

rng = np.random.default_rng(7)
W0 = rng.normal(0, 1, (D, D))
dW = rng.normal(0, 0.3, (D, D))                  # full fine-tuning: every entry moves on its own
A = rng.normal(0, 0.5, (D, R))                   # down-projection, random at the start
B_tr = rng.normal(0, 0.5, (R, D))                # up-projection after training (0 at the start)
AB = A @ B_tr
assert np.linalg.matrix_rank(AB) == R

CW, CH = 2800, 1340
S = 54                             # cell size
YT = 300                           # top of the matrices
X_W0, X_UP, X_RES = 130, 700, 1420
X_B = X_UP + R * S + 50
XP0 = 2080                         # count panel


def grey(v, lo=-2.2, hi=2.2):
    g = 0.93 - 0.55 * np.clip((v - lo) / (hi - lo), 0, 1)
    return np.array([g, g, g])


def blue(v, lo=-1.3, hi=1.3):
    u = np.clip((v - lo) / (hi - lo), 0, 1)
    return tint(BLUE, 0.12 + 0.8 * u)


def mixhex(rgb, hexcol, a):
    h = np.array([int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return tuple((1 - a) * rgb + a * h)


def cells(c, x0, y0, colours, ec="white", lw=2.0, z=3):
    rows, cols = len(colours), len(colours[0])
    for i in range(rows):
        for j in range(cols):
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=colours[i][j], ec=ec, lw=lw, zorder=z))
    return cols * S, rows * S


def frame_rect(c, x0, y0, w, h, ec, lw=4.0, ls="-", z=5):
    c.ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=ec, lw=lw, ls=ls, zorder=z))


def ghost_grid(c, x0, y0, rows, cols):
    for i in range(rows):
        for j in range(cols):
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="#fbfbfb", ec="#dddddd", lw=1.2,
                                     ls=(0, (3, 3)), zorder=2))


def adapted(delta):
    """W0's grey with a blue wash proportional to |delta|."""
    m = np.abs(delta).max() if np.abs(delta).max() > 0 else 1
    return [[mixhex(grey(W0[i, j]), BLUE, 0.85 * abs(delta[i, j]) / m) for j in range(D)] for i in range(D)]


def label(c, x, w, top, shape, sub=None, col=INK, scol=MUTED):
    txt(c, x + w / 2, YT - 60, top, fs=36, color=col)
    txt(c, x + w / 2, YT + D * S + 55, shape, fs=26, color=scol)
    if sub:
        txt(c, x + w / 2, YT + D * S + 105, sub, fs=23, color=scol)


def counts(c, k):
    """Right panel, framed apart from the drawing: trained numbers for one 768 x 768 matrix at r = 8."""
    x0, y0, L = XP0, YT - 75, 600
    rbox(c, x0 - 40, y0 - 70, L + 75, 690, ec="#b0b0b0", fc="#fafafa", lw=2.4, r=16, z=1)
    txt(c, x0, y0 - 25, "counted at real size", fs=25, ha="left", color=INK)
    txt(c, x0, y0 + 25, r"one $768 \times 768$ matrix, $r = 8$", fs=24, ha="left", color=MUTED)
    yb = y0 + 120
    on_full = k in (0,)
    c.ax.add_patch(Rectangle((x0, yb), L, 46, fc=BLUE if on_full else "#d4d4d4", ec="none", zorder=3))
    txt(c, x0, yb + 90, "full fine-tuning", fs=24, ha="left", color=INK if on_full else MUTED)
    txt(c, x0, yb + 145, r"$d^2 = 589{,}824$", fs=24, ha="left", color=INK if on_full else MUTED)
    if k >= 2:
        yl = yb + 250
        c.ax.add_patch(Rectangle((x0, yl), L * N_LORA / N_FULL, 46, fc=BLUE, ec="none", zorder=3))
        txt(c, x0 + L * N_LORA / N_FULL + 16, yl + 23, r"$2.1\,\%$", fs=24, ha="left", color=BLUE)
        txt(c, x0, yl + 90, r"LoRA, $r = 8$", fs=24, ha="left")
        txt(c, x0, yl + 145, r"$2\,d\,r = 12{,}288$", fs=24, ha="left")
    if k == 1:
        txt(c, x0, yb + 225, "frozen: no gradients,\nno Adam states", fs=24, ha="left", color=MUTED,
            va="top", linespacing=1.5)


def forward(c, k):
    """Bottom line: the forward pass for one input row x (1 x d)."""
    y, ys = 1010, 1075
    forms = {
        0: [(r"$h = x\,(W_0 + \Delta W)$", INK)],
        1: [(r"$h = x\,W_0$", INK)],
        2: [(r"$h = x\,W_0 + (x\,$", INK), (r"$A$", BLUE), (r"$)\,$", INK), (r"$B$", BLUE),
            (r"$\;=\;x\,W_0$" + "   since " + r"$B = 0$", INK)],
        3: [(r"$h = x\,W_0 + (x\,$", INK), (r"$A$", BLUE), (r"$)\,$", INK), (r"$B$", BLUE)],
        4: [(r"$h = x\,W$" + ",   " + r"$W = W_0 + $", INK), (r"$A\,B$", BLUE)],
    }[k]
    r = c.fig.canvas.get_renderer()
    inv = c.ax.transData.inverted()
    xx = X_W0
    for s, col in forms:
        t = c.ax.text(xx, y, s, fontsize=34, color=col, ha="left", va="baseline", zorder=7, family="cmr10")
        bb = t.get_window_extent(r)
        (a, _), (b, _) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        xx += b - a
    note = {
        0: "every one of the " + r"$d^2$" + " weights gets a gradient and two Adam states",
        1: "the pretrained weights stay exactly as they are",
        2: "training starts exactly at the pretrained model",
        3: r"$x\,A$" + " is " + r"$1 \times r$" + ": squeezed to " + r"$r$" + " numbers (2 drawn, 8 counted), "
           "then expanded back to " + r"$d$" + " by " + r"$B$",
        4: "one matrix again: no extra cost when the model runs; or keep " + r"$A, B$"
           + " as a small swappable adapter",
    }[k]
    txt(c, X_W0, ys, note, fs=25, ha="left", va="baseline", color=MUTED)


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 80, "LoRA: freeze the weights, train a low-rank correction", fs=34, ha="left")
    txt(c, 60, 150, r"drawn small so every cell shows: $d = 8$, $r = 2$", fs=25, ha="left", color=MUTED)

    # W0
    w0c = [[grey(W0[i, j]) for j in range(D)] for i in range(D)]
    w, h = cells(c, X_W0, YT, w0c)
    if k == 0:
        frame_rect(c, X_W0, YT, w, h, "#7a7a7a", lw=3.5)
        label(c, X_W0, w, r"$W_0$", r"$d \times d$", "pretrained")
    else:
        frame_rect(c, X_W0, YT, w, h, "#7a7a7a", lw=3.5)
        label(c, X_W0, w, r"$W_0$", r"$d \times d$", "frozen")
    txt(c, X_W0 + w + 70, YT + h / 2, r"$+$", fs=44, color="#555555")

    # the update
    if k == 0:
        wd, hd = cells(c, X_UP, YT, [[blue(dW[i, j] / 0.3 * 0.55) for j in range(D)] for i in range(D)])
        frame_rect(c, X_UP, YT, wd, hd, BLUE)
        label(c, X_UP, wd, r"$\Delta W$", r"$d \times d$", "trained", col=BLUE, scol=BLUE)
    elif k == 1:
        ghost_grid(c, X_UP, YT, D, D)
        label(c, X_UP, D * S, r"$\Delta W\ ?$", r"$d \times d$", "not trained", col=GHOST, scol=GHOST)
    else:
        merged = k == 4
        ca = [[blue(A[i, j]) for j in range(R)] for i in range(D)]
        if k == 2:
            cb = [["white"] * D for _ in range(R)]
        else:
            cb = [[blue(B_tr[i, j]) for j in range(D)] for i in range(R)]
        if merged:
            ca = [[tint(col, 0.35) for col in row] for row in ca]
            cb = [[tint(col, 0.35) if col != "white" else col for col in row] for row in cb]
        ec_ = tint(BLUE, 0.35) if merged else BLUE
        wa, ha = cells(c, X_UP, YT, ca, ec=ec_ if k == 2 else "white")
        frame_rect(c, X_UP, YT, wa, ha, ec_)
        wb, hb = cells(c, X_B, YT, cb, ec=tint(BLUE, 0.5) if k == 2 else "white")
        frame_rect(c, X_B, YT, wb, hb, ec_)
        if k == 2:
            for i in range(R):
                for j in range(D):
                    txt(c, X_B + j * S + S / 2, YT + i * S + S / 2, r"$0$", fs=20, color=BLUE)
        lc = ec_
        txt(c, X_UP + wa / 2, YT - 60, r"$A$", fs=36, color=lc)
        txt(c, X_UP + wa / 2, YT + D * S + 55, r"$d \times r$", fs=26, color=lc)
        txt(c, X_B + wb / 2, YT - 60, r"$B$", fs=36, color=lc)
        txt(c, X_B + wb / 2, YT + hb + 45, r"$r \times d$", fs=26, color=lc)
        sub = {2: "starts at 0", 3: "trained", 4: "folded into W"}[k]
        txt(c, X_B + wb / 2, YT + hb + 95, sub, fs=23, color=lc)
        txt(c, X_UP + wa / 2, YT + D * S + 105, {2: "random", 3: "trained", 4: ""}[k], fs=23, color=lc)
        if k >= 3:
            txt(c, X_B + wb / 2, YT + hb + 175, r"$A\,B$" + " is " + r"$d \times d$" + ",\nbut only rank " + r"$r$"
                + "\n" + r"(drawn: $r = 2$)",
                fs=24, color=MUTED if k == 4 else INK, va="top", linespacing=1.5)
    txt(c, X_RES - 70, YT + D * S / 2, r"$=$", fs=44, color="#555555")

    # the adapted matrix
    if k == 1:
        ghost_grid(c, X_RES, YT, D, D)
        label(c, X_RES, D * S, r"$W$", r"$d \times d$", None, col=GHOST, scol=GHOST)
    else:
        delta = {0: dW, 2: np.zeros_like(W0), 3: AB, 4: AB}[k]
        wr, hr = cells(c, X_RES, YT, adapted(delta))
        frame_rect(c, X_RES, YT, wr, hr, INK, lw=5 if k == 4 else 4)
        sub = {0: "every cell changed", 2: r"$= W_0$" + " at step 0", 3: "every cell moves, via " + r"$A, B$",
               4: "merged: an ordinary matrix"}[k]
        label(c, X_RES, wr, r"$W$", r"$d \times d$", sub)

    counts(c, k)
    forward(c, k)
    progress(c, k, ["full fine-tuning", "freeze W0", "add A, B (B = 0)", "train A, B", "merge"], CW, CH, w=440,
             fs=19)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(5)), [2600] * 5)
    print("rank(AB) =", np.linalg.matrix_rank(AB), "| counts", N_FULL, N_LORA, f"{N_LORA / N_FULL:.3%}")
