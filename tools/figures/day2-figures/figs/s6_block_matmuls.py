"""S6 · Inside one transformer block, as seven matrix operations (one frame each).
The gold row or cell is what one output entry depends on. Steps 1, 4, 5, 6, 7 act on
each token separately (one output row needs one input row); steps 2 and 3 mix tokens
(one output row needs every row). Activations (attention scores and weights included) grey, weights blue.
Numbers for BERT-base: d = 768, h = 12 heads of d_k = 64, n = 128.
C3 style (c3_style.block, the agreed vector/matrix look): square cells, light value shading (fixed-seed values: no
numbers are shown), data grey, weights in their colour; Q, K^T, V glow in the colours of W^Q, W^K, W^V and the
attention weights softmax(scores) glow plum; the gold selection is a gold key-idea box; dimensions symbolic only.
c3_style.py lives in the figure-scripts repo (tools/figures/doc/figs); set C3_STYLE_DIR to point elsewhere.
-> s6_block_matmuls-0..6.png + s6_block_matmuls.gif"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.environ.get("C3_STYLE_DIR", next((d for d in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "doc", "figs"), "/mnt/user-data/outputs/dl-workshop-figure-scripts-repo/tools/figures/doc/figs") if os.path.exists(os.path.join(d, "c3_style.py"))), ".")))
from dlstyle import *
import numpy as np
from c3_style import block, glow, highlight
sys.path.insert(0, os.environ.get("C3_STYLE_DIR", next((d for d in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "doc", "figs"), "/mnt/user-data/outputs/dl-workshop-figure-scripts-repo/tools/figures/doc/figs") if os.path.exists(os.path.join(d, "c3_style.py"))), ".")))
from c3_2b import GLOW_PRODUCTS, SUF
GP = BLUE if GLOW_PRODUCTS else None     # 2b: a data block that is the direct product of a named weight glows in its colour

STEPS = ["Q, K, V", "scores", "mix values", "combine heads", "add & norm", "MLP up", "MLP down"]
ACT, WGT, ATT = CELL, tint(BLUE, 0.3), CELL   # attention scores/weights are computed data: grey


def M(name, rows, cols, kind, hl, dims, nums, picked=None, glow=None, prob=False):
    return dict(name=name, rows=rows, cols=cols, kind=kind, hl=hl, dims=dims, nums=nums,
                picked=picked, glow=glow, prob=prob)


C_Q, C_K, C_V, C_A = BLUE, GOLD, TEAL, PURPLE   # W^Q / Q, W^K / K, W^V / V, attention weights (plum)
RNG = np.random.default_rng(5)


class _C:
    """Adapter so c3_style (y down, c.text) draws on a dlstyle axes (y up, inches)."""
    def __init__(self, ax):
        self.ax = ax

    def text(self, x, y, s, fs=12, color=INK, z=5, ha="center"):
        self.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va="center", zorder=z)


R1 = lambda i, j: i == 1
NONE = lambda i, j: False
ALL = lambda i, j: True

FRAMES = [
    ([M(r"$X$", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$"),
      M(r"$W^Q$", 4, 2, WGT, NONE, r"$d \times d_k$", r"$768 \times 64$"),
      M(r"$Q$", 5, 2, ACT, R1, r"$n \times d_k$", r"$128 \times 64$", r"row $i$", glow=C_Q)],
     [r"$\cdot$", "="], "per token  ($K$, $V$ the same, with $W^K$, $W^V$)"),
    ([M(r"$Q$", 5, 2, ACT, R1, r"$n \times d_k$", r"$128 \times 64$", r"row $i$", glow=C_Q),
      M(r"$K^\top$", 2, 5, ACT, lambda i, j: j == 3, r"$d_k \times n$", r"$64 \times 128$",
        r"column $j$", glow=C_K),
      M("scores", 5, 5, ATT, lambda i, j: i == 1 and j == 3, r"$n \times n$", r"$128 \times 128$",
        r"cell $(i, j)$")],
     [r"$\cdot$", "="], "across tokens: row $i$ of $Q$ meets every row of $K$"),
    ([M(r"softmax(scores)", 5, 5, ATT, R1, r"$n \times n$", r"$128 \times 128$", r"row $i$", glow=C_A, prob=True),
      M(r"$V$", 5, 2, ACT, ALL, r"$n \times d_k$", r"$128 \times 64$", "all rows", glow=C_V),
      M(r"head", 5, 2, ACT, R1, r"$n \times d_k$", r"$128 \times 64$", r"row $i$")],
     [r"$\cdot$", "="], "across tokens: each output row mixes all rows of $V$"),
    ([M(r"[head$_1$ ... head$_h$]", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$"),
      M(r"$W^O$", 4, 4, WGT, NONE, r"$d \times d$", r"$768 \times 768$"),
      M("attention out", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$", glow=GP)],
     [r"$\cdot$", "="], r"per token: $h$ heads of width $d_k$ side by side ($12 \times 64 = 768$)"),
    ([M(r"$X$", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$"),
      M("attention out", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$"),
      M(r"$Z$", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$")],
     ["+", r"$\rightarrow$ LN $\rightarrow$"], "per token: add cell by cell, then layer norm each row"),
    ([M(r"$Z$", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$"),
      M(r"$W_1$", 4, 16, WGT, NONE, r"$d \times 4d$", r"$768 \times 3072$"),
      M(r"$H$", 5, 16, ACT, R1, r"$n \times 4d$", r"$128 \times 3072$", r"GELU$(ZW_1)$, row $i$", glow=GP)],
     [r"$\cdot$", r"$\rightarrow$"], "per token: the same MLP for every row"),
    ([M(r"$H$", 5, 16, ACT, R1, r"$n \times 4d$", r"$128 \times 3072$", r"row $i$"),
      M(r"$W_2$", 16, 4, WGT, NONE, r"$4d \times d$", r"$3072 \times 768$"),
      M("MLP out", 5, 4, ACT, R1, r"$n \times d$", r"$128 \times 768$", r"row $i$", glow=GP)],
     [r"$\cdot$", "="], r"per token; then add $Z$ and norm again: $X'$ goes to the next block"),
]


def frame(k):
    mats, ops, note = FRAMES[k]
    fig, ax = canvas(12.4, 6.6)
    # step strip
    x = 0.3
    for t, name in enumerate(STEPS):
        s = f"{t + 1}  {name}"
        w = 0.42 + 0.105 * len(s)
        if t == k:
            accent_box(ax, x + w / 2, 6.2, w, 0.42, s, color=GOLD, size=SMALL + 1)
        else:
            box(ax, x + w / 2, 6.2, w, 0.42, s, edge=RULE, lw=1.1, size=SMALL + 1, text=GREY)
        x += w + 0.1
    # matrices, centred on y = 3.0
    yc = 3.05
    sizes = []
    for m in mats:
        s = 0.34 if max(m["rows"], m["cols"]) <= 5 else 0.2
        sizes.append(s)
    gap = 1.0
    total = sum(m["cols"] * s for m, s in zip(mats, sizes)) + gap * 2
    x = (12.4 - total) / 2
    maxh = max(m["rows"] * s for m, s in zip(mats, sizes))
    c3 = _C(ax)
    for idx, (m, s) in enumerate(zip(mats, sizes)):
        w, h = m["cols"] * s, m["rows"] * s
        y0 = yc - h / 2
        rng = np.random.default_rng(100 * k + idx)
        vals = rng.dirichlet(np.ones(m["cols"]) * .6, m["rows"]) if m["prob"] else rng.uniform(-1, 1, (m["rows"], m["cols"]))
        if m["glow"]:
            glow(c3, x, y0, w, h, m["glow"], step=s * 0.048)
        # c3 draws row 0 at y0 and grows with y; this axes points up, so hand it the rows bottom-up
        block(c3, x, y0, vals[::-1], weight=BLUE if m["kind"] == WGT else None, S=s, prob=m["prob"],
              frame_lw=1.5, grid_lw=1.1)
        cells_on = [(i, j) for i in range(m["rows"]) for j in range(m["cols"]) if m["hl"](i, j)]
        if cells_on:                       # the gold selection: one key-idea box round the picked cells
            i0, i1 = min(i for i, _ in cells_on), max(i for i, _ in cells_on)
            j0, j1 = min(j for _, j in cells_on), max(j for _, j in cells_on)
            highlight(c3, x + j0 * s, y0 + (m["rows"] - 1 - i1) * s, i1 - i0 + 1, j1 - j0 + 1, S=s, color=GOLD,
                      lw=3.2)
        top = yc + maxh / 2 + 0.3
        gl = 0.18 if m["glow"] else 0.0    # lift a glowing block's name clear of its halo, in the glow colour
        label(ax, x + w / 2, top + 0.35 + gl, m["name"], size=BASE + 1, color=m["glow"] or INK)
        if m["picked"]:
            label(ax, x + w / 2, top + gl, m["picked"], color="#a07f2e", size=SMALL)
        label(ax, x + w / 2, yc - maxh / 2 - 0.3 - (0.18 if any(mm["glow"] for mm in mats) else 0), m["dims"], color=GREY, size=SMALL + 1)
        x += w
        if idx < 2:
            act = ops[idx] == r"$\rightarrow$"          # GELU: an activation, so a red arrow (C3)
            label(ax, x + gap / 2, yc, ops[idx], size=BASE + 8 if len(ops[idx]) < 10 else SMALL + 1,
                  color=RED if act else INK)
            x += gap
    label(ax, 6.2, 0.25, note, color=GREY, size=SMALL + 1)
    return fig


paths = [save(frame(k), f"s6_block_matmuls{SUF}-{k}") for k in range(len(FRAMES))]

from PIL import Image
frames = [Image.open(p).convert("RGB") for p in paths]
W0 = max(f.width for f in frames)
H0 = max(f.height for f in frames)
canvas_frames = []
for f in frames:                       # pad to a common size so the GIF does not jump
    c = Image.new("RGB", (W0, H0), "white")
    c.paste(f, ((W0 - f.width) // 2, (H0 - f.height) // 2))
    canvas_frames.append(c.resize((1600, round(H0 * 1600 / W0)), Image.LANCZOS))
gif = os.path.join(OUT, f"s6_block_matmuls{SUF}.gif")
canvas_frames[0].save(gif, save_all=True, append_images=canvas_frames[1:], duration=1500, loop=0)
print(gif)
