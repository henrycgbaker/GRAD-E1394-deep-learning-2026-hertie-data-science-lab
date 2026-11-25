"""S6.1 · The three transformer families as attention masks: who each token may look at.
Rows = the token being updated (query), columns = the tokens it may attend to (keys).
Encoder: full n x n.  Decoder: lower triangle (causal).  Encoder-decoder: full self-attention
over the input, causal self-attention over the output, and full cross-attention from every
output token to every input token. Attention is TEAL, masked-out cells stay white."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

C = 0.34                      # cell size
ON, OFF = tint(TEAL, 0.55), WHITE


def mask(ax, x0, y0, rows, cols, allowed, rlab, clab, title=None, dims=None):
    """Draw a rows x cols mask with bottom-left (x0, y0); allowed(i, j) -> bool."""
    for i in range(rows):
        for j in range(cols):
            fc = ON if allowed(i, j) else OFF
            ax.add_patch(Rectangle((x0 + j * C, y0 + (rows - 1 - i) * C), C, C,
                                   fc=fc, ec="#9a9a9a", lw=0.8, zorder=2))
    for i, s in enumerate(rlab):
        label(ax, x0 - 0.08, y0 + (rows - 1 - i) * C + C / 2, s, size=SMALL, ha="right",
              color=GREY)
    for j, s in enumerate(clab):
        label(ax, x0 + j * C + C / 2, y0 + rows * C + 0.16, s, size=SMALL, color=GREY)
    if title:
        label(ax, x0 + cols * C / 2, y0 + rows * C + 0.5, title, size=SMALL + 1)
    if dims:
        label(ax, x0 + cols * C / 2, y0 - 0.22, dims, size=SMALL, color=GREY)


fig, ax = canvas(13.3, 4.0)
xs = [r"$x_{%d}$" % k for k in range(1, 6)]

# ---- encoder-only ---------------------------------------------------------------
label(ax, 1.75, 3.7, "encoder-only", size=BASE + 2, **BOLD)
mask(ax, 0.9, 1.15, 5, 5, lambda i, j: True, xs, xs, dims=r"$n \times n$")
label(ax, 1.75, 0.5, "sees: whole input", size=SMALL + 1, color=GREY)
label(ax, 1.75, 0.15, "pretrained on: masked tokens", size=SMALL + 1, color=GREY)

# ---- decoder-only ---------------------------------------------------------------
label(ax, 5.15, 3.7, "decoder-only", size=BASE + 2, **BOLD)
mask(ax, 4.3, 1.15, 5, 5, lambda i, j: j <= i, xs, xs, dims=r"$n \times n$")
label(ax, 5.15, 0.5, "sees: left context only", size=SMALL + 1, color=GREY)
label(ax, 5.15, 0.15, "pretrained on: next token", size=SMALL + 1, color=GREY)

# ---- encoder-decoder --------------------------------------------------------------
ax.plot([7.15, 7.15], [0.1, 3.85], color=RULE, lw=1.0)
label(ax, 10.35, 3.7, "encoder-decoder", size=BASE + 2, **BOLD)
xin = [r"$x_{%d}$" % k for k in range(1, 5)]
yout = [r"$y_{%d}$" % k for k in range(1, 4)]
# encoder self-attention (input, both ways)
mask(ax, 7.85, 1.15, 4, 4, lambda i, j: True, xin, xin, title="encoder",
     dims=r"$n \times n$")
# decoder self-attention (output, causal) and cross-attention (output -> input)
mask(ax, 10.15, 1.49, 3, 3, lambda i, j: j <= i, yout, yout, title="decoder",
     dims=r"$m \times m$")
mask(ax, 11.55, 1.49, 3, 4, lambda i, j: True, [""] * 3, xin, title="cross",
     dims=r"$m \times n$")
label(ax, 10.35, 0.5, "sees: input both ways, output left only", size=SMALL + 1,
      color=GREY)
label(ax, 10.35, 0.15, "pretrained on: denoising spans", size=SMALL + 1, color=GREY)

save(fig, "s61_family_masks")
