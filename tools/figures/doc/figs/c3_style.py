"""c3_style: the agreed look (option C3) for vectors and matrices in the DL workshop figures, matched to the network
diagrams: square cells, a mid-dark inner grid, one thin outer frame (1.9, just heavier than the 1.6 grid; near-black for data, the weight colour for weights) (no rounding), and only a light,
suggestive shade by value. Data passing through the network is greyscale; learned weights take their colour.
    block(c, x0, y0, vals, weight=None, nums=False, show=True, S=54, scale=None)
      vals    2-D array (rows x cols); None values allowed only with show=False
      weight  None for data (grey), or the weight's colour (hex) for a learned weight
      nums    print the values (1 decimal) in ink inside the cells
      show    False draws dashed empty placeholders (the click-through 'not yet computed' state)
      scale   max |v| to normalise by (default: the block's own max |v|)
    Returns (w, h) of the block in canvas units.
Shades: data g = 0.88 - 0.09 v (v in [-1, 1]); probabilities/nonnegative: use prob=True, g = 0.95 - 0.30 p;
weights: tint(colour, 0.14 + 0.32 |v|). Grid #6e6e6e (data) or the weight colour; frame #2a2a2a or the colour."""
import numpy as np
from matplotlib.patches import Rectangle

GRID = "#6e6e6e"
FRAME = "#2a2a2a"
INK = "#111111"


def tint(hexcol, t):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return (1 - t + t * r, 1 - t + t * g, 1 - t + t * b)


def shade(v, weight=None, prob=False):
    if weight is not None:
        return tint(weight, 0.14 + 0.32 * min(1.0, abs(v)))
    if prob:
        g = 0.95 - 0.30 * float(np.clip(v, 0, 1))
    else:
        g = 0.88 - 0.09 * float(np.clip(v, -1, 1))
    return (g, g, g)


def block(c, x0, y0, vals, weight=None, nums=False, show=True, S=54, scale=None, prob=False, fs=None,
          frame_lw=1.9, grid_lw=1.6, z=2, edge=None, data_tint=None):
    """edge: colour for grid + frame of a DATA block (data made by a coloured weight, e.g. Q from W_Q);
    data_tint: colour for a very pale value-tint of a DATA block (lighter than the weight's own tint)."""
    vals = np.atleast_2d(np.asarray(vals, float))
    R, C = vals.shape
    w, h = C * S, R * S
    if not show:
        for i in range(R):
            for j in range(C):
                c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc="white", ec="#c9c9c9", lw=1.2,
                                         ls=(0, (3, 3)), zorder=z))
        return w, h
    m = scale if scale else (np.abs(vals).max() or 1.0)
    gc = GRID if weight is None else weight
    fc0 = FRAME if weight is None else weight
    if edge is not None:
        gc = fc0 = edge
    for i in range(R):
        for j in range(C):
            v = vals[i, j] if prob else vals[i, j] / m
            fcell = tint(data_tint, 0.05 + 0.16 * min(1.0, abs(v))) if data_tint else shade(v, weight, prob)
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fcell, ec=gc,
                                     lw=grid_lw, zorder=z))
            if nums:
                t = f"{vals[i, j]:.1f}".replace("-", "−")
                c.text(x0 + (j + .5) * S, y0 + (i + .5) * S, t, fs=fs or max(8, S * 0.2), color=INK, z=z + 3)
    c.ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=fc0, lw=frame_lw, zorder=z + 2, joinstyle="miter"))
    return w, h


def highlight(c, x0, y0, rows, cols, S=54, color="#c9a24f", lw=4.5, z=6):
    """A key-idea box (ochre by default) round rows x cols cells starting at the cell (x0, y0)."""
    c.ax.add_patch(Rectangle((x0, y0), cols * S, rows * S, fc="none", ec=color, lw=lw, zorder=z, joinstyle="miter"))


ACT = "#b3302f"


def activation(c, x0, x1, y, label, fs=24):
    """An activation between two blocks: a red arrow with its name written above in red (no neuron icon)."""
    c.ax.annotate("", xy=(x1, y), xytext=(x0, y),
                  arrowprops=dict(arrowstyle="-|>", color=ACT, lw=3.6, mutation_scale=28), zorder=4)
    c.text((x0 + x1) / 2, y - 34, label, fs=fs, color=ACT)


def glow(c, x0, y0, w, h, col, n=7, step=2.6, z=1):
    """A soft halo in a weight's colour round a DATA block that the weight produced (Q from W_Q, K from W_K, ...):
    the block itself stays grey with the ink frame. Lift the block's name ~18 units so it clears the halo."""
    for i in range(n, 0, -1):
        pad = i * step
        c.ax.add_patch(Rectangle((x0 - pad, y0 - pad), w + 2 * pad, h + 2 * pad, fc=tint(col, 0.75), ec="none",
                                 alpha=0.20, zorder=z))
