"""d2-s7-padding-batch: stack texts of different lengths into one tensor (redraw of the old
"a 40-token text gets padding" figure in the S6 grammar).
Numbers are the slide's try-it, so picture and answer agree: three texts of 12, 40 and 7 tokens are padded to the
longest, n = 40; the ids are b x n = 3 x 40 with 28 + 0 + 33 = 61 padding tokens; after the embedding (BERT-base,
d = 768) the batch is b x n x d = 3 x 40 x 768. Texts never interact: attention mixes rows only within one slab.
Frames (one canvas):  -1 the ids, padded (3 x 40, 61 [PAD])  |  -2 + the embedded batch as three n x d slabs.
Colours (S6 grammar): data grey, padding hatched pale grey, E blue only in its name."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle, Polygon
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, DATA, C_E, W, T, arr, snap, write_gif

LENS = [12, 40, 7]
n, d, b = max(LENS), 768, len(LENS)
NPAD = sum(n - L for L in LENS)                     # 61
CW, CH = 2600, 1500
PADC, HATCH = "#f0f0f0", "#cfcfcf"
X0, CS, YS = 330, 52, [220, 310, 400]               # id strips: left, cell width, row tops
RH = 62


def hatched(c, x, y, w, h, z=3):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=PADC, ec=HATCH, lw=0, hatch="//", zorder=z))


def strips(c):
    for k, (L, y) in enumerate(zip(LENS, YS)):
        c.text(X0 - 24, y + RH / 2, W(f"text {k + 1}") + rf"$\ ({L})$", fs=27, ha="right")
        for j in range(n):
            x = X0 + j * CS
            if j < L:
                c.ax.add_patch(Rectangle((x, y), CS, RH, fc=DATA, ec="white", lw=1.6, zorder=3))
            else:
                hatched(c, x + .8, y + .8, CS - 1.6, RH - 1.6)
        if L < n:
            c.text(X0 + (L + n) / 2 * CS, y + RH / 2, rf"${n - L}$" + W(" [PAD]"), fs=26, color=DARK, z=6,
                   bbox=dict(fc=PADC, ec="none", pad=2))
    c.ax.add_patch(Rectangle((X0, YS[0]), n * CS, YS[-1] + RH - YS[0], fc="none", ec="#8a8a8a", lw=2.4, zorder=5))
    c.text(X0 + n * CS / 2, YS[0] - 45, r"$\mathrm{input\_ids}:\ b \times n = 3 \times 40$" + W(", padded to the longest"),
           fs=28)
    c.text(X0 + n * CS / 2, YS[-1] + RH + 48, rf"$28 + 0 + 33 = {NPAD}$" + W(" padding tokens"), fs=26, color=MUTED)


def slabs(c):
    """Three n x d slabs, one behind the other (depth = b)."""
    w, h, rows = 470, 470, n
    rh = h / rows
    dx, dy = 95, -70                                   # offset per slab (towards the back)
    x0, y0 = 980, 830
    for k in reversed(range(b)):                       # back slab first
        ox, oy = x0 + k * dx, y0 + k * dy
        L = LENS[k]
        c.ax.add_patch(Rectangle((ox, oy), w, L * rh, fc=DATA, ec="none", zorder=10 - k))
        hatched(c, ox, oy + L * rh, w, (rows - L) * rh, z=10 - k)
        for r in range(1, rows):
            c.ax.plot([ox, ox + w], [oy + r * rh, oy + r * rh], color="white", lw=.8, zorder=10.2 - k)
        c.ax.add_patch(Rectangle((ox, oy), w, h, fc="none", ec="#6a6a6a", lw=2.6, zorder=10.3 - k))
        c.text(ox + w + 18 if k == b - 1 else ox + w - 14, oy + 26, W(f"text {k + 1}"), fs=25,
               color=DARK, ha="left" if k == b - 1 else "right", z=11)
    # axis labels
    c.text(x0 - 30, y0 + h / 2, r"$n = 40$", fs=27, ha="right")
    c.text(x0 + w / 2, y0 + h + 42, r"$d = 768$", fs=27)
    c.ax.add_patch(Polygon([(x0 + w + 20, y0 + h - 10), (x0 + w + 20 + (b - 1) * dx, y0 + h - 10 + (b - 1) * dy)],
                           closed=False, fill=False, ec="#6a6a6a", lw=2.2, zorder=2))
    c.text(x0 + w + 40 + (b - 1) * dx / 2 + 20, y0 + h - 10 + (b - 1) * dy / 2 + 10, r"$b = 3$", fs=27, ha="left")
    c.text(x0 + w / 2 + (b - 1) * dx / 2, y0 + h + 110, r"$X:\ b \times n \times d = 3 \times 40 \times 768$", fs=30)
    # the reading on the right
    xr = 1880
    for i, (line, col) in enumerate([("texts never interact:", DARK), ("attention mixes rows", DARK),
                                      ("only within one slab", DARK), ("", DARK), ("padding rows are hidden", MUTED),
                                      ("by the attention mask", MUTED)]):
        if line:
            c.text(xr, 860 + 64 * i, W(line), fs=27, ha="left", color=col)
    # from the ids to the slabs
    xa = X0 + n * CS / 2
    arr(c, (xa, YS[-1] + RH + 90), (xa, 680), color="#6a6a6a", lw=3.6, head=26)
    t = c.ax.text(xa + 30, 610, W("embed: each id picks its row of"), fontsize=27, ha="left", va="center",
                  color=DARK, zorder=7)
    c.fig.canvas.draw()
    bb = t.get_window_extent(c.fig.canvas.get_renderer()).transformed(c.ax.transData.inverted())
    c.text(bb.x1 + 12, 610, r"$E$", fs=30, color=C_E, ha="left")


CAPS = ["a batch of three texts: pad the short ones to the longest",
        "embedded, the batch is one tensor: $b \\times n \\times d$"]


def draw(k):
    c = Canvas(CW, CH)
    c.text(CW / 2, 60, T(CAPS[k]), fs=31)
    strips(c)
    if k >= 1:
        slabs(c)
    return c


if __name__ == "__main__":
    name = "d2-s7-padding-batch"
    frames = [snap(draw(k), f"{name}-{k + 1}") for k in range(2)]
    draw(1).save(name, OUT)
    write_gif(frames, [3000, 4500], f"{name}.gif")
    print(name, "padding tokens:", NPAD)
