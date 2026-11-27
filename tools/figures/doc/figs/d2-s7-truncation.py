"""d2-s7-truncation: what truncation=True, max_length=512 does to a long text (slide "One tokeniser call builds the
batch", its Try it: a 2,000-token report sent to BERT).

Drawn to scale: 0.85 canvas units per token. BERT reads at most 512 positions, two of them [CLS] and [SEP], so the
tokeniser keeps the first 510 tokens of the text and drops the other 2,000 - 510 = 1,490 without a warning.
The fix: split the text into chunks of at most 510 tokens (510 + 510 + 510 + 470 = 2,000), run each chunk
through the model, and combine the outputs (e.g. average the chunk vectors or the class probabilities).
Frames (one canvas)
  -1  the report: 2,000 tokens, BERT's window of 512 to scale
  -2  truncation: [CLS] + first 510 + [SEP] read, 1,490 dropped silently
  -3  chunking: four windows, each through the model, outputs combined
d2-s7-truncation.png = frame 3."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, DATA, BLUE, C_HEAD, tint, W, T, rbox, arr, line, snap, \
    write_gif

N, MAXLEN = 2000, 512
KEEP = MAXLEN - 2
DROP = N - KEEP
CHUNKS = [min(KEEP, N - s) for s in range(0, N, KEEP)]
assert DROP == 1490 and CHUNKS == [510, 510, 510, 470] and sum(CHUNKS) == N

CW, CH = 2400, 1060
X0 = 130                         # token 0
F = 0.85                         # canvas units per token
Y = 250                          # strip top
H = 90
SP = 34                          # [CLS] / [SEP] cap width (drawn outside the token scale)


def hatch(c, x, y, w, h, z=3):
    c.ax.add_patch(Rectangle((x, y), w, h, fc="#f0f0f0", ec="#cfcfcf", lw=0, hatch="//", zorder=z))
    c.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#bdbdbd", lw=2, zorder=z + 1))


def strip(c, x, w, fc=DATA, ec="#8a8a8a", y=Y, h=H, z=3):
    c.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=2.2, zorder=z))


def caps(c, x0, x1, y=Y, h=H, col=BLUE):
    for x in (x0 - SP, x1):
        c.ax.add_patch(Rectangle((x, y), SP, h, fc=tint(col, .55), ec=col, lw=2.2, zorder=5))


def brace(c, x0, x1, y, text, color=DARK, fs=24, below=True):
    d = 18 if below else -18
    c.ax.plot([x0, x0, x1, x1], [y, y + d, y + d, y], color=color, lw=2.6, zorder=4)
    c.text((x0 + x1) / 2, y + d + (34 if below else -34), text, fs=fs, color=color)


def draw(k):
    c = Canvas(CW, CH)
    c.text(X0, Y - 60, W("a 2,000-token report"), fs=27, ha="left")
    if k == 1:
        strip(c, X0, N * F)
        c.ax.add_patch(Rectangle((X0, Y - 14), MAXLEN * F, H + 28, fc="none", ec=BLUE, lw=4, zorder=6))
        brace(c, X0, X0 + MAXLEN * F, Y + H + 34, "", color=BLUE)
        c.text(X0, Y + H + 95, W("BERT reads at most 512 positions"), fs=24, color=BLUE, ha="left")
        brace(c, X0, X0 + N * F, Y + H + 170, W("2,000 tokens, to scale"), color=MUTED)
        return c
    if k == 2:
        k_, d_ = KEEP * F, DROP * F
        strip(c, X0 + SP, k_)
        caps(c, X0 + SP, X0 + SP + k_)
        hatch(c, X0 + 2 * SP + k_, Y, d_, H)
        c.text(X0 + 2 * SP + k_ + d_ / 2, Y + H / 2, W("dropped, no warning"), fs=26, color=DARK, z=8)
        brace(c, X0 + SP, X0 + SP + k_, Y + H + 20, W("first 510 tokens read"), color=BLUE)
        brace(c, X0 + 2 * SP + k_, X0 + 2 * SP + k_ + d_, Y + H + 20, W("1,490 tokens never seen"), color=DARK)
        return c
    # k == 3: chunk it
    x = X0
    outs = []
    for i, n in enumerate(CHUNKS):
        xs = x + SP
        strip(c, xs, n * F)
        caps(c, xs, xs + n * F)
        c.text(xs + n * F / 2, Y + H / 2, rf"${n}$", fs=26, z=8)
        xm = xs + n * F / 2
        arr(c, (xm, Y + H + 10), (xm, Y + H + 100), color=DARK, lw=3, head=22)
        rbox(c, xm, Y + H + 160, 220, 110, W("BERT"), ec="#4a4a4a", fc="white", lw=3, fs=26, r=14)
        arr(c, (xm, Y + H + 220), (xm, Y + H + 300), color=DARK, lw=3, head=22)
        for j in range(5):
            c.ax.add_patch(Rectangle((xm - 75 + j * 30, Y + H + 305), 30, 40, fc=tint(C_HEAD, .35 + .1 * ((i + j) % 4)),
                                     ec="white", lw=2, zorder=4))
        outs.append(xm)
        x = xs + n * F + SP + 60
    yv = Y + H + 345
    xc = (outs[0] + outs[-1]) / 2
    for xm in outs:
        line(c, (xm, yv + 4), (xm, yv + 50), color="#9a9a9a", lw=2.8)
    line(c, (outs[0], yv + 50), (outs[-1], yv + 50), color="#9a9a9a", lw=2.8)
    arr(c, (xc, yv + 50), (xc, yv + 110), color=DARK, lw=3.2, head=24)
    rbox(c, xc, yv + 160, 900, 90, W("combine: average the four outputs"), ec=C_HEAD, fc=tint(C_HEAD, .15), lw=3, fs=26, r=14)
    return c


def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


draw = _crop(draw, 150, 960)


if __name__ == "__main__":
    name = "d2-s7-truncation"
    frames = [snap(draw(k), f"{name}-{k}") for k in (1, 2, 3)]
    write_gif(frames, [2500, 3000, 4000], f"{name}.gif")
    draw(3).save(name, OUT)
    print(name, "3 frames; chunks", CHUNKS)
