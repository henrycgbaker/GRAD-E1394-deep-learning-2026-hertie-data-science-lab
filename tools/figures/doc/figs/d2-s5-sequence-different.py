"""S5 A4: what makes a sequence different from a table row. Four click-through frames on one canvas.
  1  a table row and the same row with its columns reordered: nothing lost (redrawn in the look of s4-tabular-step2:
     the same columns, values, order and ochre header tint)
  2  + 1 any length: a sentence of 5 tokens and one of 50
  3  + 2 order matters: 'the court overturned the ban' is not 'the ban overturned the court'
  4  + 3 far-apart dependencies: 'it' at position 45 refers to 'ban' at position 5, 40 tokens back
The newest panel's heading is in ink, the earlier ones fade to grey. Tokens are data: grey boxes.
Outputs: d2-s5-sequence-different-1.png ... -4.png, d2-s5-sequence-different.gif, d2-s5-sequence-different.png (= 4)."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from s34_common import Canvas, rect, tint, OCHRE, MUTED, OUT

NAME = "d2-s5-sequence-different"
INK = "#111111"
TOKF, TOKE = "#f1f1f1", "#9a9a9a"            # token boxes: data grey
T = lambda s: r"$\mathrm{" + s.replace(" ", r"\ ") + "}$"   # noqa: E731
B = lambda s: r"$\mathbf{" + s.replace(" ", r"\ ").replace("-", r"}\text{-}\mathbf{") + "}$"   # noqa: E731

# ---- the table (s4-tabular-steps: same columns, values and reordering)
COLS = ["age", "income", "district", "household"]
VALS = ["34", "52{,}000", "Mitte", "3"]
ORDER = [2, 0, 3, 1]
TW, TH, TX0 = 210, 72, 50
TY1, TY2 = 280, 550

# ---- the sequence panels
CW, CH = 2400, 1040
XR = 980                                     # left edge of the right-hand panels
SENT = ["the", "court", "overturned", "the", "ban"]
SWAP = ["the", "ban", "overturned", "the", "court"]
HEAD_Y = {1: 75, 2: 375, 3: 690}
TOK_H, TOK_FS, GAP = 58, 21, 12


def table_row(c, y, idx):
    for k, j in enumerate(idx):
        x = TX0 + k * TW
        rect(c, x, y, TW, TH, fc=tint(OCHRE, 0.18), lw=2)
        rect(c, x, y + TH, TW, TH, fc="white", lw=2)
        c.text(x + TW / 2, y + TH / 2, T(COLS[j]), fs=21)
        c.text(x + TW / 2, y + 1.5 * TH, T(VALS[j]), fs=23)


def width(c, s, fs):
    """Width of a text in canvas units."""
    t = c.ax.text(0, 0, s, fontsize=fs)
    bb = t.get_window_extent(c.fig.canvas.get_renderer())
    t.remove()
    inv = c.ax.transData.inverted()
    return abs(inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0])


def token_boxes(c, x0, y, words, bold=()):
    """A strip of token boxes, each as wide as its word; returns the box centres."""
    xs = []
    for k, w in enumerate(words):
        bw = width(c, T(w), TOK_FS) + 36
        hot = k in bold
        c.ax.add_patch(FancyBboxPatch((x0, y - TOK_H / 2), bw, TOK_H, boxstyle="round,pad=0,rounding_size=8",
                                      fc=TOKF, ec=INK if hot else TOKE, lw=3.4 if hot else 2.2, zorder=3))
        c.text(x0 + bw / 2, y, (B if hot else T)(w), fs=TOK_FS, color=INK)
        xs.append(x0 + bw / 2)
        x0 += bw + GAP
    return xs, x0 - GAP


def blanks(c, x0, y, n, w, gap):
    """n unlabelled token boxes (the rest of a long text)."""
    for k in range(n):
        c.ax.add_patch(Rectangle((x0 + k * (w + gap), y - TOK_H / 2), w, TOK_H, fc=TOKF, ec=TOKE, lw=1.4, zorder=3))
    return x0 + n * (w + gap) - gap


def heading(c, k, s, cur):
    c.text(XR, HEAD_Y[k], B(f"{k} · {s}"), fs=24, ha="left", color=INK if cur else "#9a9a9a")


def draw(frame):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    # ---- frame 1: the table row, reordered, nothing lost
    table_row(c, TY1, range(4))
    table_row(c, TY2, ORDER)
    c.text(TX0 + 2 * TW, (TY1 + 2 * TH + TY2) / 2, r"$=$", fs=50)
    c.text(TX0 + 2 * TW, TY2 + 2 * TH + 62, T("columns reordered: nothing lost"), fs=22, color=MUTED)
    c.text(TX0 + 2 * TW, TY1 - 70, B("a table row"), fs=24, color=INK if frame == 1 else "#9a9a9a")
    if frame >= 2:
        c.ax.plot([XR - 45, XR - 45], [40, CH - 40], color="#dddddd", lw=2.4, zorder=0)
    # ---- 1 any length
    if frame >= 2:
        heading(c, 1, "any length", frame == 2)
        y = 165
        _, xe = token_boxes(c, XR, y, SENT)
        c.text(xe + 30, y, r"$T = 5$", fs=22, ha="left")
        y = 258
        xe = blanks(c, XR, y, 50, 20, 4)
        c.text(xe + 30, y, r"$T = 50$", fs=22, ha="left")
    # ---- 2 order matters
    if frame >= 3:
        heading(c, 2, "order matters", frame == 3)
        ya, yb = 460, 600
        xs, xe = token_boxes(c, XR, ya, SENT, bold=(1, 4))
        token_boxes(c, XR, yb, SWAP, bold=(1, 4))
        xm = (XR + xe) / 2
        c.text(xm, (ya + yb) / 2, r"$\neq$", fs=40)
        c.text(xe + 30, (ya + yb) / 2, T("tokens reordered:"), fs=21, ha="left", color=MUTED)
        c.text(xe + 30, (ya + yb) / 2 + 40, T("meaning changed"), fs=21, ha="left", color=MUTED)
    # ---- 3 far-apart dependencies
    if frame >= 4:
        heading(c, 3, "far-apart dependencies", True)
        y = 950
        xs, xe = token_boxes(c, XR, y, SENT, bold=(4,))
        xe = blanks(c, xe + GAP, y, 39, 10, 4)                  # positions 6 .. 44
        xit, _ = token_boxes(c, xe + GAP, y, ["it"], bold=(0,))
        x_ban, x_it = xs[4], xit[0]
        c.ax.add_patch(FancyArrowPatch((x_it, y - TOK_H / 2 - 6), (x_ban, y - TOK_H / 2 - 6), arrowstyle="-|>",
                                       mutation_scale=26, lw=3.4, color="#4a4a4a", zorder=4, shrinkA=0, shrinkB=0,
                                       connectionstyle="arc3,rad=0.32"))
        peak = y - TOK_H / 2 - 6 - 0.32 * (x_it - x_ban) / 2          # top of the arc (arc3: half the offset)
        c.text((x_ban + x_it) / 2, peak - 34, T("40 tokens back"), fs=22, color=INK)
        c.text(x_ban, y + TOK_H / 2 + 30, r"$5$", fs=19, color=MUTED)
        c.text(x_it, y + TOK_H / 2 + 30, r"$45$", fs=19, color=MUTED)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    N = 4
    durs = [2400, 2400, 2600, 5000]
    frames = []
    for k in range(1, N + 1):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(N).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print("frames", N)
