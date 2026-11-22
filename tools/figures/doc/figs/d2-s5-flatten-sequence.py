"""S5 A5/A6: feed a sentence to an MLP by flattening it, and what goes wrong (the S5 twin of Day 1 S4's
'Problem #1 / Problem #2' figures: s4-tile-to-row-v4 and s4-tile-to-dense-v4). Three frames on one canvas.
  1  X (T x d = 5 x 3) for 'the court overturned the ban' flattened into one row x of T*d = 15 numbers, wired into
     one dense unit; its weight vector w (15 x 1) sits in T = 5 blocks of d = 3, one block per position
  2  a 6-token sentence ('... yesterday'): x has 18 numbers, w has no weights for position 6: a shape error
  3  'court' at position 2 here and at position 4 in 'today the high court ruled': the same three numbers meet
     weight block 2 in one sentence and block 4 in the other (the same word, learned twice)
Numbers: embeddings E[word] in R^3, hand-picked to 1 decimal (the same word has the same row);
x is X read row by row, shaded with the same grey per value; w is shaded only (weights blue, bias grey).
Outputs: d2-s5-flatten-sequence-1.png ... -3.png, d2-s5-flatten-sequence.gif, d2-s5-flatten-sequence.png (= 3)."""
import io
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image
from d2_common import Canvas, OUT, ACT, BLUE, MUTED, INK, tint

NAME = "d2-s5-flatten-sequence"
SENT_A = ["the", "court", "overturned", "the", "ban"]
SENT_6 = SENT_A + ["yesterday"]
SENT_B = ["today", "the", "high", "court", "ruled"]
D = 3
EMB = {w: np.array(v) for w, v in {          # hand-picked rows of E (one per word; the same word, the same row)
    "the": [0.2, -0.5, 0.1], "court": [0.8, 0.3, -0.6], "overturned": [-0.4, 0.9, 0.5], "ban": [-0.7, -0.2, 0.6],
    "yesterday": [0.5, -0.8, -0.3], "today": [0.6, -0.6, -0.1], "high": [-0.3, 0.4, -0.8],
    "ruled": [-0.6, 0.7, 0.2]}.items()}
rng = np.random.default_rng(11)
WV = rng.uniform(0.25, 0.9, 5 * D)                    # shading of the 15 weights (illustrative)
GREY_B = "#9a9a9a"                                    # the bias: neutral grey

# ---- layout
CW, CH = 2400, 960
SMW, SMH = 84, 56                                     # X matrix cells (wide enough for -0.6)
XM, YM = 240, 500                                     # X matrix top-left
S, GB = 62, 30                                        # row cells, gap between blocks
XB = 650                                              # first block of the rows
PITCH = D * S + GB
YW, YX, YTOK, YPOS, YB, YBTOK = 410, 500, 600, 642, 700, 800
UX, UY, UR = XB + (5 * PITCH - GB) / 2, 130, 56
XL = XB + 6 * PITCH + 20                              # right-hand row labels (clear of a 6th block)


def grey(v):
    g = 0.95 - 0.55 * (v + 0.9) / 1.8
    return (g, g, g)


def block_x(t):
    return XB + t * PITCH


def row(c, y, words, outline=()):
    for t, w in enumerate(words):
        for j, v in enumerate(EMB[w]):
            c.ax.add_patch(Rectangle((block_x(t) + j * S, y), S, S, fc=grey(v), ec="#8a8a8a", lw=1.6, zorder=3))
        if t in outline:
            c.ax.add_patch(Rectangle((block_x(t) - 5, y - 5), D * S + 10, S + 10, fc="none", ec=INK, lw=4.2,
                                     zorder=5))


def tokens(c, y, words, bold=()):
    for t, w in enumerate(words):
        f = "mathbf" if t in bold else "mathrm"
        c.text(block_x(t) + D * S / 2, y, rf"$\{f}{{{w}}}$", fs=21, color=INK)


def matrix(c, words):
    for i, w in enumerate(words):
        for j, v in enumerate(EMB[w]):
            c.ax.add_patch(Rectangle((XM + j * SMW, YM + i * SMH), SMW, SMH, fc=grey(v), ec="#8a8a8a", lw=1.6,
                                     zorder=3))
            c.text(XM + (j + 0.5) * SMW, YM + (i + 0.5) * SMH, rf"${v:.1f}$", fs=16,
                   color="white" if grey(v)[0] < 0.55 else INK)
        c.text(XM - 16, YM + (i + 0.5) * SMH, rf"$\mathrm{{{w}}}$", fs=19, ha="right", color=INK)
    c.ax.add_patch(Rectangle((XM, YM), D * SMW, len(words) * SMH, fc="none", ec=INK, lw=3.0, zorder=4))
    c.text(XM + D * SMW / 2, YM + len(words) * SMH + 40, rf"$X\ \ (T \times d = {len(words)} \times {D})$", fs=21,
           color=INK)


def weights(c, hot=None):
    """w in 5 blocks; lines from every weight to the unit. hot = blocks to keep in full colour."""
    for t in range(5):
        on = hot is None or t in hot
        for j in range(D):
            k = t * D + j
            x = block_x(t) + j * S
            c.ax.add_patch(Rectangle((x, YW), S, S, fc=tint(BLUE, WV[k] if on else 0.18), ec="white", lw=2,
                                     zorder=3))
            p, q = np.array([x + S / 2, YW]), np.array([UX, UY])
            q = q + (p - q) / np.linalg.norm(p - q) * (UR + 6)
            c.ax.plot([p[0], q[0]], [p[1], q[1]], color=BLUE if on else "#d6d6d6", lw=2.2 if hot and on else 1.5,
                      zorder=1, solid_capstyle="round")
        c.ax.add_patch(Rectangle((block_x(t), YW), D * S, S, fc="none", ec=BLUE if on else "#c9d6e2", lw=3.0,
                                 zorder=4))


def unit(c):
    c.node((UX, UY), UR, icon="sigmoid", icon_color=ACT)
    c.text(UX + UR + 24, UY - 18, r"$g(x\,w + b)$", fs=22, ha="left", color=INK)
    c.text(UX + UR + 24, UY + 28, r"$\mathrm{one\ unit}$", fs=19, ha="left", color=MUTED)
    bx, by = UX - 175, UY + 70                        # the bias, grey, from the lower left
    c.ax.add_patch(plt.Circle((bx, by), 9, color=GREY_B, zorder=3))
    c.ax.add_patch(FancyArrowPatch((bx + 8, by - 4), (UX - UR * 0.88, UY + UR * 0.45), arrowstyle="-|>",
                                   mutation_scale=20, lw=2.6, color=GREY_B, shrinkA=0, shrinkB=0, zorder=2))
    c.text(bx - 16, by + 4, r"$b$", fs=22, ha="right", color=GREY_B)


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    words = SENT_6 if k == 2 else SENT_A
    T = len(words)
    matrix(c, words)
    c.ax.add_patch(FancyArrowPatch((XM + D * SMW + 16, YX + S / 2), (XB - 18, YX + S / 2), arrowstyle="-|>",
                                   mutation_scale=24, lw=3.4, color="#808080", shrinkA=0, shrinkB=0, zorder=2))
    c.text((XM + D * SMW + XB) / 2, YX - 30, r"$\mathrm{flatten}$", fs=21, color=INK)
    unit(c)
    weights(c, hot=(1, 3) if k == 3 else None)
    row(c, YX, words, outline=(1,) if k == 3 else ())
    tokens(c, YTOK, words, bold=(1,) if k == 3 else ())
    c.text(XL, YPOS, r"$\mathrm{position}$", fs=19, ha="left", color=MUTED)
    for t in range(T):
        c.text(block_x(t) + D * S / 2, YPOS, rf"${t + 1}$", fs=19, color=MUTED)
    c.text(XL, YW + S / 2, r"$w\ \ (15 \times 1)$", fs=22, ha="left", color=BLUE)
    c.text(XL, YX + S / 2, rf"$x\ \ (1 \times {T * D})$", fs=22, ha="left", color=INK)
    if k == 2:                                        # position 6 has no weights
        x6 = block_x(5)
        for j in range(D):
            c.ax.add_patch(Rectangle((x6 + j * S, YW), S, S, fc="white", ec="#9a9a9a", lw=2, ls=(0, (4, 3)),
                                     zorder=3))
            c.text(x6 + (j + 0.5) * S, YW + S / 2, r"$?$", fs=22, color="#8a8a8a")
        c.text(x6 + D * S / 2, YW - 34, r"$\mathrm{no\ weights}$", fs=20, color=INK)
        c.text(UX, 905, r"$\mathrm{shape\ error:\ 18\ numbers\ in,\ 15\ weights\ per\ unit}$", fs=23, color=INK)
    if k == 3:                                        # the same word, two positions, two weight blocks
        for t in (1, 3):
            c.ax.add_patch(Rectangle((block_x(t) - 12, YW - 12), D * S + 24, YB + S + 12 - (YW - 12),
                                     fc=tint(BLUE, 0.12), ec="none", zorder=0))
        row(c, YB, SENT_B, outline=(3,))
        tokens(c, YBTOK, SENT_B, bold=(3,))
        c.text(XL, YB + S / 2, r"$\mathrm{another\ sentence}$", fs=21, ha="left", color=MUTED)
        c.text(UX, 905, r"$\mathit{court}\ \mathrm{meets\ block\ 2\ here,\ block\ 4\ there:\ }"
                        r"\mathbf{the\ same\ word,\ learned\ twice}$", fs=22, color=INK)
    return c


def png(c, dpi=100):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    N = 3
    durs = [3000, 3000, 5000]
    frames = []
    for k in range(1, N + 1):
        c = draw(k)
        c.fig.savefig(f"{OUT}/{NAME}-{k}.png", dpi=250, facecolor="white")
        frames.append(png(c))
    draw(N).save(NAME, OUT)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/{NAME}.gif", save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
    print({w: EMB[w].tolist() for w in EMB}, "| frames", N)
