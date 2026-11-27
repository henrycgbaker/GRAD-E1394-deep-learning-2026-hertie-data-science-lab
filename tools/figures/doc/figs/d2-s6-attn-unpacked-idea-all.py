"""S7 "One token's view" (Henry, 2026-11-27: "create an equivalent slide: But now every token at the same time").
The every-token counterpart of the idea figure (d2-s6-c-idea-1..4, in d2-s6-attn-unpacked.idea): no numbers, no
shapes; the same sentence on top, then one blend strip per token, each split in the proportions of that token's row
of A (the tuned example's real weights), segment shade plum by weight (as the idea figure's strip), the word named
where the segment is wide enough. Rows read "new <word>" in blue down the left.
Frames: 1 the sentence, every row an empty dashed strip; 2 row it filled (the strip from the slide before), its
label and strip boxed in the score template (blue, alpha 0.22, lw 5); 3 every row filled at once, nothing
highlighted (= final build).
Writes d2-s6-c-idea-all-1..3.png, d2-s6-c-idea-all-final.png and d2-s6-c-idea-all.gif."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
A, SENT, n, IT = u.A, u.SENT, u.n, u.IT
W_, H_ = 2000, 1100
X0, L = 420, 1460                        # strips
Y0, SH, GAP = 210, 70, 26
AMAX = A.max()


def colour(a):
    return u.mix("#ffffff", u.PLUM, 0.25 + 0.65 * a / AMAX)


def frame(stage):
    c = u.Canvas(W_, H_)
    # the sentence, spaced as in the idea figure
    fs, gap = 36, 34
    r = c.fig.canvas.get_renderer()
    widths = []
    for w in SENT:
        t = c.ax.text(0, 0, u.it(w), fontsize=fs)
        widths.append(t.get_window_extent(r).width * (W_ / (c.fig.get_size_inches()[0] * c.fig.dpi)))
        t.remove()
    x = (W_ - sum(widths) - gap * (n - 1)) / 2
    for k, w in enumerate(SENT):
        c.text(x + widths[k] / 2, 90, u.it(w), fs=fs, color=u.INK)
        x += widths[k] + gap
    for i in range(n):
        y = Y0 + i * (SH + GAP)
        filled = stage == 3 or (stage == 2 and i == IT)
        hl = stage == 2 and i == IT
        c.text(X0 - 24, y + SH / 2, r"$\mathrm{new}\ \mathit{" + SENT[i] + "}$", fs=26,
               color=u.BLUE if (filled or hl) else u.LIGHTTXT, ha="right")
        if not filled:
            c.ax.add_patch(Rectangle((X0, y), L, SH, fc="white", ec="#c9c9c9", lw=1.4, ls=(0, (3, 3)), zorder=2))
            continue
        xx = X0
        for k in range(n):
            wk = L * A[i, k]
            c.ax.add_patch(Rectangle((xx, y), wk, SH, fc=colour(A[i, k]), ec="white", lw=2, zorder=3))
            if A[i, k] >= 0.15 and wk > 20 * len(SENT[k]) + 40:   # name the main ingredients that fit
                c.text(xx + wk / 2, y + SH / 2, u.it(SENT[k]), fs=24, color=u.INK if A[i, k] < 0.4 else "white", z=5)
            xx += wk
        if hl:
            c.ax.add_patch(Rectangle((X0 - 220, y - 8), L + 228, SH + 16, fc=u.BLUE, ec="none", alpha=0.22,
                                     zorder=1))
            c.ax.add_patch(Rectangle((X0 - 220, y - 8), L + 228, SH + 16, fc="none", ec=u.BLUE, lw=5, zorder=6))
    u.save(c, f"d2-s6-c-idea-all-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in (1, 2, 3):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-idea-all-{s}.png")).convert("RGB")
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-idea-all-3.png"), os.path.join(HERE, "d2-s6-c-idea-all-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-idea-all.gif"), save_all=True, append_images=frames[1:],
                   duration=[2200, 2800, 5000], loop=0, optimize=True)
    print("idea-all: 3 frames")
