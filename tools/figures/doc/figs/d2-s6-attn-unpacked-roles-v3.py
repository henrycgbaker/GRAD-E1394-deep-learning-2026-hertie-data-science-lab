"""S7 "One token, three roles" (Henry, 2026-11-27: "sync this up to new frames of the above full matrix figure: at each
click through it highlights the relevant row vector for that token: it in query, ban in key and ban in value").
The full-matrix build of d2-s6-attn-unpacked-projections-v4 (X through W_Q, W_K, W_V into Q, K, V, every cell numbered),
with the bullets' rows picked out one click at a time in the score template (row shaded in its own colour, alpha 0.22,
boxed in that colour, lw 5; its word beside the matrix in that colour):
  0 nothing highlighted (= the projections figure's last frame, so the slide opens where that one ended);
  1 + row it of Q (blue)        <- bullet Query;
  2 + row ban of K (ochre)      <- bullet Key;
  3 + row ban of V (teal)       <- bullet Value.
Second example (Henry: "click through replace, and run another example"): the first example's rows clear and
  4 row was of Q (blue)         <- bullet Query (was looks for its subject);
  5 + row it of K (ochre)       <- bullet Key;
  6 + row it of V (teal)        <- bullet Value   (A: was puts 0.43 on it, its largest weight).
Highlights accumulate within an example, as the bullets do. Final build (static, house rule: nothing highlighted) =
frame 0. Writes d2-s6-c-roles-v3-0..6.png, d2-s6-c-roles-v3-final.png and d2-s6-c-roles-v3.gif."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


p4 = load("p4", "d2-s6-attn-unpacked-projections-v4.py")
u = p4.u
from c3_style import block

n, d, dk, IT, BAN = u.n, u.d, u.dk, u.IT, u.BAN
S, G, W_, H_, xX, yc, xW, xO, bh, ys = p4.S, p4.G, p4.W_, p4.H_, p4.xX, p4.yc, p4.xW, p4.xO, p4.bh, p4.ys
WAS = u.SENT.index("was")
# per frame: the highlighted row of Q, K, V (None = not highlighted)
PICKS = [(None, None, None), (IT, None, None), (IT, BAN, None), (IT, BAN, BAN),
         (WAS, None, None), (WAS, IT, None), (WAS, IT, IT)]
SM = 54


def frame(stage):
    c = u.Canvas(W_, H_)
    yX = yc - n * S / 2
    for r_ in range(n):
        c.text(xX - 16, yX + (r_ + .5) * S, u.it(u.SENT[r_]), fs=22, color=u.DARK, ha="right")
    u.mat(c, xX, yX, u.X, S, u.fX, fs=14)
    u.name(c, xX + d * S / 2, yX - 50, r"$\mathbf{X}$")
    u.dims(c, xX + d * S / 2, yX + n * S + 38, r"$n \times d$", fs=22)
    top, bot = yX, yX + n * S
    xr, xc = xX + d * S, xX + d * S * 0.5
    starts = [lambda y: [(xc, top - 95), (xc, y + 40), (xW - 220, y), (xW - 16, y)],
              lambda y: [(xr + 12, yc), (xr + 90, yc), (xW - 120, y), (xW - 16, y)],
              lambda y: [(xc, bot + 70), (xc, y - 40), (xW - 220, y), (xW - 16, y)]]
    for k, (W, M, f, col, wn, on_, dW, dO, role, sub) in enumerate(p4.ROWS):
        y = ys[k]
        p4.curve(c, starts[k](y), col)
        block(c, xW, y - bh / 2, W, weight=col, S=G, z=5)
        for r_ in range(d):
            for q_ in range(dk):
                c.text(xW + (q_ + .5) * G, y - bh / 2 + (r_ + .5) * G, u.fmt(W[r_, q_], 1), fs=12, color=u.INK, z=8)
        u.name(c, xW + dk * G / 2, y - bh / 2 - 40, wn, color=col)
        u.dims(c, xW + dk * G / 2, y + bh / 2 + 34, dW, fs=20)
        c.ax.add_patch(FancyArrowPatch((xW + dk * G + 16, y), (xO - 16, y), arrowstyle="-|>", mutation_scale=30,
                                       lw=6, color=col, alpha=0.45, shrinkA=0, shrinkB=0, zorder=2))
        ym = y - n * SM / 2
        u.mat(c, xO, ym, M, SM, f, fs=13, glowc=col)
        r = PICKS[stage][k]
        on = r is not None
        if on:
            c.ax.add_patch(Rectangle((xO, ym + r * SM), dk * SM, SM, fc=col, ec="none", alpha=0.22, zorder=5))
            u.box(c, xO, ym + r * SM, 1, dk, SM, color=col, lw=5)
        xm = xO + dk * SM / 2
        u.name(c, xm, ym - 42, [r"$\mathbf{Q}$", r"$\mathbf{K}$", r"$\mathbf{V}$"][k], color=col)
        u.dims(c, xm, ym + n * SM + 30, dO.replace("1 \\times", "n \\times"), fs=20)
        for r_ in range(n):
            hit = on and r_ == r
            c.text(xO + dk * SM + 12, ym + (r_ + .5) * SM, u.it(u.SENT[r_]), fs=19 if hit else 16,
                   color=col if hit else "#aaaaaa", ha="left")
    u.save(c, f"d2-s6-c-roles-v3-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in range(len(PICKS)):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-roles-v3-{s}.png")).convert("RGB")
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-roles-v3-0.png"), os.path.join(HERE, "d2-s6-c-roles-v3-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-roles-v3.gif"), save_all=True, append_images=frames[1:],
                   duration=[2500, 2500, 2500, 4000, 2500, 2500, 5000], loop=0, optimize=True)
    print(f"roles v3: {len(PICKS)} frames")
