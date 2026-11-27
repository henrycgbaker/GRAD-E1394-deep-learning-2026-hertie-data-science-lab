"""S7 (Henry, 2026-11-27): three projections of one token, v4 of d2-s6-c-proj (v3: d2-s6-attn-unpacked-projections-v3),
"exactly like this, but in the same visual language as the rest of the tab":
  every cell carries its number (x_i, W_Q, W_K, W_V, q_i, k_i, v_i), C3 cells; data grey, weights tinted in their colour,
  q_i, k_i, v_i grey with the weight's glow; every name ABOVE its block (bold, in its colour), dims BELOW (symbolic);
  translucent curved branches as on the overview maps (W_Q leaves the top of x_i, W_K its right end, W_V its bottom);
  the roles as the tab's grey brace-style captions with the role word in its colour (query / key / value) instead of
  coloured italic sans lines. "i = it" top left; 'it' named beside x_i.
Frames: 1 x_i; 2 + W_Q and q_i; 3 + W_K and k_i; 4 + W_V and v_i, dims; 5 (Henry) x_i becomes X and the outputs
become Q, K, V, row it shaded and boxed; 6 the same with nothing highlighted (final build). Writes d2-s6-c-proj-v4-0..3.png,
d2-s6-c-proj-v4-final.png and d2-s6-c-proj-v4.gif. Numbers and helpers from d2-s6-attn-unpacked; chain from
d2-s6-attn-unpacked-score-v5 (both imported)."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
v5 = load("v5", "d2-s6-attn-unpacked-score-v5.py")
from c3_style import block

n, d, dk, IT = u.n, u.d, u.dk, u.IT
GREYTXT = v5.GREYTXT
S, G, SO = 66, 58, 72                     # x_i cell, weight cell, output cell
W_, H_ = 2150, 2120
xX, yc = 260, 1060                        # x_i
xW = xX + d * S + 260                    # weights
xO = xW + dk * G + 230                   # outputs
bh = d * G
ys = [yc - bh - 160, yc, yc + bh + 160]  # centres of the three rows
ROWS = [(u.WQ, u.Q, u.fQ, u.BLUE, r"$\mathbf{W}_Q$", r"$\mathbf{q}_i$", r"$d \times d_k$", r"$1 \times d_k$",
         ("query", ": what am I looking for?"), [("compared with every ", GREYTXT), ("key", u.OCHRE)]),
        (u.WK, u.K, u.fK, u.OCHRE, r"$\mathbf{W}_K$", r"$\mathbf{k}_i$", r"$d \times d_k$", r"$1 \times d_k$",
         ("key", ": what makes me relevant?"), [("matched against every ", GREYTXT), ("query", u.BLUE)]),
        (u.WV, u.V, u.fV, u.TEAL, r"$\mathbf{W}_V$", r"$\mathbf{v}_i$", r"$d \times d_v$", r"$1 \times d_v$",
         ("value", ": what do I contribute?"), [("blended into the output", GREYTXT)])]


def curve(c, verts, col):
    path = Path(verts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    c.ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=30, lw=6, color=col, alpha=0.45,
                                   zorder=2, joinstyle="round", capstyle="round"))


def frame(stage):
    """0 x_i; 1-3 + each projection; 4 (Henry: the extension) x_i becomes X, every token's row, and q_i, k_i, v_i
    become Q, K, V, row i = it still shaded and boxed (the score figure's template); 5 the same, nothing highlighted."""
    c = u.Canvas(W_, H_)
    allm = stage >= 4
    from matplotlib.patches import Rectangle
    if stage < 5:
        c.text(xX, 90, r"$i = \mathit{it}$", fs=30, color=u.BLUE, ha="left")
    if allm:
        hX = n * S / 2
        yX = yc - hX
        for r_ in range(n):
            c.text(xX - 16, yX + (r_ + .5) * S, u.it(u.SENT[r_]), fs=22,
                   color=u.BLUE if (r_ == IT and stage == 4) else u.DARK, ha="right")
        u.mat(c, xX, yX, u.X, S, u.fX, fs=14)
        if stage == 4:
            c.ax.add_patch(Rectangle((xX, yX + IT * S), d * S, S, fc=u.INK, ec="none", alpha=0.10, zorder=5))
            u.box(c, xX, yX + IT * S, 1, d, S, color=u.INK, lw=5)
        u.name(c, xX + d * S / 2, yX - 50, r"$\mathbf{X}$")
        u.dims(c, xX + d * S / 2, yX + n * S + 38, r"$n \times d$", fs=22)
        top, bot = yX, yX + n * S
    else:
        hX = S / 2
        u.mat(c, xX, yc - S / 2, u.X[IT][None], S, u.fX, fs=14)
        u.name(c, xX + d * S / 2, yc - S / 2 - 50, r"$\mathbf{x}_i$")
        c.text(xX - 16, yc, u.it("it"), fs=24, color=u.BLUE, ha="right")
        if stage >= 3:
            u.dims(c, xX + d * S / 2, yc + S / 2 + 38, r"$1 \times d$", fs=22)
        top, bot = yc - S / 2, yc + S / 2
    xr = xX + d * S
    xc = xX + d * S * 0.5
    starts = [lambda y: [(xc, top - (95 if allm else 80)), (xc, y + 40), (xW - 220, y), (xW - 16, y)],
              lambda y: [(xr + 12, yc), (xr + 90, yc), (xW - 120, y), (xW - 16, y)],
              lambda y: [(xc, bot + 70), (xc, y - 40), (xW - 220, y), (xW - 16, y)]]
    for k, (W, M, f, col, wn, on_, dW, dO, role, sub) in enumerate(ROWS):
        if stage < k + 1:
            continue
        y = ys[k]
        curve(c, starts[k](y), col)
        block(c, xW, y - bh / 2, W, weight=col, S=G, z=5)
        for r_ in range(d):                       # numbers in the tab's maths font
            for q_ in range(dk):
                c.text(xW + (q_ + .5) * G, y - bh / 2 + (r_ + .5) * G, u.fmt(W[r_, q_], 1), fs=12, color=u.INK, z=8)
        u.name(c, xW + dk * G / 2, y - bh / 2 - 40, wn, color=col)
        if stage >= 3:
            u.dims(c, xW + dk * G / 2, y + bh / 2 + 34, dW, fs=20)
        c.ax.add_patch(FancyArrowPatch((xW + dk * G + 16, y), (xO - 16, y), arrowstyle="-|>", mutation_scale=30,
                                       lw=6, color=col, alpha=0.45, shrinkA=0, shrinkB=0, zorder=2))
        if allm:
            SM = 54
            ym = y - n * SM / 2
            u.mat(c, xO, ym, M, SM, f, fs=13, glowc=col)
            if stage == 4:
                c.ax.add_patch(Rectangle((xO, ym + IT * SM), dk * SM, SM, fc=col, ec="none", alpha=0.22, zorder=5))
                u.box(c, xO, ym + IT * SM, 1, dk, SM, color=col, lw=5)
            xm = xO + dk * SM / 2
            u.name(c, xm, ym - 42, [r"$\mathbf{Q}$", r"$\mathbf{K}$", r"$\mathbf{V}$"][k], color=col)
            u.dims(c, xm, ym + n * SM + 30, dO.replace("1 \\times", "n \\times"), fs=20)
            for r_ in range(n):
                c.text(xO + dk * SM + 12, ym + (r_ + .5) * SM, u.it(u.SENT[r_]), fs=16,
                       color=u.BLUE if (r_ == IT and stage == 4) else "#aaaaaa", ha="left")
            continue
        u.mat(c, xO, y - SO / 2, M[IT][None], SO, f, fs=14, glowc=col)
        xm = xO + dk * SO / 2
        u.name(c, xm, y - SO / 2 - 50, on_, color=col)
        yy = y + SO / 2 + 38
        if stage >= 3:
            u.dims(c, xm, yy, dO, fs=20)
        v5.chain(c, xm, yy + 50, [(role[0], col), (role[1], GREYTXT)], fs=18, ha="center", va="center")
        v5.chain(c, xm, yy + 82, sub, fs=16, ha="center", va="center")
    u.save(c, f"d2-s6-c-proj-v4-{stage}", W_, H_)


if __name__ == "__main__":
    frames = []
    for s in range(6):
        frame(s)
        im = Image.open(os.path.join(HERE, f"d2-s6-c-proj-v4-{s}.png")).convert("RGB")
        im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
        frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    shutil.copy(os.path.join(HERE, "d2-s6-c-proj-v4-5.png"), os.path.join(HERE, "d2-s6-c-proj-v4-final.png"))
    frames[0].save(os.path.join(HERE, "d2-s6-c-proj-v4.gif"), save_all=True, append_images=frames[1:],
                   duration=[2000, 2200, 2200, 3500, 3500, 5000], loop=0, optimize=True)
