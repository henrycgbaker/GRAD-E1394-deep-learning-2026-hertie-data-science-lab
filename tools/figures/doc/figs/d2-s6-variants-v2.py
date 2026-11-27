"""S7 (Henry, 2026-11-27: "update to the same visual style as elsewhere"): self / causal / cross attention, v2 of
d2-s6-variants-build (same three clicks, same small examples: SENT5 with A5 / AC5, the German target with A_X), redrawn
in the visual language of the overview maps (d2-s6-attn-unpacked-map):
  X as a C3 grey data block with its words down the left; the rows carried straight through one band (X -> Q -> A -> Z,
  matrix-multiplication layout: K^T above A, V above Z); W_Q, W_K, W_V as translucent curved branches in their colours
  with bold labels; names above each block (bold, coloured), symbolic dims below; query words pale blue, key words pale
  ochre over the columns of K^T, value words pale teal beside V; Q, K, V grey with their weight's glow; A with its
  numbers and the plum glow (masked cells pale, 0); Q, K, V, Z schematic (shading, no numbers).
  cross: X_target in the band supplies the queries; X_source, above it on the left, supplies keys and values.
Frames: 1 who asks (X, W_Q, Q); 2 who is looked at (W_K, K^T, W_V, V); 3 the weights A and Z.
Writes d2-s6-variant-v2-{self,causal,cross}-{1,2,3}.png, -final.png and .gif."""
import importlib.util
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.path import Path
from matplotlib.patches import FancyArrowPatch, Rectangle
from PIL import Image


def load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fname))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = load("u", "d2-s6-attn-unpacked.py")
from d2_s5_attn_common import SRC, TGT
from d2_s6_attn_common import A5, AC5, SENT5
from d2_s6_xattn_nums import A_X
from matplotlib.colors import to_rgb

PALE = lambda col, t=0.5: tuple(t * np.array(to_rgb(col)) + (1 - t))   # noqa: E731
Sc, D, DK = 58, 6, 4
rng = np.random.default_rng(5)
SPEC = {"self": dict(rows=SENT5, cols=SENT5, A=A5, mask=None),
        "causal": dict(rows=SENT5, cols=SENT5, A=AC5, mask=np.triu(np.ones((5, 5), bool), 1)),
        "cross": dict(rows=TGT, cols=SRC, A=A_X, mask=None)}


def curve(c, verts, col, lab, lxy):
    path = Path(verts, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    c.ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=28, lw=6, color=col, alpha=0.45,
                                   zorder=2, joinstyle="round", capstyle="round"))
    c.text(*lxy, lab, fs=24, color=col)


def frame(kind, stage):
    sp = SPEC[kind]
    n, m = len(sp["rows"]), len(sp["cols"])
    cross = kind == "cross"
    W_, H_ = 2220, 1300
    c = u.Canvas(W_, H_)
    xX = 260
    xQ = xX + D * Sc + 200
    xA = xQ + DK * Sc + 160
    xZ = xA + m * Sc + 200
    yb = 1260 - 230 - n * Sc                          # top of the band
    yK = yb - 70 - DK * Sc
    yV = yb - 70 - m * Sc
    Xt = rng.uniform(-1, 1, (n, D)); Xs = Xt if not cross else rng.uniform(-1, 1, (m, D))
    Q, K, V = (rng.uniform(-1, 1, (r, DK)) for r in (n, m, m))
    Z = sp["A"] @ V
    dg = u.dg
    # the band: X (the queries' sequence)
    for i, w in enumerate(sp["rows"]):
        c.text(xX - 14, yb + (i + .5) * Sc, u.it(w), fs=21, color=u.DARK, ha="right")
    u.mat(c, xX, yb, Xt, Sc, dg(Xt), numbers=False)
    u.name(c, xX + D * Sc / 2, yb + n * Sc + 46, r"$\mathbf{X}_{\mathrm{target}}$" if cross else r"$\mathbf{X}$",
           fs=26)
    u.dims(c, xX + D * Sc / 2, yb + n * Sc + 96, r"$n \times d$", fs=20)
    if cross:                                         # the source, top left, supplies keys and values
        xs, ysrc = 260, 120
        for j, w in enumerate(sp["cols"]):
            c.text(xs - 14, ysrc + (j + .5) * Sc, u.it(w), fs=21, color=u.DARK, ha="right")
        u.mat(c, xs, ysrc, Xs, Sc, dg(Xs), numbers=False)
        u.name(c, xs + D * Sc / 2, ysrc - 40, r"$\mathbf{X}_{\mathrm{source}}$", fs=26)
        u.dims(c, xs + D * Sc / 2, ysrc + m * Sc + 30, r"$m \times d$", fs=20)
    xm = xX + D * Sc / 2
    # 1 who asks: W_Q -> Q
    curve(c, [(xX + D * Sc + 10, yb + n * Sc / 2), (xX + D * Sc + 90, yb + n * Sc / 2), (xQ - 90, yb + n * Sc / 2),
              (xQ - 14, yb + n * Sc / 2)], u.BLUE, r"$\mathbf{W}_Q$", (xX + D * Sc + 100, yb + n * Sc / 2 - 40))
    u.mat(c, xQ, yb, Q, Sc, dg(Q), numbers=False, glowc=u.BLUE)
    u.name(c, xQ + DK * Sc / 2, yb + n * Sc + 46, r"$\mathbf{Q}$", color=u.BLUE, fs=26)
    u.dims(c, xQ + DK * Sc / 2, yb + n * Sc + 96, r"$n \times d_k$", fs=20)
    # 2 who is looked at: W_K -> K^T, W_V -> V
    on2 = stage >= 2
    if on2:
        if cross:
            sx, sy = xs + D * Sc + 10, ysrc + m * Sc / 2
            curve(c, [(sx, sy), (sx + 200, sy), (xA - 200, yK + DK * Sc / 2), (xA - 16, yK + DK * Sc / 2)], u.OCHRE,
                  r"$\mathbf{W}_K$", (xA - 230, yK - 6))
            curve(c, [(sx, sy - 20), (sx + 400, 40), (xZ - 400, 40), (xZ - 16, yV + 40)], u.TEAL,
                  r"$\mathbf{W}_V$", ((xA + xZ) / 2, 50))
        else:
            curve(c, [(xm + 40, yb - 14), (xm + 60, yK + DK * Sc / 2), (xA - 220, yK + DK * Sc / 2),
                      (xA - 16, yK + DK * Sc / 2)], u.OCHRE, r"$\mathbf{W}_K$", (xA - 260, yK + DK * Sc / 2 - 42))
            curve(c, [(xm - 40, yb - 14), (xm - 60, yV - 120), (xZ - 600, yV - 140), (xZ - 16, yV + 40)], u.TEAL,
                  r"$\mathbf{W}_V$", ((xA + xZ) / 2 - 60, yV - 150))
    u.mat(c, xA, yK, K.T, Sc, dg(K), show=on2, numbers=False, glowc=u.OCHRE if on2 else None)
    for j, w in enumerate(sp["cols"]):
        c.ax.text(xA + (j + .5) * Sc, yK - 18, u.it(w), fontsize=19, color=PALE(u.OCHRE) if on2 else u.LIGHTTXT,
                  ha="left", va="bottom", rotation=40, rotation_mode="anchor", zorder=7)
    u.name(c, xA + m * Sc + 60, yK + DK * Sc / 2, r"$\mathbf{K}^{\top}$", color=u.OCHRE if on2 else u.LIGHTTXT, fs=26)
    u.mat(c, xZ, yV, V, Sc, dg(V), show=on2, numbers=False, glowc=u.TEAL if on2 else None)
    for j, w in enumerate(sp["cols"]):
        c.text(xZ + DK * Sc + 14, yV + (j + .5) * Sc, u.it(w), fs=19, color=PALE(u.TEAL, .7) if on2 else u.LIGHTTXT,
               ha="left")
    u.name(c, xZ + DK * Sc / 2, yV - 46, r"$\mathbf{V}$", color=u.TEAL if on2 else u.LIGHTTXT, fs=26)
    if on2:
        u.dims(c, xA + m * Sc / 2, yK + DK * Sc + 28, r"$d_k \times m$" if cross else r"$d_k \times n$", fs=18)
    # 3 the weights A and the output Z
    on3 = stage >= 3
    A = sp["A"]
    if on3:
        u.mat(c, xA, yb, A, Sc, u.fA, dec=2, fs=14, glowc=u.PLUM)
        if sp["mask"] is not None:
            for i in range(n):
                for j in range(m):
                    if sp["mask"][i, j]:
                        c.ax.add_patch(Rectangle((xA + j * Sc, yb + i * Sc), Sc, Sc, fc="#f4f4f4", ec="#c9c9c9", lw=1.2,
                                                 zorder=5.5))
                        c.text(xA + (j + .5) * Sc, yb + (i + .5) * Sc, "$0$", fs=14, color="#b0b0b0", z=6)
    else:
        u.mat(c, xA, yb, A, Sc, u.fA, show=False)
    u.name(c, xA + m * Sc / 2, yb + n * Sc + 46, r"$\mathbf{A}$", color=u.PLUM if on3 else u.LIGHTTXT, fs=26)
    u.dims(c, xA + m * Sc / 2, yb + n * Sc + 96, r"$n \times m$" if cross else r"$n \times n$", fs=20)
    u.mat(c, xZ, yb, Z, Sc, dg(Z), show=on3, numbers=False)
    u.name(c, xZ + DK * Sc / 2, yb + n * Sc + 46, r"$\mathbf{Z} = \mathbf{A}\mathbf{V}$",
           color=u.INK if on3 else u.LIGHTTXT, fs=26)
    u.dims(c, xZ + DK * Sc / 2, yb + n * Sc + 96, r"$n \times d_v$", fs=20)
    u.save(c, f"d2-s6-variant-v2-{kind}-{stage}", W_, H_)


if __name__ == "__main__":
    for kind in SPEC:
        rng = np.random.default_rng(5)
        frames = []
        for st in (1, 2, 3):
            rng = np.random.default_rng(5)            # same schematic data on every frame
            frame(kind, st)
            im = Image.open(os.path.join(HERE, f"d2-s6-variant-v2-{kind}-{st}.png")).convert("RGB")
            im = im.resize((1500, round(im.height * 1500 / im.width)), Image.LANCZOS)
            frames.append(im.quantize(colors=180, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        shutil.copy(os.path.join(HERE, f"d2-s6-variant-v2-{kind}-3.png"),
                    os.path.join(HERE, f"d2-s6-variant-v2-{kind}-final.png"))
        frames[0].save(os.path.join(HERE, f"d2-s6-variant-v2-{kind}.gif"), save_all=True, append_images=frames[1:],
                       duration=[2200, 2200, 5000], loop=0, optimize=True)
