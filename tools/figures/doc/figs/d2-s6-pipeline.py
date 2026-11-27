"""d2-s6-pipeline: THE destination figure for Day 2. A decoder language model, left to right:
text -> token ids -> vectors X (+ position P) -> N x [self-attention + FFN] -> head -> next-token probabilities.

Real example (GPT-2 small, d = 768, N = 12, |V| = 50,257): "the minister resigned unexpectedly" tokenises to
4 tokens, ids 1169 5342 16542 25884 (whole words in GPT-2). The next-token probabilities are GPT-2's own,
computed once with
    tok, m = AutoTokenizer.from_pretrained("gpt2"), AutoModelForCausalLM.from_pretrained("gpt2")
    m(tok("the minister resigned unexpectedly", return_tensors="pt").input_ids).logits[0, -1].softmax(-1).topk(5)
and copied here so the build needs no model download.

Outputs
  d2-s6-pipeline.png                  the full figure
  d2-s6-pipeline-<stage>.png          one stage in colour, the rest greyed, same canvas
                                      stages: tokenise, embed, position, body, attention, mlp, head
  d2-s6-pipeline-shapes.png           the full figure with the shapes on the arrows (symbolic and GPT-2's numbers)
  d2-s6-pipeline-badge[-<stage>].png  a glyph-only badge (no words) that stays legible at ~220 px wide
Colours (S6 grammar, d2_s6_common.py): E blue, P terracotta, attention plum, FFN (the block's MLP) sage, head ochre, data grey."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, LIGHT, LIGHT_FILL, DATA, C_E, C_P, C_ATT, C_MLP, C_HEAD, C_RES,
                          tint, W, rbox, arr, line, plus, cells)
from c3_style import block, shade

IDS = [1169, 5342, 16542, 25884]
NEXT = [(" on", 0.169), (".", 0.131), (" in", 0.123), (",", 0.123), (" last", 0.071)]
STAGES = ["tokenise", "embed", "position", "body", "attention", "mlp", "head"]
rng = np.random.default_rng(6)
XV = rng.uniform(0.15, 0.85, (4, 6))          # cell shading of the X glyph (illustrative, not values)
PV = rng.uniform(0.15, 0.85, (4, 6))
YC = 400


XVAL = np.clip((2 * XV - 1) / 0.7, -1, 1)     # X glyph shading read as values in [-1, 1]
PVAL = np.clip((2 * PV - 1) / 0.7, -1, 1)


def xgrey(u):
    """X glyph cell: data, greyscale in the C3 style (c3_style.shade). u in [0.15, 0.85] read as v = (2u - 1) / 0.7."""
    return shade(float(np.clip((2 * u - 1) / 0.7, -1, 1)))


BAR_G = "#c8c8c8"          # 2026-11-25: next-token probabilities are data: plain grey bars (none is picked here)


def draw(stage=None, shapes=False):
    """stage None = everything in colour."""
    def on(*names):
        return stage is None or stage in names or (stage in ("attention", "mlp") and "block" in names)

    from matplotlib.patches import Rectangle
    c = Canvas(3060, 900 if shapes else 780)
    fade = lambda col, *nm: col if on(*nm) else LIGHT                       # noqa: E731
    txt = lambda *nm: INK if on(*nm) else LIGHT                             # noqa: E731
    lab = lambda *nm: MUTED if on(*nm) else LIGHT                           # noqa: E731
    YL = 120                                                                # stage labels
    FL = 26

    def step_arrow(x0, x1, name, *nm, y=YC):
        arr(c, (x0, y), (x1, y), color=fade("#4a4a4a", *nm), lw=4, head=28)
        if name:
            c.text((x0 + x1) / 2, y - 40, W(name), fs=21, color=lab(*nm))

    # ---- 1 text
    xt = 190
    rbox(c, xt, YC, 320, 220, ec=fade(INK, "tokenise"), lw=4.0)
    for k, w in enumerate(["the minister", "resigned", "unexpectedly"]):
        c.text(xt, YC - 58 + 58 * k, W(w), fs=24, color=txt("tokenise"))
    c.text(xt, YL, W("text"), fs=FL, color=lab("tokenise"))
    step_arrow(370, 565, "tokenise", "tokenise")

    # ---- 2 ids
    xi = 660
    for k, t in enumerate(IDS):
        y = YC - 1.5 * 70 + 70 * k
        rbox(c, xi, y, 150, 56, rf"${t}$", ec=fade("#9a9a9a", "tokenise"), fc="#f1f1f1" if on("tokenise") else
             LIGHT_FILL, lw=2.6, fs=23, r=10, color=txt("tokenise"))
    c.text(xi, YL, W("token ids"), fs=FL, color=lab("tokenise"))
    step_arrow(755, 945, "embed", "embed")

    # ---- 3 vectors X (rows of E)
    S = 50
    xx, yx = 960, YC - 2 * S
    if on("embed"):                                                           # X is data: greyscale (C3)
        block(c, xx, yx, XVAL, S=S, scale=1.0)
    else:
        cells(c, xx, yx, (4, 6), S, LIGHT_FILL, ec="#e2e2e2", lw=2.5)
        c.ax.add_patch(Rectangle((xx, yx), 6 * S, 4 * S, fc="none", ec=LIGHT, lw=1.9, zorder=5))
    c.text(xx + 3 * S, YL, W("vectors") + r"$\ X$", fs=FL, color=lab("embed"))

    # ---- + position (P comes up from below into a plus on the line)
    xp = xx + 6 * S + 80
    line(c, (xx + 6 * S + 6, YC), (xp - 30, YC), color=fade("#4a4a4a", "embed"), lw=4)
    Sp = 26
    yp = YC + 150
    if on("position"):                                                        # P: learned, terracotta (C3)
        block(c, xp - 3 * Sp, yp, PVAL, weight=C_P, S=Sp, scale=1.0, grid_lw=1.2, frame_lw=1.6)
    else:
        cells(c, xp - 3 * Sp, yp, (4, 6), Sp, LIGHT_FILL, ec="#e2e2e2", lw=1.2)
        c.ax.add_patch(Rectangle((xp - 3 * Sp, yp), 6 * Sp, 4 * Sp, fc="none", ec=LIGHT, lw=1.6, zorder=5))
    arr(c, (xp, yp - 6), (xp, YC + 34), color=fade(C_P, "position"), lw=3.6, head=24)
    plus(c, xp, YC, r=30, color=fade(INK, "position"), lw=3.6)
    c.text(xp + 3 * Sp + 18, yp + 2 * Sp - 24, r"$P$", fs=28, color=txt("position"), ha="left")
    c.text(xp + 3 * Sp + 18, yp + 2 * Sp + 26, W("position"), fs=21, color=lab("position"), ha="left")

    # ---- 4 the body: N stacked blocks, the front one shows attention + FFN on a residual line
    xb0, xb1 = 1470, 2010
    arr(c, (xp + 32, YC), (xb0 - 6, YC), color=fade("#4a4a4a", "body", "block"), lw=4, head=28)
    bw, bh = xb1 - xb0, 290
    for k in (2, 1):
        rbox(c, xb0 + bw / 2 + 22 * k, YC - 22 * k, bw, bh, ec=fade("#9a9a9a", "body", "block"),
             fc="white", lw=3.0, r=20, z=1 + (2 - k))
    rbox(c, xb0 + bw / 2, YC, bw, bh, ec=fade("#4a4a4a", "body", "block"), fc="white", lw=3.6, r=20, z=3)
    yr = YC + 80
    line(c, (xb0 + 4, yr), (xb1 - 4, yr), color=fade(C_RES, "body", "block"), lw=6, z=4)
    a_on = stage in (None, "body", "attention")
    m_on = stage in (None, "body", "mlp")
    for cx, wbox, name, col, ok in ((xb0 + 150, 230, "attention", C_ATT, a_on), (xb0 + 400, 180, "FFN", C_MLP, m_on)):
        rbox(c, cx, YC - 40, wbox, 110, W(name), ec=col if ok else LIGHT, fc=tint(col, 0.16) if ok else LIGHT_FILL,
             lw=3.6, fs=24, r=14, color=INK if ok else LIGHT, z=6)
        tx, ax_ = cx - wbox / 2 + 30, cx + wbox / 2 - 30
        line(c, (tx, yr), (tx, YC + 15), color=col if ok else LIGHT, lw=3, z=4)
        arr(c, (ax_, YC + 15), (ax_, yr - 15), color=col if ok else LIGHT, lw=3, head=18, z=4)
        plus(c, ax_, yr, r=14, color=col if ok else LIGHT, lw=2.6)
    c.text(xb0 + bw / 2 + 22, YL, W("transformer blocks"), fs=FL, color=lab("body", "block"))
    c.text(xb0 + bw / 2, YC + bh / 2 + 48, r"$\times N$", fs=32, color=txt("body", "block"))

    # ---- head
    step_arrow(xb1 + 50, xb1 + 150, "", "head")
    xh = xb1 + 255
    rbox(c, xh, YC, 200, 150, ec=fade(C_HEAD, "head"), fc=tint(C_HEAD, 0.16) if on("head") else LIGHT_FILL, lw=3.8,
         r=16)
    c.text(xh, YC - 26, W("linear"), fs=24, color=txt("head"))
    c.text(xh, YC + 26, W("softmax"), fs=24, color=txt("head"))
    c.text(xh, YL, W("head"), fs=FL, color=lab("head"))

    # ---- 5 next-token probabilities (GPT-2's own)
    arr(c, (xh + 110, YC), (xh + 200, YC), color=fade("#4a4a4a", "head"), lw=4, head=28)
    xw, xbar, L = xh + 270, xh + 325, 300
    for k, (w, p) in enumerate(NEXT):
        y = YC - 2 * 62 + 62 * k
        rbox(c, xw, y, 90, 48, ec=fade("#9a9a9a", "head"), fc="#f1f1f1" if on("head") else LIGHT_FILL, lw=2.2, r=8)
        c.text(xw, y, W(w.strip()), fs=23, color=txt("head"))
        c.ax.add_patch(Rectangle((xbar, y - 17), L * p / 0.17, 34, fc=BAR_G if on("head") else LIGHT_FILL,
                                 ec="none" if on("head") else "#e2e2e2", zorder=3))
        c.text(xbar + L * p / 0.17 + 12, y, rf"${p:.2f}$", fs=20, color=lab("head"), ha="left")
    c.text(xw + 120, YL, W("next token"), fs=FL, color=lab("head"))

    # ---- the model boundary: everything from E on is learned
    xm = 755
    c.ax.plot([xm, xm], [175, 650], color="#d6d6d6", lw=2.4, ls=(0, (5, 5)), zorder=0)
    c.text(xm - 12, 655, W("before the model"), fs=19, color="#a8a8a8", ha="right", va="top")
    c.text(xm + 12, 655, W("inside the model: learned"), fs=19, color="#a8a8a8", ha="left", va="top")

    if shapes:                                    # the shapes travelling along the arrows
        ys = 770
        for x, sym, val in ((xi, r"$n$", r"$4$"),
                            (xx + 3 * S, r"$n \times d$", r"$4 \times 768$"),
                            (xb0 + bw / 2, r"$n \times d\ \to\ n \times d$", r"$4 \times 768$"),
                            (xh, r"$n \times |\mathcal{V}|$", r"$4 \times 50{,}257$"),
                            (xbar + 60, r"$1 \times |\mathcal{V}|$", W("last row"))):
            c.text(x, ys, sym, fs=26, color=INK)
            c.text(x, ys + 52, val, fs=23, color=MUTED)
        c.text(xt, ys, W("1 text"), fs=24, color=INK)
        c.text(xt, ys + 52, W("GPT-2 small"), fs=22, color=MUTED)
    return c


def badge(stage=None):
    """Glyph-only locator: text, ids, X (+P), blocks, head, bars. One stage in colour."""
    def on(*nm):
        return stage is None or stage in nm or (stage in ("attention", "mlp") and "block" in nm)

    c = Canvas(1000, 230)
    y = 115
    G = "#9a9a9a"
    fade = lambda col, *nm: col if on(*nm) else "#d4d4d4"                   # noqa: E731
    from matplotlib.patches import Rectangle
    # text
    rbox(c, 70, y, 110, 120, ec=fade(INK, "tokenise"), lw=4, r=12)
    for k, w in enumerate((70, 56, 76)):
        c.ax.plot([70 - w / 2, 70 + w / 2], [y - 30 + 30 * k] * 2, color=fade("#555555", "tokenise"), lw=6,
                  solid_capstyle="round", zorder=5)
    arr(c, (135, y), (180, y), color=fade("#555555", "tokenise"), lw=4, head=20)
    # ids
    for k in range(4):
        rbox(c, 215, y - 48 + 32 * k, 56, 24, ec=fade(G, "tokenise"), fc=fade("#e6e6e6", "tokenise"), lw=2.5, r=5)
    arr(c, (252, y), (292, y), color=fade("#555555", "embed"), lw=4, head=20)
    # X
    s = 25
    if on("embed"):                                                           # X: C3 data block
        block(c, 300, y - 2 * s, XVAL[:, :4], S=s, scale=1.0, grid_lw=1.4, frame_lw=2.2)
    else:
        for i in range(4):
            for j in range(4):
                c.ax.add_patch(Rectangle((300 + j * s, y - 2 * s + i * s), s, s, fc="#ededed", ec="#d4d4d4",
                                         lw=1.4, zorder=3))
        c.ax.add_patch(Rectangle((300, y - 2 * s), 4 * s, 4 * s, fc="none", ec="#d4d4d4", lw=2.2, zorder=4))
    # + P
    plus(c, 432, y, r=17, color=fade(INK, "position"), lw=3.5)
    c.ax.add_patch(Rectangle((418, y + 32), 28, 40, fc=tint(C_P, 0.55) if on("position") else "#ededed",
                             ec=fade(C_P, "position"), lw=3, zorder=3))
    arr(c, (432, y + 31), (432, y + 18), color=fade(C_P, "position"), lw=3, head=14)
    arr(c, (450, y), (490, y), color=fade("#555555", "body", "block"), lw=4, head=20)
    # blocks
    for k in (2, 1):
        rbox(c, 590 + 12 * k, y - 12 * k, 190, 130, ec=fade(G, "body", "block"), lw=3, r=12, z=1 + (2 - k))
    rbox(c, 590, y, 190, 130, ec=fade("#4a4a4a", "body", "block"), lw=3.5, r=12, z=3)
    a_on, m_on = stage in (None, "body", "attention"), stage in (None, "body", "mlp")
    rbox(c, 547, y, 70, 82, ec=C_ATT if a_on else "#d4d4d4", fc=tint(C_ATT, 0.45) if a_on else "#ededed", lw=3.5,
         r=8, z=5)
    rbox(c, 633, y, 70, 82, ec=C_MLP if m_on else "#d4d4d4", fc=tint(C_MLP, 0.45) if m_on else "#ededed", lw=3.5,
         r=8, z=5)
    arr(c, (712, y), (752, y), color=fade("#555555", "head"), lw=4, head=20)
    # head
    rbox(c, 790, y, 66, 100, ec=fade(C_HEAD, "head"), fc=tint(C_HEAD, 0.45) if on("head") else "#ededed", lw=3.5,
         r=8)
    arr(c, (828, y), (862, y), color=fade("#555555", "head"), lw=4, head=20)
    # bars
    for k, p in enumerate((.17, .13, .12, .07)):
        c.ax.add_patch(Rectangle((872, y - 52 + 28 * k), 110 * p / .17, 20,
                                 fc=BAR_G if on("head") else "#e2e2e2", ec="none", zorder=3))
    return c


if __name__ == "__main__":
    draw().save("d2-s6-pipeline", OUT)
    draw(shapes=True).save("d2-s6-pipeline-shapes", OUT)
    for st in STAGES:
        draw(st).save(f"d2-s6-pipeline-{st}", OUT)
    b = badge()
    b.fig.savefig(f"{OUT}/d2-s6-pipeline-badge.png", dpi=100, facecolor="white")
    b.save("d2-s6-pipeline-badge", OUT, png_dpi=100)
    for st in STAGES:
        badge(st).save(f"d2-s6-pipeline-badge-{st}", OUT, png_dpi=100)
    print("pipeline:", 2 + len(STAGES), "figures,", 1 + len(STAGES), "badges")
