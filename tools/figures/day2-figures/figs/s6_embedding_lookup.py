"""S6 · The embedding lookup as a one-hot multiply (row vectors: x = oE).
A token id becomes a one-hot row vector o (1 x V, drawn along E's rows so each entry sits
next to the row it selects); oE picks exactly that row of E (V x d), which becomes the
token's row of X (n x d). One frame per token of '[CLS] the minister resigned [SEP]'
(BERT-base ids, V = 30,522, d = 768) -> s6_embedding_lookup-0..4.png + .gif."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dlstyle import *

TOKENS = ["[CLS]", "the", "minister", "resigned", "[SEP]"]
IDS = [101, 1996, 2704, 8976, 102]
SLOT = {0: 0, 101: 2, 102: 3, 1996: 5, 2704: 7, 8976: 9, 30521: 11}   # rows drawn of E
GAPS = [1, 4, 6, 8, 10]                                               # elided rows
NR, rh, cw = 12, 0.36, 0.36


def shade(s, c):
    return 0.08 + ((s * 7 + c * 3 + s * c) % 5) * 0.09


def frame(sel):
    fig, ax = canvas(11.2, 7.0)
    tid = IDS[sel]
    cur = SLOT[tid]
    top = 5.2                          # y of the top of row 0
    ry = lambda s: top - (s + 1) * rh  # bottom of drawn row s

    # token strip
    label(ax, 0.2, 6.6, "token", color=GREY, size=SMALL + 1, ha="left")
    x = 1.2
    for k, t in enumerate(TOKENS):
        w = 0.32 + 0.13 * len(t)
        if k == sel:
            accent_box(ax, x + w / 2, 6.6, w, 0.46, t, color=BLUE, size=BASE)
        else:
            box(ax, x + w / 2, 6.6, w, 0.46, t, edge=RULE, lw=1.2, size=BASE, text=GREY)
        x += w + 0.14

    # one-hot o, drawn along E's rows
    ox = 1.55
    for s in range(NR):
        if s in GAPS:
            label(ax, ox + 0.2, ry(s) + rh / 2, r"$\vdots$", color=GREY, size=SMALL)
            continue
        on = s == cur
        ax.add_patch(Rectangle((ox, ry(s)), 0.4, rh, fc=tint(BLUE, 0.35) if on else WHITE,
                               ec=BLUE if on else "#9a9a9a", lw=2.0 if on else 0.8,
                               zorder=3 if on else 2))
        label(ax, ox + 0.2, ry(s) + rh / 2, "1" if on else "0", size=SMALL + (1 if on else 0),
              color=INK if on else GREY)
    for tok_id, s in SLOT.items():
        label(ax, ox - 0.15, ry(s) + rh / 2, (f"{tok_id:,}" if tok_id > 9999 else str(tok_id)), size=SMALL,
              color=INK if s == cur else GREY, ha="right", **(BOLD if s == cur else {}))
    label(ax, ox + 0.2, top + 0.72, r"$o$", size=BASE + 3)
    label(ax, ox + 0.2, top + 0.3, f"$o_{{{tid}}} = 1$", color=BLUE, size=SMALL + 1)
    label(ax, ox + 0.2, ry(NR - 1) - 0.3, r"$1 \times V$", color=GREY, size=SMALL + 1)
    label(ax, ox + 0.2, ry(NR - 1) - 0.62, r"$1 \times 30{,}522$", color=GREY, size=SMALL)

    # E
    ex = 4.0
    for s in range(NR):
        if s in GAPS:
            label(ax, ex + 3 * cw, ry(s) + rh / 2, r"$\vdots$", color=GREY, size=SMALL)
            continue
        for c in range(6):
            on = s == cur
            fc = tint(BLUE, 0.3 + shade(s, c) * 1.0) if on else tint(INK, shade(s, c) * 0.35)
            ax.add_patch(Rectangle((ex + c * cw, ry(s)), cw, rh, fc=fc, ec=WHITE, lw=1.0, zorder=2))
    ax.add_patch(Rectangle((ex, ry(cur)), 6 * cw, rh, fc="none", ec=BLUE, lw=2.2, zorder=4))
    label(ax, ex + 3 * cw, top + 0.72, r"$E$", size=BASE + 3)
    label(ax, ex + 3 * cw, top + 0.3, f"row {tid}", color=BLUE, size=SMALL + 1)
    label(ax, ex + 3 * cw, ry(NR - 1) - 0.3, r"$V \times d$", color=GREY, size=SMALL + 1)
    label(ax, ex + 3 * cw, ry(NR - 1) - 0.62, r"$30{,}522 \times 768$", color=GREY, size=SMALL)

    # o -> E
    yc = ry(cur) + rh / 2
    arrow(ax, (ox + 0.48, yc), (ex - 0.08, yc), color=BLUE, lw=1.8)
    label(ax, (ox + ex) / 2 + 0.2, yc + 0.22, r"$o\,E$", color=BLUE, size=SMALL + 1)

    # X
    xx, xh = 8.4, 0.5
    xtop = 4.45
    for k in range(5):
        s = SLOT[IDS[k]]
        for c in range(6):
            on = k == sel
            fc = tint(BLUE, 0.3 + shade(s, c) * 1.0) if on else tint(INK, shade(s, c) * 0.35)
            ax.add_patch(Rectangle((xx + c * cw, xtop - (k + 1) * xh), cw, xh, fc=fc, ec=WHITE,
                                   lw=1.0, zorder=2))
        label(ax, xx - 0.12, xtop - (k + 0.5) * xh, TOKENS[k], size=SMALL,
              color=INK if k == sel else GREY, ha="right")
    ax.add_patch(Rectangle((xx, xtop - (sel + 1) * xh), 6 * cw, xh, fc="none", ec=BLUE, lw=2.2,
                           zorder=4))
    label(ax, xx + 3 * cw, xtop + 0.72, r"$X$", size=BASE + 3)
    label(ax, xx + 3 * cw, xtop + 0.3, f"row {sel + 1}", color=BLUE, size=SMALL + 1)
    label(ax, xx + 3 * cw, xtop - 5 * xh - 0.3, r"$n \times d$", color=GREY, size=SMALL + 1)
    label(ax, xx + 3 * cw, xtop - 5 * xh - 0.62, r"$5 \times 768$", color=GREY, size=SMALL)

    # E row -> X row (copy)
    arrow(ax, (ex + 6 * cw + 0.08, yc), (xx - 1.25, xtop - (sel + 0.5) * xh), color=BLUE, lw=1.8,
          connection="arc3,rad=-0.15" if yc < xtop - (sel + 0.5) * xh else "arc3,rad=0.15")
    return fig


paths = []
for k in range(len(TOKENS)):
    paths.append(save(frame(k), f"s6_embedding_lookup-{k}"))

from PIL import Image
frames = [Image.open(p).convert("RGB") for p in paths]
w = 1600
frames = [f.resize((w, round(f.height * w / f.width)), Image.LANCZOS) for f in frames]
gif = os.path.join(OUT, "s6_embedding_lookup.gif")
frames[0].save(gif, save_all=True, append_images=frames[1:], duration=1500, loop=0)
print(gif)
