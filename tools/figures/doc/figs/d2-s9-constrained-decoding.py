"""S9 LLMs in use: constrained decoding. Mask every token that would break the schema, renormalise, then pick.

The model is writing a JSON answer and has reached the label position, right after {"label": ". The schema
allows exactly seven strings, the Manifesto Project's policy domains, so only a token that can begin one of
them may come next. The figure uses the bar style of d2-s7-llm-sampling: one panel, 8 candidate tokens (a toy
vocabulary; a real model scores ~150,000 and the mask removes almost all of them).

Numbers: the logits Z are hand-picked (the chatty "The" is the model's favourite); p = softmax(Z); the mask
keeps the tokens that are the first word of an allowed label; the kept probabilities, as printed to two
decimals, are renormalised (p_i / sum of kept p: 0.60, 0.26, 0.14, summing to 1.00), exactly as top-k renormalises in S8; greedy decoding picks the largest. After
"welfare" the schema leaves one way to finish the label, so the remaining tokens are forced.
Toy tokenisation: one word per token.

Frames: 1 the raw distribution  2 the mask (schema-invalid tokens struck)  3 renormalised over the allowed
tokens  4 greedy pick "welfare", the rest of the label forced.
Alt (d2-s9-constrained-decoding-alt): the allowed labels as a prefix tree of tokens, which is what decides the
mask at every step. 1 the tree  2 the path taken: one legal branch at the first step's choice, then forced.
Outputs: d2-s9-constrained-decoding-1.png ... -4.png, .gif, static .png/.svg (= last frame); same for -alt."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, TERRA, TEAL, GHOST, DARK, BF, TT, txt, token, width, rbox,
                              arr, hbars, progress, render, softmax, tint)

NAME = "d2-s9-constrained-decoding"
LABELS = ["external relations", "freedom and democracy", "political system", "economy",
          "welfare and quality of life", "fabric of society", "social groups"]
FIRST = {lab.split()[0] for lab in LABELS}
W = ["The", "welfare", "economy", "This", "social", "Welfare", "benefits", "I"]
Z = np.array([2.3, 1.9, 1.1, 0.9, 0.5, 0.3, 0.0, -0.3])
P = softmax(Z)
KEEP = np.array([w in FIRST for w in W])                 # case-sensitive: "Welfare" is not an allowed string
PS = P.round(2)                                          # the raw values as the figure prints them
PR = np.where(KEEP, PS, 0) / PS[KEEP].sum()              # renormalise those, so the slide's sums check by hand:
PICK = int(np.argmax(PR))                                # 0.25 / 0.42 = 0.60, 0.11 / 0.42 = 0.26, 0.06 / 0.42 = 0.14
assert W[int(np.argmax(P))] == "The" and W[PICK] == "welfare"
assert abs(PS.sum() - 1) < 1e-9 and abs(PR.round(2).sum() - 1) < 1e-9
FORCED = LABELS[4].split()[1:]                           # and quality of life

CW, CH = 2600, 1500
STEPS = ["raw distribution", "mask", "renormalise", "pick"]
PX, PY, PW, PH = 40, 250, 1480, 860                      # the bar panel
RH = 80


def prefix(c, y):
    """The JSON written so far, then a cursor box."""
    x = 70
    s = '{"label": "'
    txt(c, x, y, s, fs=30, ha="left", fam=TT)
    xc = x + width(c, s, 30, fam=TT) + 8
    rbox(c, xc, y - 26, 26, 52, ec=INK, fc=tint(OCHRE, 0.4), lw=2.4, r=4)
    txt(c, xc + 60, y, "next token?", fs=24, ha="left", color=MUTED)


def schema_panel(c, f):
    x, y, w = 1590, PY, 970
    rbox(c, x, y, w, PH, ec="#8a8a8a", fc="white", lw=3, r=20, z=2)
    txt(c, x + w / 2, y + 52, "the schema allows 7 labels", fs=28)
    txt(c, x + w / 2, y + 98, "the first word decides what may start", fs=21, color=MUTED)
    for i, lab in enumerate(LABELS):
        yy = y + 190 + i * 90
        first, rest = lab.split()[0], lab[len(lab.split()[0]):]
        hot = f >= 4 and i == 4
        col = INK if f >= 2 else "#555555"
        txt(c, x + 50, yy, first, fs=25, ha="left", fam=TT, color=col, weight="bold" if f >= 2 else "normal")
        xr = x + 50 + width(c, first, 25, fam=TT)
        txt(c, xr, yy, rest, fs=25, ha="left", fam=TT, color="#8a8a8a" if f >= 2 else "#555555")
        if hot:
            rbox(c, x + 32, yy - 32, w - 64, 64, ec=OCHRE, fc=tint(OCHRE, 0.16), lw=3, r=10, z=1)


def bar_panel(c, f):
    rbox(c, PX, PY, PW, PH, ec="#8a8a8a", fc="white", lw=3, r=20, z=2)
    title = {1: "the model's distribution", 2: "mask what breaks the schema", 3: "renormalise over the rest",
             4: "pick: greedy"}[f]
    sub = {1: r"$p = \mathrm{softmax}(z)$, 8 of its candidates",
           2: "a token that cannot start a label gets probability 0",
           3: r"$p_i \,/\, \Sigma_{\mathrm{kept}}\, p_j$, as top-$k$ did",
           4: "the most probable allowed token"}[f]
    txt(c, PX + PW / 2, PY + 52, title, fs=28)
    txt(c, PX + PW / 2, PY + 98, sub, fs=21, color=MUTED)
    y0 = PY + 190
    ghost = set(np.flatnonzero(~KEEP)) if f >= 2 else set()
    probs = P if f <= 2 else PR
    hot = PICK if f == 4 else None
    xb = hbars(c, PX + 50, y0, W, probs, L=560, rh=RH, bh=42, fs=25, vfs=22, label_w=250, ghost=ghost, hot=hot,
               lab_fam=TT, values=True)
    if f >= 3:                                            # the raw values beside, for comparison
        xo = PX + PW - 120
        txt(c, xo, y0 - 62, "raw", fs=21, color=MUTED)
        for i in range(8):
            txt(c, xo, y0 + i * RH, f"{P[i]:.2f}", fs=22, color="#b0b0b0" if i in ghost else "#8a8a8a")
    if f >= 2:                                            # strike each masked token, in the top-k cut colour
        for i in sorted(ghost):
            yy = y0 + i * RH
            tw = width(c, W[i], 25, fam=TT)
            txt(c, xb - 14, yy, W[i], fs=25, ha="right", fam=TT, color="#8a8a8a", z=8,
                bbox=dict(fc="white", ec="none", pad=1))
            c.ax.plot([xb - 22 - tw, xb - 6], [yy, yy], color=TERRA, lw=3.2, zorder=9)
        txt(c, xb + 480, y0 + 0 * RH, "not a label", fs=22, color=TERRA, ha="left")
        txt(c, xb + 480, y0 + 5 * RH, "wrong case", fs=22, color=TERRA, ha="left")


def output_row(c, f):
    y = PY + PH + 90
    if f < 4:
        return
    x = 70
    s = '{"label": "'
    txt(c, x, y, s, fs=28, ha="left", fam=TT)
    x += width(c, s, 28, fam=TT) + 10
    w = width(c, "welfare", 26, fam=TT) + 34
    token(c, x + w / 2, y, w, "welfare", kind="out", fs=26, h=60, fam=TT)
    x += w + 12
    for t in FORCED:
        w = width(c, t, 26, fam=TT) + 34
        rbox(c, x, y - 30, w, 60, ec=OCHRE, fc="white", lw=2.6, r=12, z=4, ls=(0, (4, 3)))
        txt(c, x + w / 2, y + 1, t, fs=26, fam=TT, color="#555555")
        x += w + 12
    txt(c, x, y, '"}', fs=28, ha="left", fam=TT)
    txt(c, x + 90, y, "picked, then forced: the only way to finish the label", fs=23, ha="left", color=MUTED)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 70, "constrained decoding: mask, then renormalise", fs=34, ha="left")
    prefix(c, 165)
    bar_panel(c, f)
    schema_panel(c, f)
    output_row(c, f)
    progress(c, f - 1, STEPS, CW, CH, w=480, fs=20, y=CH - 110)
    return c


# ---------------------------------------------------------------- alt: the prefix tree
ACW, ACH = 2600, 1350


def draw_alt(f):
    c = Canvas(ACW, ACH)
    c.fig.canvas.draw()
    txt(c, 40, 70, "the allowed labels as a tree of tokens", fs=34, ha="left")
    txt(c, 40, 130, "at each step only a child of the current node is legal; every other token is masked",
        fs=23, ha="left", color=MUTED)
    x0, y0, dy = 60, 300, 140
    root_w = width(c, '"label": "', 26, fam=TT) + 40
    rbox(c, x0, y0 + 3 * dy - 34, root_w, 68, ec=INK, fc="white", lw=3, r=12)
    txt(c, x0 + root_w / 2, y0 + 3 * dy, '"label": "', fs=26, fam=TT)
    xs = [x0 + root_w + 130]
    gap = 40
    for i, lab in enumerate(LABELS):
        toks = lab.split() + ['"}']
        y = y0 + i * dy
        on_path = i == 4
        hot = f >= 2 and on_path
        col_e = OCHRE if hot else "#9a9a9a"
        ink = INK if (f == 1 or hot) else "#9a9a9a"
        # edge from the root
        arr(c, (x0 + root_w + 6, y0 + 3 * dy), (xs[0] - 8, y), color=OCHRE if hot else "#bdbdbd",
            lw=3.6 if hot else 2.2, head=18)
        x = xs[0]
        for k, t in enumerate(toks):
            w = width(c, t, 25, fam=TT) + 32
            first = k == 0
            if hot:
                ec, fc, ls = OCHRE, tint(OCHRE, 0.18) if first else "white", "-" if first else (0, (4, 3))
            else:
                ec, fc, ls = ("#8a8a8a" if first else "#c4c4c4"), "white", "-"
            rbox(c, x, y - 30, w, 60, ec=ec, fc=fc, lw=3 if hot else 2.2, r=10, z=4, ls=ls)
            txt(c, x + w / 2, y + 1, t, fs=25, fam=TT, color=ink if first or hot else "#9a9a9a")
            if k < len(toks) - 1:
                arr(c, (x + w + 4, y), (x + w + gap - 6, y), color=OCHRE if hot else "#c4c4c4", lw=2.6, head=16)
            x += w + gap
    xl = xs[0] - 20
    txt(c, xl + 100, y0 - 85, "step 1: 7 legal tokens", fs=23, color=INK, ha="left")
    if f >= 2:
        txt(c, 1250, y0 + 4 * dy + 75, "after welfare: one child at each step, so the rest is forced", fs=23,
            color=INK, ha="left")
    txt(c, 40, ACH - 70, "toy tokenisation: one word per token", fs=20, ha="left", color=MUTED)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4], 2600, hold=5000)
    render(NAME + "-alt", draw_alt, [1, 2], 2600, hold=5000)
    print("p", P.round(2), "renorm", PR.round(2), "pick", W[PICK])
