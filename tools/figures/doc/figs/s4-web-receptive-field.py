"""s4-web-receptive-field (after Distill, 'Computing Receptive Fields of CNNs'): follow one unit at the top down
through three 3-wide convolutions to the input pixels it can see. Left: stride 1, the field grows by 2 a layer
(3, 5, 7). Right: stride 2, it roughly doubles (3, 7, 15). Drawn in 1-D so the growth is easy to count.
Cells a layer below that feed the followed unit are gold; the rest grey; layer-l cells are as wide as their spacing."""
from s4_web_common import *

c = Canvas(2980, 830)


def panel(x0, n_in, cell, stride, title):
    L = 3
    sp = [1]
    for _ in range(L):
        sp.append(sp[-1] * stride)
    rows_y = [700 - l * 165 for l in range(L + 1)]
    top = n_in // 2
    # which centres are in the field, layer by layer (top-down)
    field = {L: {top}}
    for l in range(L, 0, -1):
        field[l - 1] = {ctr + d * sp[l - 1] for ctr in field[l] for d in (-1, 0, 1)}
    for l in range(L + 1):
        s = sp[l]
        centres = range(top % s, n_in, s)
        for ctr in centres:
            x = x0 + (ctr - (s - 1) / 2) * cell
            on = ctr in field[l]
            fc = (tint(OCHRE, 0.75) if l == L else tint(OCHRE, 0.45)) if on else (
                tint("#777777", 0.3) if l == 0 else tint(PLUM, 0.2))
            rect(c, x, rows_y[l], s * cell, 70, fc=fc, ec=GRIDC, lw=1.4, z=3)
        lo, hi = min(field[l]), max(field[l])
        rect(c, x0 + (lo - (s - 1) / 2) * cell, rows_y[l], (hi - lo + s) * cell, 70, fc="none", ec=OCHRE, lw=4,
             z=5)
        n_px = max(field[0]) - min(field[0]) + 1 if l == 0 else None
        lab = "input" if l == 0 else f"layer {l}"
        c.text(x0 - 30, rows_y[l] + 35, T(lab), fs=24, color=MUTED, ha="right")
        if l < L:
            # how many input pixels one unit at layer l+1 sees
            fl = {L: None}
            pass
    # receptive-field sizes in input pixels: r_l
    r = [1]
    for l in range(1, L + 1):
        r.append(r[-1] + 2 * sp[l - 1])
    for l in range(1, L + 1):
        c.text(x0 + n_in * cell + 40, rows_y[l] + 35, rf"$\mathrm{{sees}}\ {r[l]}$", fs=24, color=MUTED,
               ha="left")
    c.text(x0 + n_in * cell / 2, rows_y[L] - 70, T(title), fs=30)


panel(220, 15, 60, 1, "stride 1")
panel(1720, 31, 30, 2, "stride 2")
c.save("s4-web-receptive-field", OUT)
