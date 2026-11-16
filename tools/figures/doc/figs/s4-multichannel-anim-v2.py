"""s4-multichannel-anim-v2: as s4-multichannel-anim, on the v3 numbers (clearly different kernel slices).
v1 note: s4-multichannel-anim: animated version of s4-multichannel-xcorr-rgb-v3 (one kernel on a 3-channel image).
Stages: (0) image stack X and kernel stack W; (1) copies of the three image channels slide out of the stack into the
'input' column (c = 1, 2, 3); (2) the three kernel slices slide out of W into the 'kernel slice' column; (3) each
channel's result appears; (4) the three results slide over one by one, the map showing the running sum, ending in one feature map (pre-activation).
Writes s4-multichannel-anim.gif (doc) and key frames s4-multichannel-anim-1..5.png (Quarto click-through).
Numbers and colours exactly as s4-channels-4x4 (same Xs, W1)."""
import io, os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s4-channels-4x4-v3.py")).read()
exec(src.split("# ---------------------------------------------------------------- A and B")[0])
from PIL import Image
import matplotlib.pyplot as plt

PC, BC = 66, 96
MID, LX = 730, 140
WX = LX + N * CELL + 2 * off + 150
RX = WX + 2 * CELL + 2 * off + 330
ys = [150, 550, 950]
KXc = RX + N * PC + 110
PRX = RX + (N + 2) * PC + 220
PX = PRX + M * PC / 2
OX = PX + M * PC / 2 + 230
yb = ys[1] + N * PC / 2
TYT = 70


def ease(t):
    t = min(max(t, 0), 1)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def frame(p1, p2, p3, p4, done):
    """p1..p4 in [0, 1]: progress of each stage; done: draw the finished figure."""
    c = Canvas(3250, 1420)
    stack(c, LX, MID - N * CELL / 2 + 40, Xs, CELL, lambda k: hl(N, N, (0, 1), (0, 1), COL[k]))
    under(c, LX + N * CELL / 2, MID + N * CELL / 2 + 40, r"$X$", rf"$3 \times {N} \times {N}$", r"$C = 3$")
    c.text(LX + N * CELL + 2 * off + 70, MID + 40, r"$\star$", fs=52)
    stack(c, WX, MID - CELL + 40, W1, CELL, lambda k: full(2, 2, COL[k], 0.4))
    under(c, WX + CELL, MID + CELL + 40, r"$W$", r"$3 \times 2 \times 2$", r"$C = 3$")
    c.text(LX + N * CELL / 2 + off, TYT, T("image"), fs=30)
    c.text(WX + CELL + off, TYT, T("kernel"), fs=30)
    if p1 > 0:
        c.text(WX + 2 * CELL + 2 * off + 80, MID + 40, r"$=$", fs=52)
    for k in range(3):                                   # stage 1: channels slide out, one after another
        t = ease(p1 * 3 - k)
        if t <= 0:
            continue
        x0, y0 = LX + k * off, MID - N * CELL / 2 + 40 - k * off
        cell = lerp(CELL, PC, t)
        grid(c, lerp(x0, RX, t), lerp(y0, ys[k], t), Xs[k], cell, fcs=hl(N, N, (0, 1), (0, 1), COL[k]),
             fs=lerp(24, 22, t), z=20 + k)
        if t >= 1:
            c.text(RX - 40, ys[k] + N * PC / 2, rf"$c = {k + 1}$", fs=28, color=COL[k], ha="right")
    if p1 >= 1:
        c.text(RX + N * PC / 2, TYT, T("input"), fs=30)
    for k in range(3):                                   # stage 2: kernel slices slide out, one after another
        t = ease(p2 * 3 - k)
        if t <= 0:
            continue
        yc = ys[k] + N * PC / 2
        x0, y0 = WX + k * off, MID - CELL + 40 - k * off
        cell = lerp(CELL, PC, t)
        grid(c, lerp(x0, KXc, t), lerp(y0, yc - PC, t), W1[k], cell, fcs=full(2, 2, COL[k], 0.4),
             fs=lerp(24, 22, t), z=30 + k)
        if t >= 1:
            c.text(RX + N * PC + 55, yc, r"$\star$", fs=46)
    if p2 >= 1:
        c.text(KXc + PC, TYT, T("kernel slice"), fs=30)
    for k in range(3):                                   # stage 3: per-channel results appear, one by one
        if p3 * 3 <= k:
            continue
        yc = ys[k] + N * PC / 2
        c.text(RX + (N + 2) * PC + 165, yc, r"$=$", fs=46)
        grid(c, PRX, yc - M * PC / 2, parts[k], PC, fcs=hl(M, M, (0,), (0,), COL[k]), fs=22)
    if p4 > 0:                                           # stage 4: copies slide over one by one; running sum
        for a, b_ in ((0, 1), (1, 2)):
            c.text(PX, (ys[a] + ys[b_]) / 2 + N * PC / 2, r"$+$", fs=42)
        landed = [k for k in range(3) if p4 * 3 - k >= 1]
        if landed and not done:
            c.text(OX - 105, yb, r"$=$", fs=52)
            run = sum(parts[k] for k in landed)
            grid(c, OX, yb - M * BC / 2, run, BC, fcs=hl(M, M, (0,), (0,), COL[landed[-1]]), fs=26, z=35)
        for k in range(3):
            t = ease(p4 * 3 - k)
            if t <= 0 or t >= 1:
                continue
            yc = ys[k] + N * PC / 2
            cell = lerp(PC, BC, t)
            grid(c, lerp(PRX, OX, t), lerp(yc - M * PC / 2, yb - M * BC / 2, t), parts[k], cell,
                 fcs=hl(M, M, (0,), (0,), COL[k]), fs=lerp(22, 26, t), z=40 + k)
    if done:
        c.text(OX - 105, yb, r"$=$", fs=52)
        grid(c, OX, yb - M * BC / 2, H1, BC, fcs=hl(M, M, (0,), (0,), OCHRE), fs=26)
        under(c, OX + M * BC / 2, yb + M * BC / 2, r"$Z$", rf"${M} \times {M}$")
        c.text(OX + M * BC / 2, TYT, T("feature map"), fs=30)
        c.text(OX + M * BC / 2, TYT + 56, r"$(\mathrm{pre}$-$\mathrm{activation})$", fs=22, color=MUTED)
    buf = io.BytesIO()
    c.fig.savefig(buf, dpi=60, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB"), c


frames, durs = [], []
def add(im, ms):
    frames.append(im); durs.append(ms)

STEPS = 10
add(frame(0, 0, 0, 0, False)[0], 1500)
for i in range(1, 3 * STEPS + 1):
    add(frame(i / (3 * STEPS), 0, 0, 0, False)[0], 55)
durs[-1] = 1200
for i in range(1, 3 * STEPS + 1):
    add(frame(1, i / (3 * STEPS), 0, 0, False)[0], 55)
durs[-1] = 1200
for k in (1, 2, 3):
    add(frame(1, 1, k / 3, 0, False)[0], 800)
durs[-1] = 1200
for i in range(1, 3 * STEPS + 1):
    add(frame(1, 1, 1, i / (3 * STEPS) - 1e-9, False)[0], 55 if i % STEPS else 700)
add(frame(1, 1, 1, 1, True)[0], 4000)
q = [f.quantize(colors=96, method=Image.MEDIANCUT) for f in frames]
q[0].save(os.path.join(OUT, "s4-multichannel-anim-v2.gif"), save_all=True, append_images=q[1:], duration=durs, loop=0,
          optimize=True)
print(len(frames), os.path.getsize(os.path.join(OUT, "s4-multichannel-anim-v2.gif")) // 1024, "KB")

# key frames for the Quarto slides (full resolution)
for n, args in enumerate([(0, 0, 0, 0, False), (1, 0, 0, 0, False), (1, 1, 0, 0, False), (1, 1, 1, 0, False),
                          (1, 1, 1, 1, True)], 1):
    _, c = frame(*args)
    c.save(f"s4-multichannel-anim-v2-{n}", OUT)
