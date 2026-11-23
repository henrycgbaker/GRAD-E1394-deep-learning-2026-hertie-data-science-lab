"""S9 LLMs in use: pin the model. The same call re-run in 2026, 2027 and 2028, on open weights and on an API.

Two timelines, January 2026 to December 2028. Top: open weights pinned to one revision (a commit hash on the
Hub); the file never changes, so every re-run of the same greedy call gives the same label. Bottom: an API alias
such as `model-latest`, which the provider points at a new snapshot from time to time and later retires; the
same call gives a different label after the switch and an error after the retirement.

All names are generic (no real provider or model): `<family>/<size>-Instruct`, revision `a3f9c21`;
`model-latest` -> snapshots `model-2026-01`, `model-2026-10`, `model-2027-08`, retired 2028-03. The dates and
labels are an illustration of what can happen, not a record of any provider.

Frames: a "now" cursor moves along the time axis; what lies after it is not yet drawn.
1 first run, 2026-03: both give welfare  2 re-run, 2027-02: open weights same; the alias now points at a new
snapshot, which says economy  3 re-run, 2028-06: open weights same; the alias is retired, the call fails.
Outputs: d2-s9-open-vs-api-1.png ... -3.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s7_llm_common import (Canvas, INK, MUTED, TEAL, SAGE, TERRA, TT, BF, txt, rbox, progress, render,
                              tint)

NAME = "d2-s9-open-vs-api"
T0, T1 = 2026.0, 2029.0                       # time axis, in years
RUNS = [2026 + 2 / 12, 2027 + 1 / 12, 2028 + 5 / 12]          # 2026-03, 2027-02, 2028-06
RUN_LAB = ["2026-03", "2027-02", "2028-06"]
SNAP = [(2026.0, 2026 + 9 / 12, "model-2026-01"), (2026 + 9 / 12, 2027 + 7 / 12, "model-2026-10"),
        (2027 + 7 / 12, 2028 + 2 / 12, "model-2027-08")]
RETIRED = 2028 + 2 / 12
OPEN_OUT = ["welfare", "welfare", "welfare"]
API_OUT = ["welfare", "economy", "error: model not found"]

CW, CH = 2600, 1360
XA, XB = 620, 2540
Y_AX = 250
L1, L2 = 470, 860                             # lane centres
BH = 76


def xt(t):
    return XA + (t - T0) / (T1 - T0) * (XB - XA)


def tick(c, x, y, col=SAGE, s=20):
    c.ax.plot([x - s, x - s * 0.3, x + s], [y, y + s * 0.7, y - s * 0.8], color=col, lw=5.5, zorder=8,
              solid_capstyle="round", solid_joinstyle="round")


def cross(c, x, y, col=TERRA, s=16):
    for d in (1, -1):
        c.ax.plot([x - s, x + s], [y - d * s, y + d * s], color=col, lw=5.5, zorder=8, solid_capstyle="round")


def output(c, x, y, s, ok, same=True):
    """The label a re-run returns, in a token box under the lane, with a tick or a cross."""
    col = INK if ok else TERRA
    w = 30 + 25 * len(s)
    rbox(c, x - w / 2, y - 30, w, 60, ec=TEAL if ok else TERRA, fc="white", lw=2.6, r=10, z=6)
    txt(c, x, y, s, fs=23, fam=TT, color=col, z=7)
    (tick if ok else cross)(c, x + w / 2 + 34, y)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    now = RUNS[f - 1]
    txt(c, 40, 62, "pin the model: the same call, re-run over three years", fs=32, ha="left")

    # time axis
    c.ax.plot([XA, XB], [Y_AX, Y_AX], color="#9a9a9a", lw=2, zorder=1)
    for y in (2026, 2027, 2028, 2029):
        c.ax.plot([xt(y)] * 2, [Y_AX - 10, Y_AX + 10], color="#9a9a9a", lw=2, zorder=1)
        c.ax.plot([xt(y)] * 2, [Y_AX + 20, 1060], color="#f0f0f0", lw=1.4, zorder=0)
    for y in (2026, 2027, 2028):
        txt(c, xt(y + 0.5), Y_AX - 36, f"{y}", fs=25, color="#7a7a7a")

    # lane labels
    txt(c, 40, L1 - 40, "open weights", fs=27, ha="left", fam=BF)
    txt(c, 40, L1 + 6, "<family>/<size>-Instruct", fs=19, ha="left", fam=TT, color=MUTED)
    txt(c, 40, L1 + 44, "revision a3f9c21", fs=21, ha="left", fam=TT)
    txt(c, 40, L2 - 40, "API model", fs=27, ha="left", fam=BF)
    txt(c, 40, L2 + 6, "name in your code:", fs=21, ha="left", color=MUTED)
    txt(c, 40, L2 + 44, "model-latest", fs=21, ha="left", fam=TT)
    txt(c, 40, L2 + 82, "points at a snapshot", fs=21, ha="left", color=MUTED)

    # lane 1: one pinned file; it cannot change, so its future is known too
    xn = xt(now)
    c.ax.add_patch(Rectangle((XA, L1 - BH / 2), XB - XA, BH, fc=tint(TEAL, 0.25), ec=TEAL, lw=2.4, zorder=3))
    txt(c, XA + 20, L1, "a3f9c21: the same file, every time", fs=22, ha="left", fam=TT, z=7,
        bbox=dict(fc=tint(TEAL, 0.25), ec="none", pad=4))

    # lane 2: the alias points at whatever the provider serves now
    for a, b, lab in SNAP:
        if a >= now:
            continue
        b2 = min(b, now)
        c.ax.add_patch(Rectangle((xt(a), L2 - BH / 2), xt(b2) - xt(a), BH, fc=tint(TERRA, 0.12 + 0.12 * SNAP.index(
            (a, b, lab))), ec="white", lw=3, zorder=3))
        c.ax.plot([xt(a)] * 2, [L2 - BH / 2 - 34, L2 - BH / 2], color=TERRA, lw=2, zorder=3)
        txt(c, xt(a) + 10, L2 - BH / 2 - 22, lab, fs=20, ha="left", fam=TT, color="#8a3b2a", z=7,
            bbox=dict(fc="white", ec="none", pad=3))
    if now > RETIRED:
        c.ax.add_patch(Rectangle((xt(RETIRED), L2 - BH / 2), xn - xt(RETIRED), BH, fc="#555555", ec="white", lw=3,
                                 zorder=3))
        c.ax.plot([xt(RETIRED)] * 2, [L2 - BH / 2 - 34, L2 - BH / 2], color="#555555", lw=2, zorder=3)
        txt(c, xt(RETIRED) + 10, L2 - BH / 2 - 22, "retired", fs=21, ha="left", color="#555555", z=7)
    c.ax.add_patch(Rectangle((xn, L2 - BH / 2), XB - xn, BH, fc="none", ec="#cccccc", lw=1.6, ls=(0, (4, 4)),
                             zorder=2))
    txt(c, (xn + XB) / 2, L2, "?", fs=30, color="#9a9a9a")

    # the re-runs so far
    for k in range(f):
        x = xt(RUNS[k])
        on = k == f - 1
        c.ax.plot([x, x], [Y_AX + 70, L2 + 75], color=INK if on else "#b0b0b0", lw=2.0, zorder=0.5)  # behind lanes
        output(c, x, L1 + 108, OPEN_OUT[k], True)
        ok = API_OUT[k] == "welfare"
        if k < 2:
            output(c, x, L2 + 108, API_OUT[k], ok)
        else:                                                   # the error, right-aligned so it stays on canvas
            w = 30 + 25 * len(API_OUT[k])
            xr = min(x, XB - w / 2 - 70)
            output(c, xr, L2 + 108, API_OUT[k], False)
        txt(c, x, Y_AX + 46, f"re-run {RUN_LAB[k]}" if k else f"first run {RUN_LAB[k]}", fs=21,
            color=INK if on else MUTED, fam=BF if on else "cmr10")

    # now cursor
    c.ax.plot([xn, xn], [Y_AX + 75, 1060], color=INK, lw=2.4, ls=(0, (6, 4)), zorder=5)

    if f == 1:
        txt(c, 40, 1110, "today both give the same label", fs=25, ha="left")
    if f == 2:
        txt(c, 40, 1110, "the name in your code stayed the same; the model behind it did not", fs=25, ha="left")
    if f == 3:
        txt(c, 40, 1110, "pin: family, size and the revision hash; for an API, the dated version and the run date",
            fs=25, ha="left")
    progress(c, f - 1, ["first run 2026", "re-run 2027", "re-run 2028"], CW, CH, w=520, fs=21, y=CH - 115)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], 3000, hold=5000)
