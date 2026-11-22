"""S7 LLMs: tool calling, and an agent as that loop repeated.

The context window is one growing list of turns. The model reads it and writes the next turn; when that turn
is a structured call (JSON), the harness (your code, outside the model) runs the function and appends the
result as a tool turn; the model then continues from the longer context. Two calls here, then the answer.
The model never executes anything: it only writes text that your code chooses to run.

Example: "What share of Bundestag seats did the Greens win in 2021?" -> lookup_seats -> 118 of 736 ->
calculator("118 / 736") -> 0.1603 (computed below) -> "16.0%". 118 seats of 736: 2021 Bundestag result.

Colours: model TEAL; text the model wrote OCHRE (as in the generation loop); the harness and the tool results
SAGE; the question and system text grey.

Outputs: d2-s7-llm-tool-loop-1.png ... -7.png, .gif, and the static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Circle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, TEAL, SAGE, GHOST, BF, TT, txt, rbox, model_box, arr,
                              progress, render, tint)

NAME = "d2-s7-llm-tool-loop"
SEATS, TOTAL = 118, 736
SHARE = SEATS / TOTAL                                   # 0.1603
# (role, text, kind): kind ctx = given, out = written by the model, tool = appended by the harness
TURNS = [
    ("system", "Tools: lookup_seats(party, year),\n       calculator(expr)", "ctx"),
    ("user", "What share of Bundestag seats did\nthe Greens win in 2021?", "ctx"),
    ("assistant", '{"tool": "lookup_seats",\n "party": "Greens", "year": 2021}', "out"),
    ("tool", f'{{"seats": {SEATS}, "total": {TOTAL}}}', "tool"),
    ("assistant", f'{{"tool": "calculator",\n "expr": "{SEATS} / {TOTAL}"}}', "out"),
    ("tool", f"{SHARE:.4f}", "tool"),
    ("assistant", f"The Greens won {SEATS} of {TOTAL} seats,\n{100 * SHARE:.1f}% of the Bundestag.", "out"),
]
CALLS = {3: f'lookup_seats("Greens", 2021)', 5: f"calculator({SEATS} / {TOTAL})"}
RESULTS = {3: f"-> {SEATS}, {TOTAL}", 5: f"-> {SHARE:.4f}"}
# frame -> number of turns shown
SHOWN = {1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 7}
STEPS = ["question", "model writes a call", "harness runs it", "another call", "harness runs it",
         "model answers", "agent = the loop"]

CW, CH = 2800, 1380
LX0, LX1 = 60, 1250                                     # context column
TY0, TGAP = 120, 18
FS_T, RC = 22, 245                                      # turn text size, role column width
MX0, MY0, MW, MH = 1460, 90, 500, 230                   # model
HX0, HY0, HX1, HY1 = 2130, 70, 2770, 470                # harness
Y_RET = 1080                                            # harness return path runs along this line


def turn_layout():
    ys, hs, y = [], [], TY0
    for _, text, _ in TURNS:
        n = text.count("\n") + 1
        h = 36 + n * 42
        ys.append(y)
        hs.append(h)
        y += h + TGAP
    return ys, hs


YS, HS = turn_layout()


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    n = SHOWN[f]
    new = n - 1 if f >= 2 else None                       # index of the turn added in this frame
    agent = f == 7

    # ---------------- context column
    txt(c, LX0, 60, "context window", fs=25, ha="left", color=MUTED)
    txt(c, LX1, 60, "one growing token sequence", fs=20, ha="right", color=MUTED)
    for i, (role, text, kind) in enumerate(TURNS):
        y, h = YS[i], HS[i]
        if i >= n:
            rbox(c, LX0, y, LX1 - LX0, h, ec="#e6e6e6", fc="white", lw=2.0, r=10, ls=(0, (4, 3)))
            continue
        ec, fc = {"ctx": ("#9a9a9a", "white"), "out": (OCHRE, tint(OCHRE, 0.16)),
                  "tool": (SAGE, tint(SAGE, 0.18))}[kind]
        hot = i == new and not agent
        rbox(c, LX0, y, LX1 - LX0, h, ec=INK if hot else ec, fc=fc, lw=4.2 if hot else 2.8, r=10)
        txt(c, LX0 + 20, y + h / 2, role, fs=FS_T - 3, ha="left", color=MUTED, fam=TT)
        txt(c, LX0 + RC, y + h / 2 + 1, text, fs=FS_T, ha="left", fam=TT, linespacing=1.3)
    if n == len(TURNS):
        txt(c, LX0 + RC, YS[-1] + HS[-1] + 22, "then an end-of-turn token: stop", fs=20, ha="left", va="top",
            color=MUTED)

    # ---------------- model
    yin = MY0 + MH / 2
    arr(c, (LX1 + 12, yin), (MX0 - 12, yin), color="#8a8a8a", lw=3.4, head=24)
    txt(c, (LX1 + MX0) / 2, yin - 34, "reads all", fs=20, color=MUTED)
    model_box(c, MX0, MY0, MW, MH, label="model", sub="writes text", fs=34)

    # ---------------- harness
    on = f >= 2
    hcol = SAGE if on else tint(SAGE, 0.4)
    rbox(c, HX0, HY0, HX1 - HX0, HY1 - HY0, ec=hcol, fc=tint(SAGE, 0.08), lw=3.6, r=18, ls=(0, (6, 3)))
    txt(c, (HX0 + HX1) / 2, HY0 + 46, "harness", fs=29, color=INK if on else GHOST)
    txt(c, (HX0 + HX1) / 2, HY0 + 90, "your code, outside the model", fs=20, color=MUTED if on else GHOST)
    steps = ["parse the call", "run the function", "append the result"]
    for k, s_ in enumerate(steps):
        act = (f in (2, 4) and k == 0) or (f in (3, 5) and k > 0)
        txt(c, HX0 + 40, HY0 + 150 + k * 46, f"{k + 1}  {s_}", fs=22, ha="left",
            color=INK if act else ("#8a8a8a" if on else GHOST), fam=BF if act else "cmr10")
    if f in (3, 5):
        txt(c, HX0 + 34, HY1 - 74, CALLS[f], fs=17, ha="left", fam=TT)
        txt(c, HX0 + 34, HY1 - 38, RESULTS[f], fs=17, ha="left", fam=TT)
    if on:
        txt(c, (HX0 + HX1) / 2, HY1 + 40, "the model only writes text;", fs=21, color=MUTED)
        txt(c, (HX0 + HX1) / 2, HY1 + 86, "your code decides what runs", fs=21, color=MUTED)

    # ---------------- the active arrow of this frame
    if f in (2, 4, 6):                                    # the model writes a turn into the context
        xm = MX0 + MW * 0.3
        ym = YS[new] + HS[new] / 2
        c.ax.plot([xm, xm, LX1 + 40], [MY0 + MH + 6, ym, ym], color=INK, lw=4.2, zorder=5,
                  solid_joinstyle="miter")
        arr(c, (LX1 + 41, ym), (LX1 + 10, ym), color=INK, lw=4.2, head=28, z=5)
        txt(c, xm + 22, ym - 34, "appended", fs=21, ha="left", color=INK)
        if f in (2, 4):                                   # ... and it is a call, so the harness takes it
            arr(c, (MX0 + MW + 10, yin), (HX0 - 12, yin), color=OCHRE, lw=4.4, head=30, z=5)
            txt(c, (MX0 + MW + HX0) / 2, yin - 34, "call", fs=22, color=INK)
    if f in (3, 5):                                       # the harness appends the result
        xh = (HX0 + HX1) / 2
        ym = YS[new] + HS[new] / 2
        xv = LX1 + 90
        c.ax.plot([xh, xh, xv, xv, LX1 + 40], [HY1 + 120, Y_RET, Y_RET, ym, ym], color=SAGE, lw=4.4, zorder=5,
                  solid_joinstyle="miter")
        arr(c, (LX1 + 41, ym), (LX1 + 10, ym), color=SAGE, lw=4.4, head=28, z=5)
        txt(c, (xh + xv) / 2, Y_RET + 38, "result appended as a tool turn", fs=22, color=INK)

    # ---------------- an agent is this loop, repeated
    if agent:
        cx, cy, r, rn = 2400, 985, 236, 128
        labs = [("model picks\nnext step", 90), ("calls\na tool", -30), ("reads the\nresult", 210)]
        pts = [(cx + r * np.cos(np.deg2rad(d)), cy - r * np.sin(np.deg2rad(d))) for _, d in labs]
        for k in range(3):
            p, q = np.array(pts[k]), np.array(pts[(k + 1) % 3])
            d = (q - p) / np.linalg.norm(q - p)
            arr(c, tuple(p + d * (rn + 14)), tuple(q - d * (rn + 14)), color=INK, lw=3.8, head=28, rad=-0.3)
        for (s_, _), p in zip(labs, pts):
            c.ax.add_patch(Circle(p, rn, fc="white", ec=INK, lw=3.2, zorder=4))
            txt(c, *p, s_, fs=20, linespacing=1.25, z=6)
        tx = 1690
        txt(c, tx, 890, "an agent:", fs=26, fam=BF)
        txt(c, tx, 960, "this loop, repeated until", fs=24)
        txt(c, tx, 1005, "the model decides it is done", fs=24)
        txt(c, tx, 1070, "every step is a model decision", fs=21, color=MUTED)

    progress(c, f - 1, STEPS, CW, CH, w=360, fs=16)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(1, 8)), [2000, 2400, 2400, 2200, 2200, 2600, 0], hold=5000)
    print("share", round(SHARE, 4))
