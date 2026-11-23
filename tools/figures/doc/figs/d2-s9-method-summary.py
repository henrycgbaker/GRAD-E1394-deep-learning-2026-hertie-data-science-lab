"""S9 LLMs in use: the closing answer, "how do you use an LLM as a method you can defend?", as four pictures.

One panel per line of the closing slide, each recalling a picture from the session:
  1 decide by what is missing: the gap -> the option (task format -> prompt; the task at scale -> fine-tune;
    the knowledge -> retrieve, set apart in ochre as in d2-s9-decision-table)
  2 write the prompt as a specification: a prompt with a schema, a pinned revision and a run log
    (d2-s9-prompt-anatomy, d2-s9-structured-output, d2-s9-open-vs-api, d2-s9-run-log)
  3 validate against hand labels: coder A's labels beside the model's (d2-s7-llm-eval-design grid style, seeded
    cells), then the kappa axis with the model at 0.63 and the human ceiling at 0.83 (the session's numbers)
  4 climb only when it falls short: the ladder's measured bars (0.58, 0.71, 0.86; ceiling 0.90, illustrative, as
    d2-s7-llm-adaptation-ladder) with retrieval beside it
Frames: 1-4 one panel each (the slide shows all four at once: use the static, = frame 4).
Outputs: d2-s9-method-summary-1.png ... -4.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, Circle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, BLUE, SAGE, TEAL, TT, BF, txt, rbox, arr, progress,
                              render, tint)

NAME = "d2-s9-method-summary"
CW, CH = 2640, 1060
PW, PX0 = 610, 30                      # panel width, first panel left
GY0, GY1 = 120, 600                    # glyph area
HEAD = ["decide by\nwhat is missing", "write the prompt\nas a specification", "validate against\nhand labels",
        "climb only when\nit falls short"]
SUB = ["the task, the knowledge,\nor consistency at scale", "structured output, a pinned\nmodel, every run logged",
       "held out; " + r"$\kappa$" + " beside the human\nceiling, with an interval",
       "and retrieve only when\nfacts are missing"]
K_MODEL, K_HUMAN = 0.63, 0.83          # d2-s7-llm-eval-design
LADDER = [0.58, 0.71, 0.86]
CEIL = 0.90
rng = np.random.default_rng(3)
CELLS_A = set(rng.choice(36, 5, replace=False).tolist())
CELLS_M = (CELLS_A - {sorted(CELLS_A)[0]}) | {int(rng.choice(sorted(set(range(36)) - CELLS_A)))}


def px(k):
    return PX0 + k * (PW + 20)


def decide(c, x0):
    txt(c, x0 + PW / 2, GY0 + 20, "what is the model missing?", fs=23, color=INK)
    rows = [("the task format", "prompt", "#555555"), ("the task, at scale", "fine-tune", BLUE),
            ("the knowledge", "retrieve", OCHRE)]
    for i, (gap, opt, col) in enumerate(rows):
        y = GY0 + 120 + i * 120 + (30 if i == 2 else 0)
        rbox(c, x0 + 5, y - 38, 360, 76, ec="#9a9a9a", fc="white", lw=2.2, r=10)
        txt(c, x0 + 185, y, gap, fs=21)
        arr(c, (x0 + 372, y), (x0 + 400, y), color="#8a8a8a", lw=2.8, head=16)
        rbox(c, x0 + 405, y - 38, 195, 76, ec=col, fc=tint(col, 0.15), lw=3, r=10)
        txt(c, x0 + 502, y, opt, fs=21, fam=BF)
    c.ax.plot([x0 + 20, x0 + PW - 20], [GY0 + 330, GY0 + 330], color=tint(OCHRE, 0.6), lw=2, ls=(0, (5, 4)))


def specify(c, x0):
    rbox(c, x0 + 10, GY0, 340, 430, ec=INK, fc="white", lw=3, r=12)
    txt(c, x0 + 30, GY0 + 40, "prompt_v3.txt", fs=21, ha="left", fam=TT)
    for j, w in enumerate([260, 210, 270, 190, 240, 160]):
        c.ax.plot([x0 + 34, x0 + 34 + w], [GY0 + 95 + j * 34] * 2, color="#9a9a9a", lw=5, solid_capstyle="round",
                  zorder=5)
    rbox(c, x0 + 30, GY0 + 320, 300, 80, ec=OCHRE, fc=tint(OCHRE, 0.15), lw=2.4, r=8)
    txt(c, x0 + 180, GY0 + 360, '{"label": ?}', fs=21, fam=TT)
    for i, (s, sub, col) in enumerate([("schema", "7 labels", OCHRE), ("a3f9c21", "pinned", TEAL),
                                       ("run log", "every call", INK)]):
        y = GY0 + 70 + i * 145
        rbox(c, x0 + 375, y - 48, 225, 96, ec=col, fc=tint(col, 0.10), lw=2.6, r=10)
        txt(c, x0 + 487, y - 16, s, fs=21, fam=TT)
        txt(c, x0 + 487, y + 22, sub, fs=20, color=MUTED)


def validate(c, x0):
    S = 34
    for g, (cells, lab) in enumerate([(CELLS_A, "coder A"), (CELLS_M, "model")]):
        gx = x0 + 50 + g * 290
        txt(c, gx + 3 * S, GY0 + 15, lab, fs=22)
        for i in range(36):
            r, q = divmod(i, 6)
            fc = SAGE if i in cells else "#e6e6e6"
            c.ax.add_patch(Rectangle((gx + q * S, GY0 + 50 + r * S), S, S, fc=fc, ec="white", lw=2))
            if g == 1 and (i in CELLS_A) != (i in CELLS_M):
                c.ax.add_patch(Rectangle((gx + q * S + 2, GY0 + 52 + r * S), S - 4, S - 4, fc="none", ec=INK,
                                         lw=2.6, zorder=4))
    ya, xa0, xa1 = GY0 + 380, x0 + 40, x0 + PW - 40      # kappa axis 0..1
    xk = lambda v: xa0 + v * (xa1 - xa0)                 # noqa: E731
    c.ax.add_patch(Rectangle((xk(K_HUMAN), ya - 40), xk(1) - xk(K_HUMAN), 40, fc="none", ec="#bdbdbd", hatch="///",
                             lw=0))
    c.ax.plot([xa0, xa1], [ya, ya], color="#9a9a9a", lw=2)
    for v in (0, 1):
        txt(c, xk(v), ya + 30, f"{v:g}", fs=20, color="#7a7a7a")
    txt(c, xa0 - 10, ya - 20, r"$\kappa$", fs=24, ha="right")
    c.ax.plot([xk(K_HUMAN)] * 2, [ya - 55, ya], color=INK, lw=2.6, ls=(0, (4, 3)))
    txt(c, xk(K_HUMAN), ya - 72, f"humans {K_HUMAN:.2f}", fs=20)
    c.ax.add_patch(Circle((xk(K_MODEL), ya - 18), 14, fc=TEAL, ec="white", lw=2, zorder=5))
    txt(c, xk(K_MODEL), ya + 32, f"model {K_MODEL:.2f}", fs=20)


def climb(c, x0):
    yb, yt = GY0 + 430, GY0 + 60                          # 0.4 .. 1.0
    yf = lambda v: yb - (v - 0.4) / 0.6 * (yb - yt)     # noqa: E731
    c.ax.plot([x0 + 20, x0 + 385], [yb, yb], color="#9a9a9a", lw=2)
    c.ax.plot([x0 + 20, x0 + 385], [yf(CEIL)] * 2, color=MUTED, lw=2.2, ls=(0, (6, 4)))
    txt(c, x0 + 20, yf(CEIL) - 24, f"ceiling {CEIL:.2f}", fs=20, ha="left", color=MUTED)
    for i, v in enumerate(LADDER):
        xb = x0 + 40 + i * 115
        c.ax.add_patch(Rectangle((xb, yf(v)), 90, yb - yf(v), fc=BLUE if i == 2 else "#c4c4c4", ec="none"))
        txt(c, xb + 45, yf(v) + 26, f"{v:.2f}", fs=20, color="white" if i == 2 else INK)
    rbox(c, x0 + 410, GY0 + 150, 195, 200, ec=OCHRE, fc=tint(OCHRE, 0.1), lw=2.4, r=12)
    txt(c, x0 + 507, GY0 + 205, "RAG", fs=22, fam=BF)
    txt(c, x0 + 507, GY0 + 280, "beside,\nfor facts", fs=20, color=MUTED, linespacing=1.25)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    for k, fn in enumerate([decide, specify, validate, climb]):
        x0 = px(k)
        on = k < f
        if k:
            c.ax.plot([x0 - 10, x0 - 10], [GY0 - 20, CH - 200], color="#e6e6e6", lw=2)
        if not on:
            txt(c, x0 + PW / 2, GY1 + 90, HEAD[k], fs=26, color="#d6d6d6", linespacing=1.15)
            continue
        fn(c, x0)
        txt(c, x0 + PW / 2, GY1 + 90, HEAD[k], fs=26, fam=BF, linespacing=1.15)
        txt(c, x0 + PW / 2, GY1 + 210, SUB[k], fs=21, color=MUTED, linespacing=1.3)
    txt(c, 40, 55, "using an LLM as a method you can defend", fs=30, ha="left")
    progress(c, f - 1, ["decide", "specify", "validate", "climb"], CW, CH, w=480, fs=21, y=CH - 95)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3, 4], 2600, hold=5000)
