"""S7 LLMs: the adaptation ladder. Zero-shot prompt -> few-shot -> embed + classical model -> fine-tune a small
encoder -> LoRA -> full fine-tuning, with RAG drawn BESIDE the ladder: it adds knowledge to the context, it is
not a step up in accuracy for a classifier.

Each rung shows what changes (a mini input box over a mini weight grid: the input grows for the prompting
rungs; embed + classical keeps a frozen encoder and trains a small classifier (LR) on its vectors; the small
encoder trains every weight of a smaller grid; LoRA adds two thin trained matrices A (d x r) and B (r x d)
beside the frozen grid; full fine-tuning trains every weight), what it needs (labels, compute), when to move on,
and the macro-F1 from d2-s65-accuracy-ladder.py (illustrative values, not measurements: 0.58 zero-shot,
0.71 few-shot, 0.74 few-shot with structured output, 0.86 LoRA with ~2k labels, human-human agreement 0.90 as
the ceiling). Those values are unchanged.
The two encoder rungs (outline S9 G1) have NO measured value in the session text, so they get no bar: a "?"
and "the notebook measures it", stated on the figure. Full fine-tuning gets no bar either: the session text
only says "about the same as LoRA on most tasks".
RAG sits in its own panel to the right, outside the F1 axis: it supplies missing knowledge, not the task.

Colours: frozen weights grey, trained weights BLUE (as in the LoRA figures); retrieved passages OCHRE (as in
the RAG figure); the prompting rungs grey bars, LoRA BLUE, as in d2-s65-accuracy-ladder.

Frames: 1-6 the rungs one by one (3 embed + classical, 4 small encoder), 7 RAG beside the ladder, 8 the whole
picture with the climbing order and rule.
Outputs: d2-s7-llm-adaptation-ladder-1.png ... -8.png, .gif, and the static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle, Circle
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, BLUE, BF, txt, rbox, arr, progress, render, tint)

NAME = "d2-s7-llm-adaptation-ladder"
KINDS = ["zero", "few", "embed", "enc", "lora", "full"]     # the ladder; "rag" is drawn beside it
RUNGS = ["zero-shot\nprompt", "few-shot\nprompt", "embed +\nclassical", "fine-tune\nan encoder",
         "LoRA\n(an LLM)", "full\nfine-tuning"]
F1 = [0.58, 0.71, None, None, 0.86, None]    # d2-s65-accuracy-ladder (illustrative); encoder rungs not measured
F1_STRUCT = 0.74                             # few-shot + structured output
HUMAN = 0.90
CHANGES = ["the instruction", "+ worked examples", "a classifier on\nfrozen vectors", "every weight of\na small model",
           "two thin matrices,\nunder 1% of weights", "every weight"]
LABELS = ["none", "3 to 10\nexamples", "hundreds", "hundreds to\nthousands", "hundreds to\na few thousand",
          "as for LoRA"]
COMPUTE = ["per query", "per query,\nlonger input", "a CPU", "one GPU", "one GPU,\nhours", "several\nlarge GPUs"]
MOVE_ON = ["format or label\nwords are wrong", "it plateaus\nbelow the ceiling", "the vectors miss\nthe distinction",
           "it plateaus\nbelow the ceiling", "rarely: LoRA\nstill falls short", "top rung"]
RAG = dict(change="+ retrieved passages", labels="none, but\ndocuments", compute="index once,\nthen per query",
           when="use it when the answer\nneeds facts it lacks")
STEPS = ["zero-shot", "few-shot", "embed + LR", "encoder", "LoRA", "full", "RAG beside", "climb"]

CW, CH = 3300, 1740
LBL_X = 40
XC = [450 + 393 * k for k in range(6)]       # ladder column centres
COL_W = 393
PX0, PX1 = 2710, CW - 30                     # the RAG panel, beside the ladder
XR = (PX0 + PX1) / 2
AX_END = PX0 - 50                            # the F1 axis stops before the panel
Y_NAME, Y_IN, Y_W, Y_CHG = 85, 160, 330, 565
S = 24                                       # weight-cell size; grid is 6 x 6
Y_BASE, Y_TOP = 1010, 650                    # macro-F1 0.4 at Y_BASE, 1.0 at Y_TOP
Y_LAB, Y_CMP, Y_MOVE = 1105, 1240, 1375


def yf(v):
    return Y_BASE - (v - 0.4) / 0.6 * (Y_BASE - Y_TOP)


def text_lines(c, x0, y0, n, w, col="#9a9a9a", dy=20, lw=5):
    for k in range(n):
        c.ax.plot([x0, x0 + w * (0.95 if k % 2 == 0 else 0.7)], [y0 + k * dy] * 2, color=col, lw=lw,
                  solid_capstyle="round", zorder=5)


def wgrid(c, x0, y0, n, trained):
    for i in range(n):
        for j in range(n):
            fc = tint(BLUE, 0.75) if trained else "#d9d9d9"
            c.ax.add_patch(Rectangle((x0 + j * S, y0 + i * S), S, S, fc=fc, ec="white", lw=1.6, zorder=3))
    c.ax.add_patch(Rectangle((x0, y0), n * S, n * S, fc="none", ec=BLUE if trained else "#8a8a8a",
                             lw=3.4 if trained else 2.2, zorder=4))


def icon(c, kind, x, tcol=INK, change=""):
    """Input box over weight grid for one rung (kind: zero, few, embed, enc, lora, full, rag) centred on x."""
    iw, ih = 270, 145
    x0 = x - iw / 2
    hot_in = kind in ("zero", "few", "rag")
    rbox(c, x0, Y_IN, iw, ih, ec=INK if hot_in else "#9a9a9a", fc="white", lw=4.0 if hot_in else 2.4, r=10)
    text_lines(c, x0 + 22, Y_IN + 24, 1, 195, col="#555555")                      # the instruction
    if kind == "few":
        for j in range(3):
            yy = Y_IN + 54 + j * 26
            c.ax.plot([x0 + 22, x0 + 165], [yy, yy], color="#8a8a8a", lw=5, solid_capstyle="round", zorder=5)
            c.ax.plot([x0 + 187, x0 + 230], [yy, yy], color=INK, lw=5, solid_capstyle="round", zorder=5)
    if kind == "rag":
        for j in range(2):
            rbox(c, x0 + 18, Y_IN + 46 + j * 44, iw - 36, 36, ec=OCHRE, fc=tint(OCHRE, 0.2), lw=2.2, r=6)
            text_lines(c, x0 + 32, Y_IN + 58 + j * 44, 1, 195, col=OCHRE, lw=4)
    gy0 = Y_W - 10
    if kind == "embed":                                   # frozen encoder -> vectors -> a small classifier
        gx0 = x - 3 * S - 70
        wgrid(c, gx0, gy0, 6, False)
        arr(c, (gx0 + 6 * S + 10, gy0 + 3 * S), (gx0 + 6 * S + 52, gy0 + 3 * S), color="#9a9a9a", lw=2.6, head=16)
        cx = gx0 + 6 * S + 96
        c.ax.add_patch(Circle((cx, gy0 + 3 * S), 40, fc=tint(BLUE, 0.3), ec=BLUE, lw=3, zorder=4))
        txt(c, cx, gy0 + 3 * S, "LR", fs=22)
    elif kind == "enc":                                   # a smaller model, every weight trained
        wgrid(c, x - 2 * S, gy0 + S, 4, True)
    else:
        gx0 = x - 3 * S - (100 if kind == "lora" else 0)
        wgrid(c, gx0, gy0, 6, kind == "full")
        if kind == "lora":                                # W0 + A B, r = 1 here
            txt(c, gx0 + 6 * S + 25, gy0 + 3 * S, r"$+$", fs=28, color=INK)
            ax0 = gx0 + 6 * S + 50
            for i in range(6):                            # A: d x r
                c.ax.add_patch(Rectangle((ax0, gy0 + i * S), S, S, fc=tint(BLUE, 0.75), ec="white", lw=1.6, zorder=3))
            c.ax.add_patch(Rectangle((ax0, gy0), S, 6 * S, fc="none", ec=BLUE, lw=3.2, zorder=4))
            bx0 = ax0 + S + 12
            for j in range(6):                            # B: r x d
                c.ax.add_patch(Rectangle((bx0 + j * S, gy0), S, S, fc=tint(BLUE, 0.75), ec="white", lw=1.6, zorder=3))
            c.ax.add_patch(Rectangle((bx0, gy0), 6 * S, S, fc="none", ec=BLUE, lw=3.2, zorder=4))
            txt(c, ax0 + S + 14, gy0 + 4.5 * S, r"$A$", fs=24, color=BLUE, ha="left")
            txt(c, bx0 + 3 * S, gy0 + S + 26, r"$B$", fs=24, color=BLUE)
    txt(c, x, Y_CHG, change, fs=22, color=tcol, linespacing=1.3)


def draw(f):
    """f = 1..6: rungs shown; 7: + RAG beside the ladder; 8: the whole picture with the climbing rule."""
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    n = min(f, 6)
    cur = f - 1 if f <= 6 else None
    rag_on, rag_hot = f >= 7, f == 7

    # row labels
    for y, s in [(Y_IN + 75, "input"), (Y_W + 65, "weights"), ((Y_BASE + Y_TOP) / 2 - 20, "macro-F1"),
                 (Y_LAB, "labels"), (Y_CMP, "compute"), (Y_MOVE, "move on\nwhen")]:
        txt(c, LBL_X, y, s, fs=25, ha="left", color=MUTED, linespacing=1.2)
    txt(c, LBL_X, (Y_BASE + Y_TOP) / 2 + 22, "illustrative", fs=21, ha="left", color=MUTED)
    for sep in (Y_CHG + 60, Y_BASE + 35):
        c.ax.plot([LBL_X, AX_END], [sep, sep], color="#e6e6e6", lw=1.6, zorder=1)

    # F1 axis: faint gridlines and the human ceiling (the ladder only)
    for v in (0.4, 0.6, 0.8, 1.0):
        c.ax.plot([250, AX_END], [yf(v)] * 2, color="#eeeeee" if v > 0.4 else "#9a9a9a", lw=1.4 if v > 0.4 else 2,
                  zorder=1)
        txt(c, 240, yf(v), f"{v:.1f}", fs=21, ha="right", color="#8a8a8a")
    c.ax.plot([250, AX_END], [yf(HUMAN)] * 2, color=MUTED, lw=2.4, ls=(0, (6, 4)), zorder=2)
    txt(c, XC[0] - COL_W / 2 + 20, yf(HUMAN) - 28, f"human-human agreement {HUMAN:.2f}: the ceiling", fs=23,
        ha="left", color=MUTED)

    for k in range(6):
        on = k < n
        hot = k == cur
        name_col = INK if (hot or f == 8) else ("#8a8a8a" if on else "#d0d0d0")
        txt(c, XC[k], Y_NAME, RUNGS[k], fs=27, color=name_col, fam=BF if hot else "cmr10", linespacing=1.1)
        if not on:
            continue
        tcol = INK if (hot or f == 8) else "#8a8a8a"           # earlier rungs recede
        icon(c, KINDS[k], XC[k], tcol, CHANGES[k])
        bw = 160
        if F1[k] is not None:
            col = BLUE if KINDS[k] == "lora" else "#c4c4c4"
            c.ax.add_patch(Rectangle((XC[k] - bw / 2, yf(F1[k])), bw, Y_BASE - yf(F1[k]), fc=col, ec="none", zorder=3))
            txt(c, XC[k], yf(F1[k]) + 30, f"{F1[k]:.2f}", fs=24, color="white" if KINDS[k] == "lora" else INK)
            if k == 1:                                                # + structured output
                c.ax.add_patch(Rectangle((XC[k] - bw / 2, yf(F1_STRUCT)), bw, yf(F1[k]) - yf(F1_STRUCT),
                                         fc="white", ec="#9a9a9a", lw=1.8, ls=(0, (3, 2)), zorder=3))
                txt(c, XC[k] + bw / 2 + 12, yf(F1_STRUCT) - 2, f"{F1_STRUCT:.2f} with\nstructured\noutput", fs=20,
                    ha="left", va="top", color=MUTED, linespacing=1.15)
        elif KINDS[k] in ("embed", "enc"):                            # no measured value: say so
            txt(c, XC[k] + 20, yf(0.79), "?", fs=40, color="#8a8a8a")
            txt(c, XC[k] + 20, yf(0.525), "no number:\nthe notebook\nmeasures it", fs=21, color=MUTED,
                linespacing=1.15)
        else:
            txt(c, XC[k], yf(0.6), "about the same\nas LoRA on\nmost tasks", fs=22, color=MUTED, linespacing=1.25)
        for y, rows in ((Y_LAB, LABELS), (Y_CMP, COMPUTE), (Y_MOVE, MOVE_ON)):
            txt(c, XC[k], y, rows[k], fs=22, linespacing=1.25, color=tcol)

    # RAG: its own panel beside the ladder, outside the F1 axis
    c.ax.plot([PX0 - 20, PX0 - 20], [30, Y_MOVE + 70], color="#d6d6d6", lw=2.0, ls=(0, (6, 5)), zorder=1)
    if rag_on:
        rbox(c, PX0, 30, PX1 - PX0, Y_MOVE + 45, ec=tint(OCHRE, 0.6), fc=tint(OCHRE, 0.07), lw=2.4, r=22, z=0)
        tcol = INK if (rag_hot or f == 8) else "#8a8a8a"
        txt(c, XR, Y_NAME, "RAG", fs=28, color=INK, fam=BF if rag_hot else "cmr10")
        icon(c, "rag", XR, tcol, RAG["change"])
        txt(c, XR, Y_TOP + 20, "beside the ladder", fs=25, color=tcol, fam=BF)
        txt(c, XR, (Y_BASE + Y_TOP) / 2 + 55, "adds knowledge to\nthe context; not a step\nup in accuracy for\n"
            "classification", fs=22, color=tcol, linespacing=1.3)
        for y, key in ((Y_LAB, "labels"), (Y_CMP, "compute"), (Y_MOVE, "when")):
            txt(c, XR, y, RAG[key], fs=22, linespacing=1.25, color=tcol)
    else:
        txt(c, XR, Y_NAME, "RAG", fs=28, color="#d0d0d0")

    if f == 8:                                                        # climb in order, only when measured
        for k in range(5):                                            # between the input boxes
            arr(c, (XC[k] + 157, Y_IN + 72), (XC[k + 1] - 157, Y_IN + 72), color=INK, lw=3.4, head=24, z=6)
        txt(c, (XC[0] + XC[-1]) / 2, Y_MOVE + 125, "measure the rung you are on; climb only when it falls short",
            fs=27, color=INK, fam=BF)

    progress(c, f - 1, STEPS, CW, CH, w=390, fs=21, y=CH - 105)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(1, 9)), 2400, hold=5000)
