"""d2-s5-generation-loop: a second view of "Generating a new sequence / Feed each prediction back".
One RNN is given "the court" and writes the rest: at each step it outputs p_t over a toy vocabulary (the 8 words of
d2_s6_common.VOCAB plus <eos>), the most probable word is picked (greedy) and fed back as the next input.
The <eos> bar grows (0.04, 0.07, 0.10, 0.71) until it wins and generation stops.
  -1  p_2 after "the court": overturned 0.46
  -2  overturned fed back; p_3: the 0.62
  -3  the fed back; p_4: ban 0.48
  -4  ban fed back; p_5: <eos> 0.71, stop
The probabilities are hand-specified (an illustration, not a trained model); each row sums to exactly 1 (asserted).
d2-s5-generation-loop.gif plays them; d2-s5-generation-loop.png = frame 4.
Style of d2-s5-read-then-write / d2-s5-seq2seq-run: states grey strips, W_xh arrows blue, W_hh terracotta, output
arrows ochre, fed-back words grey diagonals; in the distribution box the picked word's bar is dark."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle, FancyBboxPatch
from d2_s6_common import Canvas, OUT, INK, MUTED, DARK, W, arr, snap, write_gif, BLUE, TERRA, OCHRE, VOCAB

NAME = "d2-s5-generation-loop"
ENTRIES = VOCAB + ["<eos>"]
P = {  # step t -> probabilities in ENTRIES order: the court overturned ban minister resigned river bank <eos>
    2: [0.08, 0.04, 0.46, 0.06, 0.05, 0.18, 0.04, 0.05, 0.04],
    3: [0.62, 0.05, 0.02, 0.10, 0.06, 0.02, 0.03, 0.03, 0.07],
    4: [0.03, 0.14, 0.02, 0.48, 0.12, 0.02, 0.04, 0.05, 0.10],
    5: [0.07, 0.03, 0.04, 0.02, 0.04, 0.03, 0.03, 0.03, 0.71],
}
for t, p in P.items():
    assert abs(sum(p) - 1) < 1e-9, (t, sum(p))
PICK = {t: ENTRIES[int(np.argmax(p))] for t, p in P.items()}
INPUTS = ["the", "court"] + [PICK[t] for t in (2, 3, 4)]          # what step t reads
assert PICK == {2: "overturned", 3: "the", 4: "ban", 5: "<eos>"}

CW, CH = 2480, 900
X0, DX = 250, 272                       # chain: x of step 1, spacing
Y_OUT, Y_S, Y_IN = 170, 440, 720
SW, SH = 150, 40                        # state strip
BX0, BY0, BX1, BY1 = 1540, 40, 2450, 860
rng = np.random.default_rng(7)
SHADES = rng.uniform(0.3, 0.85, (5, 4))


def tok(w, bf=False):
    if w == "<eos>":
        return r"$\langle\mathbf{eos}\rangle$" if bf else r"$\langle\mathrm{eos}\rangle$"
    return W(w, bf=bf)


def xs(t):
    return X0 + (t - 1) * DX


def chain(c, cur):
    """Steps 1..cur drawn; step cur is the current one."""
    for t in range(1, cur + 1):
        x = xs(t)
        on = t == cur
        for j in range(4):
            g = SHADES[t - 1, j]
            c.ax.add_patch(Rectangle((x - SW / 2 + j * SW / 4, Y_S - SH / 2), SW / 4, SH, fc=(g, g, g), ec="#8a8a8a",
                                     lw=1.2, zorder=3))
        c.ax.add_patch(Rectangle((x - SW / 2, Y_S - SH / 2), SW, SH, fc="none", ec=INK if on else "#8a8a8a",
                                 lw=4.4 if on else 1.6, zorder=4))
        c.text(x - SW / 2 + 4, Y_S - SH / 2 - 34, rf"$h_{t}$", fs=28, ha="left")
        # input
        arr(c, (x, Y_IN - 36), (x, Y_S + SH / 2 + 8), color=BLUE, lw=4.0, head=24)
        c.text(x, Y_IN, tok(INPUTS[t - 1]), fs=32)
        # recurrence
        xp = x - DX
        arr(c, (xp + SW / 2 + 4 if t > 1 else 20, Y_S), (x - SW / 2 - 6, Y_S), color=TERRA, lw=4.0,
            head=24)
        # output (from step 2 on)
        if t >= 2:
            arr(c, (x, Y_S - SH / 2 - 8), (x, Y_OUT + 36), color=OCHRE, lw=4.0, head=24)
            c.text(x, Y_OUT, tok(PICK[t], bf=on), fs=32 if not on else 34)
            if t < cur:                                   # fed back as the next input
                arr(c, (x + 30, Y_OUT + 32), (xs(t + 1) - 30, Y_IN - 40), color="#8a8a8a", lw=3.0, head=22)
    c.text(10, Y_S + 50, r"$h_0 = 0$", fs=26, color=MUTED, ha="left")
    c.text((xs(1) + xs(2)) / 2, Y_IN + 80, W("given"), fs=27, color=MUTED)
    if cur >= 3:
        c.text((xs(3) + xs(cur)) / 2, Y_IN + 80, W("fed back"), fs=27, color=MUTED)


def dist(c, t):
    c.ax.add_patch(FancyBboxPatch((BX0, BY0), BX1 - BX0, BY1 - BY0, boxstyle="round,pad=0,rounding_size=22",
                                  fc="white", ec="#8a8a8a", lw=3, zorder=1))
    c.text((BX0 + BX1) / 2, BY0 + 58, rf"$p_{t}$" + W(" over the vocabulary"), fs=30)
    p = P[t]
    win = int(np.argmax(p))
    xl, y0, dy, L = BX0 + 325, BY0 + 140, 76, 430
    for i, (w, v) in enumerate(zip(ENTRIES, p)):
        y = y0 + i * dy
        eos = w == "<eos>"
        c.text(xl - 22, y, tok(w, bf=eos), fs=28, ha="right", color=INK if (i == win or eos) else DARK)
        c.ax.add_patch(Rectangle((xl, y - 22), max(v * L, 3), 44, fc="#3a3a3a" if i == win else "#cfcfcf",
                                 ec="none", zorder=3))
        c.text(xl + max(v * L, 3) + 14, y, rf"${v:.2f}$", fs=26, ha="left", color=INK if i == win else DARK)
    if PICK[t] == "<eos>":
        c.text(BX1 - 40, y0 + 8 * dy, W("stop", bf=True), fs=30, ha="right")
    # tail: from the current output word to the box
    c.ax.plot([xs(t) + 110, BX0 - 6], [Y_OUT, Y_OUT], color="#b0b0b0", lw=2.4, ls=(0, (5, 4)), zorder=0)


def draw(k):
    t = k + 1
    c = Canvas(CW, CH)
    chain(c, t)
    dist(c, t)
    return c


if __name__ == "__main__":
    frames = [snap(draw(k), f"{NAME}-{k}") for k in (1, 2, 3, 4)]
    draw(4).save(NAME, OUT)
    write_gif(frames, [2600, 2600, 2600, 4500], f"{NAME}.gif")
    print(NAME, PICK, "eos", [P[t][-1] for t in P])
