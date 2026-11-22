"""S7 LLMs: how an LLM writes. Prompt tokens in -> the model -> a distribution over the vocabulary ->
one token sampled -> appended to the input -> repeat until <eos>.

Prompt "the court"; the model writes "overturned the ban ." then <eos> (the Day 2 running sentence).
Each step's distribution is the top 7 tokens plus "all others" (rows sum to 1, hand-specified like
d2-s5-seq2seq-run: an untrained toy model would not write English). The tokens are genuinely sampled
from those distributions with numpy (seed chosen once so the draws give the running sentence; the seed is
printed). Frame 1: the prompt; frames 2-6: one generation step each.

Outputs: d2-s7-llm-generation-loop-1.png ... -6.png, .gif, and the static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s7_llm_common import (Canvas, tokstr, INK, MUTED, OCHRE, TEAL, DARK, GHOST, txt, token, width, rbox,
                              model_box, arr, hbars, progress, render, tint)

NAME = "d2-s7-llm-generation-loop"
PROMPT = ["the", "court"]
GEN = ["overturned", "the", "ban", ".", "<eos>"]
# per step: (candidate tokens, probabilities); last entry is "all others"; each row sums to 1
DIST = [
    (["overturned", "ruled", "has", "said", "upheld", "rejected", "will"], [.31, .24, .12, .08, .07, .05, .04]),
    (["the", "a", "its", "an", "this", "his", "part"], [.58, .12, .08, .05, .03, .03, .02]),
    (["ban", "decision", "ruling", "law", "verdict", "conviction", "order"], [.41, .17, .12, .09, .06, .05, .03]),
    ([".", "on", ",", "in", "and", "imposed", "because"], [.46, .22, .09, .07, .05, .03, .02]),
    (["<eos>", "The", "It", "In", "This", "A", "But"], [.62, .14, .06, .04, .03, .02, .02]),
]
DIST = [(w + ["all others"], p + [round(1 - sum(p), 2)]) for w, p in DIST]
for w, p in DIST:
    assert abs(sum(p) - 1) < 1e-9 and len(w) == 8

# sample for real: find the first seed whose draws reproduce the running sentence
for SEED in range(10_000):
    rng = np.random.default_rng(SEED)
    draws = [w[rng.choice(8, p=p)] for w, p in DIST]
    if draws == GEN:
        break
assert draws == GEN

CW, CH = 2800, 1440
Y_TOK = 1110
MX0, MY0, MW, MH = 150, 500, 860, 250               # model box
PX0, PY0, PX1, PY1 = 1440, 60, 2740, 950             # distribution panel
Y_ELB = 1012                                         # the feedback elbow runs along this line
FS_TOK = 30


def slots(c):
    """Fixed x positions and widths for all 7 tokens (computed once, identical in every frame)."""
    xs, ws, x = [], [], 90
    for s in PROMPT + GEN:
        w = max(width(c, tokstr(s), FS_TOK) + 44, 90)
        xs.append(x + w / 2)
        ws.append(w)
        x += w + 16
    return xs, ws


def draw(k):
    """k = number of generated tokens shown (0 = the prompt alone)."""
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    xs, ws = slots(c)
    seq = PROMPT + GEN
    n_in = len(PROMPT) + max(k - 1, 0)                 # tokens that were the input for this step
    n_show = len(PROMPT) + k

    # heading
    txt(c, 60, 95, "how an LLM writes", fs=34, ha="left")
    txt(c, 60, 175, r"$x_{t+1} \sim P(\,\cdot \mid x_1, \ldots, x_t)$", fs=30, ha="left")
    txt(c, 60, 250, "append it, run again, stop at " + r"$\langle\mathrm{eos}\rangle$", fs=24, ha="left",
        color=MUTED)

    # token row
    for i, s in enumerate(seq):
        if i < n_show:
            kind = "ctx" if i < len(PROMPT) else ("now" if i == n_show - 1 and k > 0 else "out")
            token(c, xs[i], Y_TOK, ws[i], s, kind=kind, fs=FS_TOK)
        else:
            rbox(c, xs[i] - ws[i] / 2, Y_TOK - 29, ws[i], 58, ec="#e3e3e3", fc="white", lw=2.0, r=12,
                 ls=(0, (4, 3)))
    xp = (xs[0] + xs[1]) / 2
    txt(c, xp, Y_TOK + 62, "prompt", fs=21, color=MUTED)
    if k > 0:
        xg0, xg1 = xs[2] - ws[2] / 2, xs[n_show - 1] + ws[n_show - 1] / 2
        txt(c, (xg0 + xg1) / 2, Y_TOK + 62, "written by the model", fs=21, color=MUTED)

    # inputs into the model
    m_in = MX0 + MW * np.linspace(0.14, 0.86, 7)
    for i in range(n_in):
        arr(c, (xs[i], Y_TOK - 34), (m_in[i], MY0 + MH + 8), color="#8a8a8a", lw=2.8, head=20)
    model_box(c, MX0, MY0, MW, MH, label="model", sub="transformer decoder")
    txt(c, MX0 + MW / 2, MY0 - 40, "one forward pass per step", fs=21, color=MUTED)

    # distribution panel
    rbox(c, PX0, PY0, PX1 - PX0, PY1 - PY0, ec="#8a8a8a", fc="white", lw=3, r=22, z=2)
    arr(c, (MX0 + MW + 10, MY0 + MH / 2), (PX0 - 12, MY0 + MH / 2), color=TEAL, lw=4.2, head=28)
    txt(c, (MX0 + MW + PX0) / 2, MY0 + MH / 2 - 40, "softmax", fs=21, color=MUTED)
    ctx = " ".join(seq[:n_in])
    txt(c, (PX0 + PX1) / 2, PY0 + 70, r"$P(\,\mathrm{next}\mid$" + f" {ctx} " + r"$)$", fs=25)
    if k == 0:
        txt(c, (PX0 + PX1) / 2, (PY0 + PY1) / 2, "one probability for every token\nin the vocabulary",
            fs=24, color=GHOST, linespacing=1.6)
    else:
        w, p = DIST[k - 1]
        hot = w.index(GEN[k - 1])
        hbars(c, PX0 + 40, PY0 + 165, w, p, L=820, rh=84, bh=46, hot=hot, fs=25, vfs=22, label_w=240)
        txt(c, (PX0 + PX1) / 2, PY0 + 165 + 8 * 84 - 6, "top 7 of a vocabulary of about 150,000 tokens",
            fs=20, color=MUTED)
        # the sampled token goes back to the end of the input: down from the panel, left, down into its slot
        i_new = n_show - 1
        xa = PX0 + 90
        c.ax.plot([xa, xa, xs[i_new]], [PY1 + 4, Y_ELB, Y_ELB], color=INK, lw=4.4, zorder=5,
                  solid_joinstyle="miter", solid_capstyle="butt")
        arr(c, (xs[i_new], Y_ELB - 2), (xs[i_new], Y_TOK - 36), color=INK, lw=4.4, head=30, z=5)
        msg = "sampled " + tokstr("<eos>") + ": stop" if k == len(GEN) else "sample one token, append it"
        txt(c, xa + 30, Y_ELB + 4, msg, fs=24, ha="left", va="center")

    labs = ["prompt"] + GEN[:-1] + ["<eos>: stop"]
    progress(c, k, labs, CW, CH, w=360)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(len(GEN) + 1)), [2200] + [2400] * len(GEN))
    print("seed", SEED, draws)
