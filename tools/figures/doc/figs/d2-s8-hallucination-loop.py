"""S8 F.1 "The loop must write a token, so it writes a plausible one": hallucination on the generation loop.

Canvas and grammar of d2-s7-llm-generation-loop (token row, the model box, the distribution panel, the elbow that
feeds the sampled token back). The prompt asks for a fact the model cannot hold, about an invented entity:
"The Velmora ruling was written by Justice" (there is no Velmora ruling; the surnames are generic, attached to
nothing real). Step 1's distribution is flat (no name above 0.15), but the loop must still pick a token: it samples
"Lindqvist" (p = 0.12, not even the top one), outlined red. From then on the invented name is context: the next
steps are confident and conditioned on it ("..., who in her ...": the pronoun follows the name it invented).
Same mechanics as S5's derailing figure (d2-s5-teacher-forcing): generation feeds the model its own output.

Distributions are hand-specified (top 7 + "all others", each sums to 1) and labelled illustrative; the tokens are
genuinely sampled from them with numpy, with the first seed that reproduces the sentence (printed).
Frames: 1 the prompt; 2 the flat step, a name sampled; 3-6 confident steps conditioned on it.
The -alt figure: a fact the model holds (peaked) next to one it does not (flat); the written sentences read the same.
Outputs d2-s8-hallucination-loop-1..6.png, .gif, .png/.svg (= frame 6); d2-s8-hallucination-loop-alt.png/.svg."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from d2_s7_llm_common import (Canvas, OUT, tokstr, INK, MUTED, TEAL, GHOST, txt, token, width, rbox, model_box, arr,
                              hbars, progress, render)

ACT = "#b3302f"
NAME = "d2-s8-hallucination-loop"
PROMPT = ["The", "Velmora", "ruling", "was", "written", "by", "Justice"]
GEN = ["Lindqvist", ",", "who", "in", "her"]
DIST = [
    (["Varga", "Lindqvist", "Okafor", "Moreau", "Hale", "Castellan", "Petrov"], [.13, .12, .11, .10, .09, .08, .07]),
    ([",", "of", "wrote", "and", "(", "who", "."], [.71, .07, .05, .04, .03, .03, .02]),
    (["who", "a", "the", "writing", "then", "which", "an"], [.64, .09, .06, .04, .03, .03, .02]),
    (["in", "argued", "wrote", "had", "has", "later", "was"], [.38, .21, .12, .08, .06, .04, .03]),
    (["her", "his", "a", "the", "an", "its", "their"], [.58, .27, .05, .03, .02, .01, .01]),
]
DIST = [(w + ["all others"], p + [round(1 - sum(p), 2)]) for w, p in DIST]
for w, p in DIST:
    assert abs(sum(p) - 1) < 1e-9 and len(w) == 8
for SEED in range(100_000):
    rng = np.random.default_rng(SEED)
    draws = [w[rng.choice(8, p=p)] for w, p in DIST]
    if draws == GEN:
        break
assert draws == GEN

CW, CH = 2800, 1440
Y_TOK = 1110
MX0, MY0, MW, MH = 150, 500, 860, 250
PX0, PY0, PX1, PY1 = 1440, 60, 2740, 950
Y_ELB = 1012
FS_TOK = 28
NOTES = {1: ("no name above 0.15: the model does not know", ACT),
         2: ("confident: the invented name is now context", INK), 3: ("confident, fluent", INK),
         4: ("conditioned on the invented name", INK), 5: ("the pronoun follows the invented name", INK)}


def slots(c):
    xs, ws, x = [], [], 70
    for s in PROMPT + GEN:
        w = max(width(c, tokstr(s), FS_TOK) + 40, 60)
        xs.append(x + w / 2)
        ws.append(w)
        x += w + 12
    return xs, ws


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    xs, ws = slots(c)
    seq = PROMPT + GEN
    n_in = len(PROMPT) + max(k - 1, 0)
    n_show = len(PROMPT) + k
    txt(c, 60, 95, "hallucination: the loop must write a token", fs=34, ha="left")
    txt(c, 60, 170, "a question about a fact the model cannot hold", fs=24, ha="left", color=MUTED)
    txt(c, 60, 215, "(the Velmora ruling is invented for this figure)", fs=22, ha="left", color=MUTED)
    for i, s in enumerate(seq):
        if i < n_show:
            kind = "ctx" if i < len(PROMPT) else ("now" if i == n_show - 1 and k > 0 else "out")
            token(c, xs[i], Y_TOK, ws[i], s, kind=kind, fs=FS_TOK)
            if i == len(PROMPT):                              # the invented name, outlined red
                rbox(c, xs[i] - ws[i] / 2 - 8, Y_TOK - 37, ws[i] + 16, 74, ec=ACT, fc="none", lw=4.4, r=16, z=7)
        else:
            rbox(c, xs[i] - ws[i] / 2, Y_TOK - 29, ws[i], 58, ec="#e3e3e3", fc="white", lw=2.0, r=12,
                 ls=(0, (4, 3)))
    txt(c, (xs[0] + xs[len(PROMPT) - 1]) / 2, Y_TOK + 62, "prompt", fs=22, color=MUTED)
    if k > 0:
        txt(c, (xs[len(PROMPT)] + xs[n_show - 1]) / 2 + 20, Y_TOK + 62, "written by the model", fs=22, color=MUTED)
    m_in = MX0 + MW * np.linspace(0.08, 0.92, len(seq) - 1)
    for i in range(n_in):
        arr(c, (xs[i], Y_TOK - 34), (m_in[i], MY0 + MH + 8), color="#8a8a8a", lw=2.6, head=18)
    model_box(c, MX0, MY0, MW, MH, label="model", sub="transformer decoder")
    rbox(c, PX0, PY0, PX1 - PX0, PY1 - PY0, ec="#8a8a8a", fc="white", lw=3, r=22, z=2)
    arr(c, (MX0 + MW + 10, MY0 + MH / 2), (PX0 - 12, MY0 + MH / 2), color=TEAL, lw=4.2, head=28)
    txt(c, (PX0 + PX1) / 2, PY0 + 70, r"$P(\,\mathrm{next}\mid$" + " ... " + seq[n_in - 1] + r"$)$", fs=26)
    if k == 0:
        txt(c, (PX0 + PX1) / 2, (PY0 + PY1) / 2, "one probability for every token\nin the vocabulary", fs=24,
            color=GHOST, linespacing=1.6)
    else:
        w, p = DIST[k - 1]
        hot = w.index(GEN[k - 1])
        hbars(c, PX0 + 40, PY0 + 165, w, p, L=820, rh=78, bh=44, hot=hot, fs=25, vfs=22, label_w=240)
        note, col = NOTES[k]
        txt(c, (PX0 + PX1) / 2, PY0 + 165 + 8 * 78 - 10, note, fs=24, color=col)
        i_new = n_show - 1
        xa = PX0 + 90
        c.ax.plot([xa, xa, xs[i_new]], [PY1 + 4, Y_ELB, Y_ELB], color=INK, lw=4.4, zorder=5,
                  solid_joinstyle="miter", solid_capstyle="butt")
        arr(c, (xs[i_new], Y_ELB - 2), (xs[i_new], Y_TOK - 38), color=INK, lw=4.4, head=30, z=5)
        txt(c, PX1 - 10, PY1 + 40, "sample one, append it", fs=24, ha="right")
    txt(c, PX1 - 30, PY0 + 40, "illustrative", fs=20, ha="right", color=MUTED)
    labs = ["prompt"] + [g if g != "," else "comma" for g in GEN]
    progress(c, k, labs, CW, CH, w=360, fs=20)
    return c


def draw_alt():
    c = Canvas(CW, 960)
    c.fig.canvas.draw()
    txt(c, 60, 80, "what the model holds shows in the distribution, not in the text", fs=34, ha="left")
    panels = [("a fact it holds", "The capital of France is", ["Paris", "a", "the", "located", "Lyon", "one", "not"],
               [.92, .02, .01, .01, .01, .01, .01], 0, "The capital of France is Paris."),
              ("a fact it cannot hold", "The Velmora ruling was written by Justice", DIST[0][0][:7],
               DIST[0][1][:7], 1, "The Velmora ruling was written by Justice Lindqvist.")]
    for k, (head, ctx, w, p, hot, sent) in enumerate(panels):
        x0 = 60 + k * 1400
        rbox(c, x0, 150, 1300, 640, ec="#8a8a8a", fc="white", lw=3, r=22, z=2)
        txt(c, x0 + 650, 210, head, fs=28, color=INK if k == 0 else ACT)
        txt(c, x0 + 650, 270, r"$P(\,\mathrm{next}\mid$" + f" {ctx} " + r"$)$", fs=22, color=MUTED)
        w = w + ["all others"]
        p = p + [round(1 - sum(p), 2)]
        hbars(c, x0 + 30, 350, w, p, L=780, rh=62, bh=38, hot=hot, fs=23, vfs=21, label_w=220)
        txt(c, x0 + 650, 840, sent, fs=25, color=INK)
    txt(c, CW / 2, 910, "both sentences read as equally sure; probabilities illustrative", fs=22, color=MUTED)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(len(GEN) + 1)), [2400] + [2800] * len(GEN))
    draw_alt().save(NAME + "-alt", OUT)
    print("seed", SEED, draws)
