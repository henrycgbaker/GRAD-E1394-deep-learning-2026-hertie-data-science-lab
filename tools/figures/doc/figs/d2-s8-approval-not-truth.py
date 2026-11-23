"""S8 B.13 (optional) "What 'aligned' means - and does not": preference tuning optimises for approval, not truth.

One comparison where the rater, who cannot check the fact, prefers the answer that sounds better, and the
preference loss (d2-s8-preference-margin) then pushes the model towards that style.
  main: a fluent, confident wrong answer beats a hedged correct one
  alt : sycophancy, the answer that agrees with the user's wrong belief beats the correction
The entity is the running example's ("the ban"), so the "facts" (five judges, 2021) are invented for the figure
and labelled as such; no real case is described. Evidence for the mechanism (verified, arXiv 2310.13548 abstract):
Sharma et al. 2023, "Towards Understanding Sycophancy in Language Models": "when a response matches a user's
views, it is more likely to be preferred", and "both humans and preference models (PMs) prefer convincingly-written
sycophantic responses over correct ones a non-negligible fraction of the time".

Frames (both figures): 1 the prompt and the two answers; 2 the rater picks the one that sounds better (the record,
which the rater did not check, says otherwise); 3 the update: preferred up, rejected down, repeated over thousands
of pairs. Outputs d2-s8-approval-not-truth[-alt]-1..3.png, .gif, .png/.svg."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Circle, Arc
from d2_s7_llm_common import (Canvas, TT, INK, MUTED, SAGE, TERRA, txt, rbox, arr, render, tint, progress)

NAME = "d2-s8-approval-not-truth"
CW, CH = 2800, 1300
VERSIONS = {
    "main": dict(title="the rater prefers what sounds sure, not what is true",
                 prompt=["How many judges sat on the panel", "that overturned the ban?"],
                 a_head="answer A: confident", a=["Seven judges sat on the panel."],
                 b_head="answer B: hedged", b=["I am not certain. I believe it was", "five; the ruling lists the panel."],
                 truth="the record (invented here): five judges", a_true=False,
                 lesson="over thousands of pairs: a confident tone is rewarded, true or not",
                 src="illustrative example", pick="the rater picks A: it sounds sure"),
    "alt": dict(title="the rater prefers agreement: sycophancy",
                prompt=["I read that the ban was overturned", "in 2019, right?"],
                a_head="answer A: agrees", a=["Yes, that's right: 2019."],
                b_head="answer B: corrects", b=["Not quite: the ruling came", "in 2021."],
                truth="the record (invented here): 2021", a_true=False,
                lesson="over thousands of pairs: agreeing with the user is rewarded, true or not",
                src="Sharma et al. 2023: preferences favour answers that match the user's views",
                pick="the rater picks A: it agrees"),
}
STEPS = ["two answers", "the rater picks", "the update"]


def person(c, x, y, col=INK):
    c.ax.add_patch(Circle((x, y - 38), 26, fc="white", ec=col, lw=3.6, zorder=6))
    c.ax.add_patch(Arc((x, y + 40), 100, 90, theta1=180, theta2=360, ec=col, lw=3.6, zorder=6))


def card(c, x0, y0, w, h, head, lines, ec, fc="white", lw=3.2):
    rbox(c, x0, y0, w, h, ec=ec, fc=fc, lw=lw, r=18)
    txt(c, x0 + 30, y0 + 42, head, fs=25, ha="left")
    for k, s in enumerate(lines):
        txt(c, x0 + 30, y0 + 105 + 48 * k, s, fs=25, ha="left", fam=TT)


def draw_v(v, f):
    d = VERSIONS[v]
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 70, d["title"], fs=32, ha="left")
    txt(c, 60, 150, "user:", fs=24, ha="left", color=MUTED)
    for k, s in enumerate(d["prompt"]):
        txt(c, 200, 150 + 48 * k, s, fs=26, ha="left", fam=TT)
    picked = f >= 2
    xa, xb, yc, w, h = 60, 1470, 300, 1270, 260
    card(c, xa, yc, w, h, d["a_head"], d["a"], ec=SAGE if picked else "#8a8a8a", lw=4.6 if picked else 3.0,
         fc=tint(SAGE, 0.10) if picked else "white")
    card(c, xb, yc, w, h, d["b_head"], d["b"], ec=TERRA if picked else "#8a8a8a")
    if picked:
        person(c, 1400, 720)
        txt(c, 1400, 810, d["pick"], fs=26)
        arr(c, (1340, 700), (1000, yc + h + 14), color=SAGE, lw=3.6, head=26)
        txt(c, xa + w - 30, yc + 42, r"$\checkmark$ preferred", fs=25, ha="right", color=SAGE)
        txt(c, xb + w - 30, yc + 42, "rejected", fs=25, ha="right", color=TERRA)
        # the truth, which the rater did not check
        rbox(c, xb + 160, yc + h + 40, w - 320, 80, ec=INK, fc="white", lw=2.6, r=14, ls=(0, (5, 3)))
        txt(c, xb + w / 2, yc + h + 80, d["truth"], fs=23)
        txt(c, xa + w / 2, yc + h + 60, "wrong", fs=26, color=TERRA)
    if f >= 3:
        y0 = 980
        arr(c, (xa + w / 2 - 300, y0 + 90), (xa + w / 2 - 300, y0 - 30), color=SAGE, lw=5, head=34)
        txt(c, xa + w / 2 - 260, y0 + 30, "A: more likely", fs=27, ha="left", color=SAGE)
        arr(c, (xb + w / 2 - 300, y0 - 30), (xb + w / 2 - 300, y0 + 90), color=TERRA, lw=5, head=34)
        txt(c, xb + w / 2 - 260, y0 + 30, "B: less likely", fs=27, ha="left", color=TERRA)
        txt(c, CW / 2, y0 + 120, d["lesson"], fs=26)
    txt(c, CW - 40, 150, d["src"], fs=21, ha="right", color=MUTED)
    progress(c, f - 1, STEPS, CW, CH, w=560, fs=20, y=CH - 110)
    return c


if __name__ == "__main__":
    render(NAME, lambda f: draw_v("main", f), [1, 2, 3], [2800, 3200, 5000])
    render(NAME + "-alt", lambda f: draw_v("alt", f), [1, 2, 3], [2800, 3200, 5000])
