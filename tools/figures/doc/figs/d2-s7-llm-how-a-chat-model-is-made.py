"""S7 LLMs: how a chat model is made, three stages on one canvas, built one stage per frame.

Each column: the data (a tiny real-looking example), the loss in words, the order of magnitude of the data,
the model it produces (the transformer as one box, as in d2-s7-llm-generation-loop), and what that model
writes when given the same prompt. Each stage starts from the model the previous stage produced.

Orders of magnitude (from the session text): pretraining on trillions of tokens (~10^13; e.g. Llama 3:
15T tokens), most of the compute (DeepSeek-V3: 96%, pretraining GPU hours in its Table 1); SFT on thousands to
millions of written (prompt, response) pairs;
preference tuning on 10^4-10^6 comparisons. The three responses are illustrative, not model outputs, and are
labelled so on the figure. The shared prompt ("Is the 2021 coalition agreement binding?") is chosen so each stage
visibly changes behaviour: the base model continues the text as if it were a forum page, the instruction model
answers tersely and too confidently, the chat model answers helpfully, says what it is unsure of and declines
to invent a citation.

Outputs: d2-s7-llm-how-a-chat-model-is-made-1.png ... -3.png, .gif, and the static .png/.svg (= last)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_s7_llm_common import (Canvas, INK, MUTED, OCHRE, TEAL, BLUE, GHOST, RM, TT, BF, txt, rbox,
                              model_box, arr, progress, render, tint)

NAME = "d2-s7-llm-how-a-chat-model-is-made"
CW, CH = 2900, 1650
COLW, GAP = 900, 50
X0 = [(CW - 3 * COLW - 2 * GAP) / 2 + k * (COLW + GAP) for k in range(3)]
Y_HEAD = 68
DATA_Y0, DATA_H = 125, 405
Y_LOSS, Y_SCALE, LH_SCALE = 574, 624, 46
MOD_Y0, MOD_H = 718, 182
RESP_Y0, RESP_H = 965, 490
FS_TT = 20
LH = 50                     # typewriter line height
PROMPT = [("Is the 2021 coalition agreement binding?", "#8a8a8a")]

STAGES = [
    dict(head="1  pretraining", data="raw text from the web, books, code",
         lines=[("... the Bundestag passed the", INK), ("budget on Friday by 389 votes", INK),
                ("to 280. The opposition said the", INK), ("cuts to rail funding would hit", INK),
                ("rural commuters hardest. In a", INK), ("statement, the minister ...", INK)],
         score=[0, 1, 2, 3, 4, 5],
         loss="loss: predict every next token",
         scale=r"$\sim\!10^{13}$ tokens  $\cdot$  most of the compute", scale2="(DeepSeek-V3: 96%)",
         model="base model", sub="continues text",
         resp=[("Is it binding on the Greens too?", INK), ("Posted by kai_88  |  14 replies", INK),
               ("Re: Is the 2021 coalition agr...", INK), ("> asking for my thesis, anyone?", INK)],
         verdict="continues the page, never answers"),
    dict(head="2  supervised fine-tuning", data="(prompt, response) pairs written by people",
         lines=[("user: Summarise in one line:", MUTED), ("The Bundestag passed the budget", MUTED),
                ("on Friday by 389 votes to 280.", MUTED), ("", MUTED),
                ("assistant: The budget passed,", INK), ("389 votes to 280.", INK)],
         score=[4, 5],
         loss="same loss, on the response tokens only",
         scale=r"$10^{4}$ to $10^{6}$ written pairs",
         model="instruction model", sub="follows instructions",
         resp=[("Yes. It is legally binding.", INK)],
         verdict="answers: short, and too sure"),
    dict(head="3  preference tuning", data="two answers, a person picks the better",
         lines=[("user: Why did the vote matter?", MUTED), ("", MUTED),
                ("A: It passed the budget", INK), ("   despite rail cuts.", INK),
                ("B: Great question!", INK), ("   Budgets matter!", INK)],
         score=[],
         loss=r"raise $P$(A), lower $P$(B), stay close to model 2",
         scale=r"$10^{4}$ to $10^{6}$ comparisons  $\cdot$  RLHF or DPO",
         model="chat model", sub="aligned assistant",
         resp=[("Mostly not in law: coalition", INK), ("agreements are usually treated", INK),
               ("as political commitments. I'm not", INK), ("sure of every clause, and I won't", INK),
               ("invent a ruling to cite.", INK)],
         verdict="helpful, and says what it is unsure of"),
]


def lines(c, x, y, rows, fs=FS_TT, fam=TT, lh=LH):
    for i, (s, col) in enumerate(rows):
        if s:
            txt(c, x, y + i * lh, s, fs=fs, color=col, ha="left", va="center", fam=fam)


def column(c, k, on):
    st = STAGES[k]
    x0 = X0[k]
    xc = x0 + COLW / 2
    if not on:                                          # future stage: placeholders only, same pixels
        txt(c, xc, Y_HEAD, st["head"], fs=32, color=GHOST)
        rbox(c, x0, DATA_Y0, COLW, DATA_H, ec="#e3e3e3", lw=2.2, ls=(0, (5, 4)))
        rbox(c, x0 + 90, MOD_Y0, COLW - 180, MOD_H, ec="#e3e3e3", lw=2.2, ls=(0, (5, 4)), r=22)
        rbox(c, x0, RESP_Y0, COLW, RESP_H, ec="#e3e3e3", lw=2.2, ls=(0, (5, 4)))
        return
    txt(c, xc, Y_HEAD, st["head"], fs=32, fam=BF if on == "now" else RM)
    # data card
    rbox(c, x0, DATA_Y0, COLW, DATA_H, ec="#8a8a8a", lw=3)
    txt(c, x0 + 30, DATA_Y0 + 42, st["data"], fs=20, ha="left", color=MUTED)
    ly0 = DATA_Y0 + 110
    for i in st["score"]:                               # tokens that carry loss: ochre underlay
        if st["lines"][i][0]:
            c.ax.add_patch(__import__("matplotlib").patches.Rectangle(
                (x0 + 22, ly0 + i * LH - LH / 2 + 2), COLW - 44, LH - 4, fc=tint(OCHRE, 0.22), ec="none", zorder=3.5))
    lines(c, x0 + 32, ly0, st["lines"])
    if k == 2:                                          # the preference: A chosen, B rejected
        ya, yb = ly0 + 2.5 * LH, ly0 + 4.5 * LH
        la, lb = ya + LH / 2, yb + LH / 2
        c.ax.add_patch(__import__("matplotlib").patches.Rectangle(
            (x0 + 22, yb - LH + 2), COLW - 44, 2 * LH - 4, fc="#f1f1f1", ec="none", zorder=3.5))
        c.ax.add_patch(__import__("matplotlib").patches.Rectangle(
            (x0 + 22, ya - LH + 2), COLW - 44, 2 * LH - 4, fc=tint(OCHRE, 0.22), ec="none", zorder=3.5))
        txt(c, x0 + COLW - 36, la, r"preferred: $P$ up", fs=19, ha="right", color=INK, fam=BF)
        txt(c, x0 + COLW - 36, lb, r"rejected: $P$ down", fs=19, ha="right", color=MUTED)
    # loss and scale
    txt(c, xc, Y_LOSS, st["loss"], fs=22)
    txt(c, xc, Y_SCALE, st["scale"], fs=21, color=MUTED)
    if "scale2" in st:
        txt(c, xc, Y_SCALE + LH_SCALE, st["scale2"], fs=21, color=MUTED)
    # the model this stage produces
    model_box(c, x0 + 90, MOD_Y0, COLW - 180, MOD_H, label=st["model"], sub=st["sub"], fs=30)
    if k > 0:                                           # each stage starts from the previous model
        arr(c, (X0[k - 1] + COLW - 90 + 8, MOD_Y0 + MOD_H / 2), (x0 + 90 - 10, MOD_Y0 + MOD_H / 2),
            color=TEAL, lw=4.2, head=28)
    # what it writes for the shared prompt
    arr(c, (xc, MOD_Y0 + MOD_H + 6), (xc, RESP_Y0 - 8), color="#8a8a8a", lw=3.2, head=22)
    rbox(c, x0, RESP_Y0, COLW, RESP_H, ec=OCHRE, fc=tint(OCHRE, 0.10), lw=3.2)
    txt(c, x0 + 30, RESP_Y0 + 38, "same prompt, what it writes", fs=19, ha="left", color=MUTED)
    txt(c, x0 + COLW - 30, RESP_Y0 + 38, "illustrative", fs=19, ha="right", color=MUTED, fam=BF)
    lines(c, x0 + 32, RESP_Y0 + 100, PROMPT, fs=FS_TT - 1, lh=LH - 4)
    lines(c, x0 + 32, RESP_Y0 + 100 + len(PROMPT) * (LH - 4) + 10, st["resp"], fs=FS_TT - 1, lh=LH - 4)
    txt(c, xc, RESP_Y0 + RESP_H - 38, st["verdict"], fs=22, color=INK)


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    for j in range(3):
        column(c, j, False if j > k else ("now" if j == k else True))
    c.ax.add_patch(__import__("matplotlib").patches.Rectangle((60, CH - 100), 46, 32, fc=tint(OCHRE, 0.22),
                                                              ec="none", zorder=3))
    txt(c, 122, CH - 84, "what the loss scores", fs=20, ha="left", color=MUTED)
    progress(c, k, ["pretraining", "supervised fine-tuning", "preference tuning"], CW, CH, w=520)
    return c


if __name__ == "__main__":
    render(NAME, draw, [0, 1, 2], [3200, 3200, 3200])
