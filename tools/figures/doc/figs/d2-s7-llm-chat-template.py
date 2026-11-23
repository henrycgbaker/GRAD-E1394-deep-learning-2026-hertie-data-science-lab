"""S7 LLMs: a conversation is one long token sequence.

Frames: (1) the chat app view: a system instruction, the user's message, an empty assistant turn;
(2) the same conversation as the one string the model receives, rendered by apply_chat_template in the
Llama 3 format: special tokens (blue chips, with their Llama 3 token ids) mark the roles, and the string
ends with an open assistant header; (3) the next-token view: the tail of that sequence goes into the model
(one box, as in d2-s7-llm-generation-loop) and out comes a distribution for the first answer token;
(4) "economy" is appended, the next most probable token is <|eot_id|>, the turn ends and the app shows it;
(5) the next turn: the user sends a second sentence, and the app sends the WHOLE conversation again as one string:
the earlier system, user and assistant turns (the answer "economy" now part of the input, ochre as a produced token)
are kept in the template, then the new user turn and a new open assistant header. The panels grow downwards; the
part that persists from frames 1-4 stays on the same pixels.

Special-token ids are those of the Llama 3 tokenizer: <|begin_of_text|> 128000, <|start_header_id|> 128006,
<|end_header_id|> 128007, <|eot_id|> 128009. The distributions are illustrative (hand-specified, rows sum
to 1). "About 30 tokens" counts the 9 special tokens, 3 role names, 3 "\\n\\n" tokens and the ~16 tokens of
the two messages (approximate: depends on the tokenizer).

Tight stills for slides (as d2-s7-llm-eval-design does): frames 1-2 draw only the two panels in the top of the
canvas, so they are also written cropped to that band (TIGHT, the panels plus a small margin; the progress bar and the
empty lower half dropped) as d2-s7-llm-chat-template-tight-1.png and -tight-2.png; the original frames are unchanged.

Outputs: d2-s7-llm-chat-template-1.png ... -5.png, .gif, and the static .png/.svg (= last frame);
d2-s7-llm-chat-template-tight-1.png, -tight-2.png."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from d2_s7_llm_common import (Canvas, OUT, INK, MUTED, OCHRE, TEAL, BLUE, GHOST, RM, TT, BF, DARK, EDGE_G, txt, rbox,
                              model_box, arr, hbars, progress, render, tint, width, token)

NAME = "d2-s7-llm-chat-template"
CW, CH = 2900, 1650
IDS = {"<|begin_of_text|>": 128000, "<|start_header_id|>": 128006, "<|end_header_id|>": 128007,
       "<|eot_id|>": 128009}
SYS = "Classify the policy domain of the sentence."
USER = "We will cut income tax for families."
USER2 = "Every pensioner will get free bus travel."     # the second item, as in d2-s8-in-context

UI = (50, 60, 880, 830)                  # chat app panel x0, y0, x1, y1
TPL = (1000, 60, 2850, 830)              # template panel
Y_STRIP = 960
MOD = (380, 1120, 720, 240)              # model box x0, y0, w, h
BARS = (1300, 1050, 2420, 1490)          # distribution panel
TIGHT = (26, 2874, 36, 854)              # x0, x1, y0, y1 of the tight stills: the two panels (60..830) + margin
FS_T = 19                                # typewriter size in the template

TEMPLATE = [
    [("<|begin_of_text|>", "sp"), ("<|start_header_id|>", "sp"), ("system", "role"), ("<|end_header_id|>", "sp"),
     (r"\n\n", "nl")],
    [(SYS, "txt"), ("<|eot_id|>", "sp")],
    [("<|start_header_id|>", "sp"), ("user", "role"), ("<|end_header_id|>", "sp"), (r"\n\n", "nl")],
    [(USER, "txt"), ("<|eot_id|>", "sp")],
    [("<|start_header_id|>", "sp"), ("assistant", "role"), ("<|end_header_id|>", "sp"), (r"\n\n", "nl")],
]
TEMPLATE5 = TEMPLATE + [                 # frame 5: the earlier answer kept, the new user turn, a new open header
    [("economy", "out"), ("<|eot_id|>", "sp")],
    [("<|start_header_id|>", "sp"), ("user", "role"), ("<|end_header_id|>", "sp"), (r"\n\n", "nl")],
    [(USER2, "txt"), ("<|eot_id|>", "sp")],
    [("<|start_header_id|>", "sp"), ("assistant", "role"), ("<|end_header_id|>", "sp"), (r"\n\n", "nl")],
]
Y1_5 = 1290                              # frame 5: bottom of both panels
LINE = 105                               # template line pitch
STRIP = [("...", "nl"), (".", "txt"), ("<|eot_id|>", "sp"), ("<|start_header_id|>", "sp"), ("assistant", "role"),
         ("<|end_header_id|>", "sp"), (r"\n\n", "nl")]
D1 = (["economy", "Economy", "welfare", "The", "fiscal", "tax", "social"], [.64, .12, .07, .05, .03, .03, .02])
D2 = (["<|eot_id|>", ".", ",", r"\n\n", "(", ":", "and"], [.91, .03, .01, .01, .01, .01, .01])
D1 = (D1[0] + ["all others"], D1[1] + [round(1 - sum(D1[1]), 2)])
D2 = (D2[0] + ["all others"], D2[1] + [round(1 - sum(D2[1]), 2)])


def chip(c, x, y, s, kind, fs=FS_T, ids=True, h=46):
    """One template segment starting at x (centre line y). Returns the x where the next one starts."""
    w = width(c, s, fs, TT)
    if kind == "out":                    # a token the model produced earlier, now part of the input
        rbox(c, x, y - h / 2, w + 16, h, ec=OCHRE, fc=tint(OCHRE, 0.18), lw=2.4, r=9, z=4)
        txt(c, x + 8, y, s, fs=fs, ha="left", fam=TT, z=6)
        return x + w + 22
    if kind == "sp":
        rbox(c, x, y - h / 2, w + 16, h, ec=BLUE, fc=tint(BLUE, 0.16), lw=2.2, r=9, z=4)
        txt(c, x + 8, y, s, fs=fs, ha="left", fam=TT, z=6)
        if ids:
            txt(c, x + 8 + w / 2, y + h / 2 + 19, str(IDS[s]), fs=15, color=BLUE, z=6)
        return x + w + 22
    col = {"txt": INK, "role": INK, "nl": "#9a9a9a"}[kind]
    txt(c, x + 2, y, s, fs=fs, ha="left", fam=TT, color=col, z=6, fontweight="bold" if kind == "role" else None)
    return x + w + 8


def bubble(c, x0, y0, w, lines_, fc, ec, fs=24, color=INK):
    h = 46 + 56 * len(lines_)
    rbox(c, x0, y0, w, h, ec=ec, fc=fc, lw=2.6, r=26, z=3)
    for i, s in enumerate(lines_):
        txt(c, x0 + 30, y0 + 50 + 56 * i, s, fs=fs, ha="left", color=color)
    return y0 + h


def ui(c, k):
    x0, y0, x1, y1 = UI
    if k >= 4:
        y1 = Y1_5
    rbox(c, x0, y0, x1 - x0, y1 - y0, ec="#8a8a8a", fc="#fbfbfb", lw=3, r=26, z=2)
    txt(c, (x0 + x1) / 2, y0 + 50, "what you see: the chat app", fs=24, color=MUTED)
    c.ax.plot([x0 + 3, x1 - 3], [y0 + 95, y0 + 95], color="#dddddd", lw=2, zorder=3)
    txt(c, x0 + 40, y0 + 150, "system", fs=20, ha="left", color=MUTED, fam=BF)
    txt(c, x0 + 40, y0 + 200, "Classify the policy domain", fs=22, ha="left", color=MUTED)
    txt(c, x0 + 40, y0 + 252, "of the sentence.", fs=22, ha="left", color=MUTED)
    txt(c, x1 - 40, y0 + 330, "you", fs=20, ha="right", color=MUTED, fam=BF)
    bubble(c, x1 - 40 - 600, y0 + 360, 600, ["We will cut income tax", "for families."], "#ececec", "#cfcfcf")
    txt(c, x0 + 40, y0 + 560, "assistant", fs=20, ha="left", color=MUTED, fam=BF)
    if k >= 3:
        bubble(c, x0 + 40, y0 + 590, 300, ["economy"], tint(OCHRE, 0.18), OCHRE)
    else:
        bubble(c, x0 + 40, y0 + 590, 300, [r"$\cdots$"], "white", "#cfcfcf", color=MUTED)
    if k >= 4:                                          # the next turn
        txt(c, x1 - 40, y0 + 770, "you", fs=20, ha="right", color=MUTED, fam=BF)
        bubble(c, x1 - 40 - 600, y0 + 800, 600, ["Every pensioner will get", "free bus travel."], "#ececec",
               "#cfcfcf")
        txt(c, x0 + 40, y0 + 1010, "assistant", fs=20, ha="left", color=MUTED, fam=BF)
        bubble(c, x0 + 40, y0 + 1040, 300, [r"$\cdots$"], "white", "#cfcfcf", color=MUTED)


def template(c, on, k=1):
    x0, y0, x1, y1 = TPL
    if k >= 4:
        y1 = Y1_5
    if not on:
        rbox(c, x0, y0, x1 - x0, y1 - y0, ec="#e3e3e3", fc="white", lw=2.2, r=22, ls=(0, (5, 4)))
        return
    rbox(c, x0, y0, x1 - x0, y1 - y0, ec="#8a8a8a", fc="white", lw=3, r=22, z=2)
    txt(c, x0 + 40, y0 + 52, "what the model receives: one string, built by", fs=24, ha="left", color=MUTED)
    txt(c, x0 + 40 + width(c, "what the model receives: one string, built by ", 24), y0 + 52,
        "apply_chat_template", fs=21, ha="left", color=MUTED, fam=TT)
    txt(c, x1 - 40, y0 + 52, "Llama 3 format", fs=20, ha="right", color=MUTED)
    lines_ = TEMPLATE5 if k >= 4 else TEMPLATE
    if k >= 4:                                          # the history, sent again: a grey band behind it
        rbox(c, x0 + 22, y0 + 145 - 48, x1 - x0 - 44, 6 * LINE - 4, ec="none", fc="#f2f2f2", r=14, z=2.5)
        txt(c, x1 - 40, y0 + 145 + 3 * LINE, "earlier turns:", fs=22, ha="right", color=MUTED)
        txt(c, x1 - 40, y0 + 145 + 3 * LINE + 40, "sent again", fs=22, ha="right", color=MUTED)
        txt(c, x1 - 40, y0 + 145 + 7 * LINE, "the new turn", fs=22, ha="right", color=MUTED)
    for i, line in enumerate(lines_):
        x, y = x0 + 40, y0 + 145 + i * LINE
        for s, kind in line:
            x = chip(c, x, y, s, kind, fs=22, h=52)
    # the open assistant turn: where the model starts writing
    yc = y0 + 145 + len(lines_) * LINE - 20
    rbox(c, x0 + 40, yc - 22, 22, 44, ec="none", fc=OCHRE, r=3, z=5)
    txt(c, x0 + 80, yc, "the model writes from here", fs=22, ha="left", color=INK)
    arr(c, (UI[2] + 10, 420), (x0 - 12, 420), color="#8a8a8a", lw=3.6, head=26)


def next_token(c, k):
    mx, my, mw, mh = MOD
    bx0, by0, bx1, by1 = BARS
    if k < 2:
        rbox(c, mx, my, mw, mh, ec="#e3e3e3", fc="white", lw=2.2, r=22, ls=(0, (5, 4)))
        rbox(c, bx0, by0, bx1 - bx0, by1 - by0, ec="#e3e3e3", fc="white", lw=2.2, r=22, ls=(0, (5, 4)))
        return
    # tail of the token sequence
    txt(c, UI[0] + 10, Y_STRIP - 64, "the same string as tokens (about 30 in all); the last few:", fs=21,
        ha="left", color=MUTED)
    x, xs = UI[0] + 10, []
    for s, kind in STRIP:
        x1 = chip(c, x, Y_STRIP, s, kind, ids=False)
        xs.append((x + x1 - 8) / 2)
        x = x1 + 4
    if k >= 3:
        w = width(c, "economy", FS_T + 3) + 36
        token(c, x + w / 2 + 6, Y_STRIP, w, "economy", kind="now", fs=FS_T + 3, h=50)
    # into the model
    ins = xs[1:] if k == 2 else xs[1:] + [x + 60]
    for i, xi in enumerate(ins):
        xt = mx + mw * (0.12 + 0.76 * i / max(len(ins) - 1, 1))
        arr(c, (xi, Y_STRIP + 34), (xt, my - 8), color="#8a8a8a", lw=2.4, head=18)
    model_box(c, mx, my, mw, mh, label="model", sub="same as ever", fs=32)
    arr(c, (mx + mw + 8, my + mh / 2), (bx0 - 10, my + mh / 2), color=TEAL, lw=4.2, head=28)
    rbox(c, bx0, by0, bx1 - bx0, by1 - by0, ec="#8a8a8a", fc="white", lw=3, r=22, z=2)
    w_, p_ = D1 if k == 2 else D2
    title = r"$P(\,\mathrm{next}\mid \ldots$ assistant header $)$" if k == 2 else \
        r"$P(\,\mathrm{next}\mid \ldots$ economy $)$"
    txt(c, (bx0 + bx1) / 2, by0 + 48, title, fs=22)
    hbars(c, bx0 + 20, by0 + 105, w_, p_, L=640, rh=43, bh=30, hot=0, fs=19, vfs=18, label_w=260, lab_fam=TT)
    if k == 3:
        txt(c, bx1 + 50, by0 + 105, "<|eot_id|>", fs=21, ha="left", fam=TT)
        for i, s in enumerate(["ends the turn:", "the app shows", "the answer"]):
            txt(c, bx1 + 50, by0 + 165 + 52 * i, s, fs=23, ha="left")


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    ui(c, k)
    template(c, k >= 1, k)
    if k < 4:
        next_token(c, k)
    else:
        txt(c, CW / 2, Y1_5 + 120, "next turn: the whole conversation goes in again; the model keeps no memory "
            "between calls", fs=26, color=MUTED)
    progress(c, k, ["chat app", "one string", "next-token view", "end of turn", "next turn"], CW, CH, w=480)
    return c


if __name__ == "__main__":
    for w, p in (D1, D2):
        assert abs(sum(p) - 1) < 1e-9
    render(NAME, draw, [0, 1, 2, 3, 4], [2600, 3400, 3000, 3000, 3600])
    X0, X1, Y0, Y1 = TIGHT                              # one common crop for frames 1-2
    for i in (1, 2):
        c = draw(i - 1)
        c.ax.set_xlim(X0, X1)
        c.ax.set_ylim(Y1, Y0)
        c.fig.set_size_inches((X1 - X0) / 150, (Y1 - Y0) / 150)
        c.fig.savefig(f"{OUT}/{NAME}-tight-{i}.png", dpi=250, facecolor="white")
