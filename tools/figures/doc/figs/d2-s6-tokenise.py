"""d2-s6-tokenise: text -> subword pieces -> ids, as a build; and byte-pair encoding learned on a tiny corpus.

1. d2-s6-tokenise-1..6 (+ .gif, .png = frame 6). The real bert-base-uncased tokeniser on
   "The Bundestag overturned the ban" (ids copied from AutoTokenizer.from_pretrained("bert-base-uncased")):
   1 text | 2 lower-cased, split at spaces | 3 WordPiece: the rare word splits into bun ##des ##tag |
   4 the special tokens [CLS] and [SEP] | 5 ids | 6 the same text through GPT-2's tokeniser: other pieces, other ids
   (GPT-2 keeps the capital and the leading space: "The" is 464, " the" is 262).
2. d2-s6-tokenise-bpe-1..10 (+ .gif, .png = last frame). BPE run here on the classic corpus
   low x5, lower x2, newest x6, widest x3 (Sennrich et al. 2016). Frame 1: characters only; frames 2-9: one merge
   each (the most frequent adjacent pair; ties go to the pair seen first), vocabulary growing on the right;
   frame 10: the learned merges applied, in order, to the unseen word "lowest".
Colours: the tokeniser runs before the model and has no weights, so everything is ink and grey; the piece or pair
under discussion has a dark outline."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from collections import Counter
import numpy as np
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, LIGHT, tint, W, T, rbox, arr, snap, write_gif, progress)

# ------------------------------------------------------------------ 1. the WordPiece build
TEXT = "The Bundestag overturned the ban"
PIECES = ["[CLS]", "the", "bun", "##des", "##tag", "overturned", "the", "ban", "[SEP]"]
IDS = [101, 1996, 21122, 6155, 15900, 17068, 1996, 7221, 102]
WORD_OF = [None, 0, 1, 1, 1, 2, 3, 4, None]                # which word each piece comes from
WORDS = ["the", "bundestag", "overturned", "the", "ban"]
G_PIECES = ["The", " Bund", "est", "ag", " overturned", " the", " ban"]
G_IDS = [464, 13319, 395, 363, 27153, 262, 3958]
PW = {"[CLS]": 170, "the": 120, "bun": 150, "##des": 170, "##tag": 170, "overturned": 290, "ban": 130,
      "[SEP]": 170}
GAP = 24
CW, CH = 2600, 1000
ROWS = {"text": 160, "words": 300, "pieces": 440, "ids": 580, "gpt": 770, "gids": 900}


def piece_x():
    xs, x = [], 0
    for p in PIECES:
        xs.append(x + PW[p] / 2)
        x += PW[p] + GAP
    off = 420 + (CW - 420 - 80 - (x - GAP)) / 2
    return [v + off for v in xs]


PX = piece_x()


def ptxt(p):
    if p.startswith("##"):
        return r"$\#\#\mathrm{" + p[2:] + "}$"
    return W(p) if not p.startswith("[") else W(p.replace("[", "{[}").replace("]", "{]}"))


def wp_frame(k):
    """k = 1..6"""
    c = Canvas(CW, CH)
    caps = ["the input is a string: the model cannot read letters",
            "lower-case it and split it at the spaces (BERT is uncased)",
            "WordPiece: frequent words stay whole, a rare word splits into frequent pieces",
            "BERT adds two special tokens: [CLS] at the start, [SEP] at the end",
            "each piece is replaced by its row number in BERT's vocabulary of 30,522",
            "GPT-2's tokeniser cuts the same text differently, with different ids: the tokeniser belongs to the model"]
    c.text(CW / 2, 50, T(caps[k - 1]), fs=26)
    labs = [("text", "text"), ("words", "words"), ("pieces", "pieces"), ("ids", "ids (BERT)")]
    for key, lab in labs:
        c.text(60, ROWS[key], W(lab), fs=22, color=MUTED if key != "ids" or k >= 5 else LIGHT, ha="left")
    # text
    x0, x1 = PX[1] - PW["the"] / 2, PX[7] + PW["ban"] / 2
    rbox(c, (x0 + x1) / 2, ROWS["text"], x1 - x0 + 40, 80, W(TEXT), ec="#7a7a7a", lw=3, fs=26, r=14)
    if k >= 2:
        for w_i, w in enumerate(WORDS):
            members = [i for i, wo in enumerate(WORD_OF) if wo == w_i]
            a = PX[members[0]] - PW[PIECES[members[0]]] / 2
            b = PX[members[-1]] + PW[PIECES[members[-1]]] / 2
            cx = (a + b) / 2
            arr(c, (cx, ROWS["text"] + 42), (cx, ROWS["words"] - 36), color="#9a9a9a", lw=2.4, head=18)
            rbox(c, cx, ROWS["words"], b - a, 64, W(w), ec="#7a7a7a", fc="white", lw=2.6, fs=24, r=10,
                 color=INK)
    if k >= 3:
        for i, p in enumerate(PIECES):
            if WORD_OF[i] is None:
                continue
            split = WORD_OF[i] == 1
            arr(c, (PX[i], ROWS["words"] + 34), (PX[i], ROWS["pieces"] - 36), color="#9a9a9a", lw=2.4, head=18)
            rbox(c, PX[i], ROWS["pieces"], PW[p], 64, ptxt(p), ec=INK if split else "#7a7a7a",
                 fc="#ececec" if split else "white", lw=4 if split else 2.6, fs=24, r=10)
    if k >= 4:
        for i in (0, 8):
            rbox(c, PX[i], ROWS["pieces"], PW[PIECES[i]], 64, ptxt(PIECES[i]), ec="#7a7a7a", lw=2.6, fs=23, r=10,
                 ls=(0, (4, 3)), color=DARK)
    if k >= 5:
        for i, t in enumerate(IDS):
            arr(c, (PX[i], ROWS["pieces"] + 34), (PX[i], ROWS["ids"] - 34), color="#9a9a9a", lw=2.4, head=18)
            rbox(c, PX[i], ROWS["ids"], PW[PIECES[i]], 60, rf"${t}$", ec="#b0b0b0", fc="#f4f4f4", lw=2.4, fs=24, r=10)
        c.text(PX[-1] + 110, ROWS["ids"], r"$n = 9$", fs=22, color=MUTED, ha="left")
    if k >= 6:
        c.ax.plot([60, CW - 60], [ROWS["gpt"] - 85, ROWS["gpt"] - 85], color="#dddddd", lw=2, zorder=0)
        c.text(60, ROWS["gpt"], W("pieces (GPT-2)"), fs=22, color=MUTED, ha="left")
        c.text(60, ROWS["gids"], W("ids (GPT-2)"), fs=22, color=MUTED, ha="left")
        gw = [120, 170, 110, 100, 300, 140, 140]
        x = 460
        for p, t, w in zip(G_PIECES, G_IDS, gw):
            cx = x + w / 2
            lab = W(p.strip())
            if p.startswith(" "):
                lab = r"$\_\,$" + lab[1:] if False else r"$\cdot$" + lab
            rbox(c, cx, ROWS["gpt"], w, 64, lab, ec=INK if p in (" Bund", "est", "ag") else "#7a7a7a",
                 fc="#ececec" if p in (" Bund", "est", "ag") else "white", lw=4 if p in (" Bund", "est", "ag") else 2.6,
                 fs=24, r=10)
            arr(c, (cx, ROWS["gpt"] + 34), (cx, ROWS["gids"] - 32), color="#9a9a9a", lw=2.4, head=18)
            rbox(c, cx, ROWS["gids"], w, 60, rf"${t}$", ec="#b0b0b0", fc="#f4f4f4", lw=2.4, fs=24, r=10)
            x += w + GAP
        c.text(x + 30, ROWS["gpt"], W("(") + r"$\cdot$" + W(" = a leading space)"), fs=20, color=MUTED, ha="left")
        c.text(x + 30, ROWS["gids"], r"$n = 7$", fs=22, color=MUTED, ha="left")
    return c


# ------------------------------------------------------------------ 2. BPE on a tiny corpus
CORPUS = [("low", 5), ("lower", 2), ("newest", 6), ("widest", 3)]
N_MERGES = 8
EOW = "</w>"


def bpe():
    seg = {w: list(w) + [EOW] for w, _ in CORPUS}
    vocab = sorted({ch for s in seg.values() for ch in s}, key=lambda t: (t == EOW, t))
    states = [(dict((w, list(s)) for w, s in seg.items()), None, None)]
    merges = []
    for _ in range(N_MERGES):
        pc = Counter()
        for w, cnt in CORPUS:
            s = seg[w]
            for a, b in zip(s, s[1:]):
                pc[(a, b)] += cnt
        (a, b), n = max(pc.items(), key=lambda kv: kv[1])
        top = pc.most_common(5)
        for w in seg:
            s, out, i = seg[w], [], 0
            while i < len(s):
                if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(s[i]); i += 1
            seg[w] = out
        merges.append((a, b, n))
        states.append((dict((w, list(s)) for w, s in seg.items()), (a, b, n), top))
    return vocab, merges, states


VOCAB0, MERGES, STATES = bpe()


def apply_merges(word):
    s = list(word) + [EOW]
    for a, b, _ in MERGES:
        out, i = [], 0
        while i < len(s):
            if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                out.append(a + b); i += 2
            else:
                out.append(s[i]); i += 1
        s = out
    return s


def tt(p):
    """A BPE token: letters in roman, the end-of-word marker as a small grey tag."""
    if p.endswith(EOW):
        core = p[:-len(EOW)]
        return (rf"$\mathrm{{{core}}}$" if core else "") + r"$\mathtt{\langle/w\rangle}$"
    return rf"$\mathrm{{{p}}}$"


def chip_w(p):
    core = p.replace(EOW, "")
    return 30 * len(core) + (74 if p.endswith(EOW) else 0) + 34


def chips(c, x, y, seq, hl=None, fs=27):
    for p in seq:
        w = chip_w(p)
        on = hl is not None and p == hl
        rbox(c, x + w / 2, y, w, 70, tt(p), ec=INK if on else "#8a8a8a", fc="#e6e6e6" if on else "white",
             lw=4 if on else 2.2, fs=fs, r=9)
        x += w + 10
    return x


def bpe_frame(k):
    """k = 0 characters; 1..N merges; N + 1 apply to an unseen word."""
    CWb, CHb = 2600, 1060
    c = Canvas(CWb, CHb)
    seg, mg, top = STATES[min(k, N_MERGES)]
    if k == 0:
        cap = T("start: every word is a row of single characters, plus an end-of-word marker")
    elif k <= N_MERGES:
        a, b, n = mg
        cap = T(f"merge {k}: the most frequent pair, seen {n} times, becomes one token:") + "  " + tt(a) + \
            r" $+$ " + tt(b) + r" $\to$ " + tt(a + b)
    else:
        cap = T("an unseen word is cut with the learned merges, in order: no unknown token needed")
    c.text(CWb / 2, 55, cap, fs=26)
    # corpus
    c.text(80, 165, W("corpus", bf=True), fs=26, ha="left")
    new = (mg[0] + mg[1]) if (mg and k <= N_MERGES) else None
    for r, (w, cnt) in enumerate(CORPUS):
        y = 270 + r * 125
        c.text(80, y, rf"${cnt}\times$", fs=25, color=MUTED, ha="left")
        chips(c, 175, y, seg[w], hl=new)
    # pair counts (the counts that chose this merge)
    xm = 1010
    c.text(xm, 165, W("pair counts", bf=True), fs=26, ha="left")
    if top and k <= N_MERGES:
        for r, ((a, b), n) in enumerate(top):
            y = 270 + r * 92
            best = r == 0
            x = chips(c, xm, y, [a], fs=25)
            c.text(x + 12, y, r"$+$", fs=24, color=DARK)
            x = chips(c, x + 48, y, [b], fs=25)
            c.text(x + 24, y, rf"${n}$", fs=27, color=INK if best else MUTED, ha="left")
    # vocabulary
    xv = 1700
    nv = len(VOCAB0) + min(k, N_MERGES)
    c.text(xv, 165, W("vocabulary", bf=True) + rf"$\ \ |\mathcal{{V}}| = {nv}$", fs=26, ha="left")
    x, y = xv, 270
    for p in VOCAB0:
        w = chip_w(p)
        if x + w > CWb - 60:
            x, y = xv, y + 84
        rbox(c, x + w / 2, y, w, 64, tt(p), ec="#b5b5b5", fc="white", lw=2, fs=25, r=8, color=DARK)
        x += w + 10
    x, y = xv, y + 104
    for j, (a, b, _) in enumerate(MERGES[:min(k, N_MERGES)]):
        p = a + b
        w = chip_w(p)
        if x + w > CWb - 60:
            x, y = xv, y + 84
        last = j == k - 1
        rbox(c, x + w / 2, y, w, 64, tt(p), ec=INK if last else "#7a7a7a", fc="#e6e6e6" if last else "white",
             lw=4 if last else 2.4, fs=25, r=8)
        x += w + 10
    if k > N_MERGES:
        y = 830
        c.text(80, y, W("unseen word:"), fs=25, color=MUTED, ha="left")
        c.text(420, y, W("lowest", it=True), fs=29, ha="left")
        c.text(640, y, r"$\to$", fs=30, color=DARK)
        chips(c, 700, y, apply_merges("lowest"), fs=27)
    progress(c, ["merge"] * N_MERGES, k - 1 if 1 <= k <= N_MERGES else (N_MERGES if k else -1),
             CWb / 2, CHb - 110, w=200)
    return c


if __name__ == "__main__":
    name = "d2-s6-tokenise"
    frames = [snap(wp_frame(k), f"{name}-{k}") for k in range(1, 7)]
    wp_frame(6).save(name, OUT)
    write_gif(frames, [2200] * 5 + [5000], f"{name}.gif")
    frames, durs = [], []
    for k in range(N_MERGES + 2):
        frames.append(snap(bpe_frame(k), f"{name}-bpe-{k + 1}"))
        durs.append(2600 if k == 0 else (1900 if k <= N_MERGES else 5000))
    bpe_frame(N_MERGES + 1).save(f"{name}-bpe", OUT)
    write_gif(frames, durs, f"{name}-bpe.gif")
    print("merges:", [(a + "+" + b, n) for a, b, n in MERGES], "| lowest ->", apply_merges("lowest"))
