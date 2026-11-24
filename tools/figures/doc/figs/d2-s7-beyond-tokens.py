"""d2-s7-beyond-tokens: tokenise, then transform, beyond text and images (slide "Images are sequences too", bullets
Audio and Tables). Drawn in the grammar of d2-s7-vit-patches (data grey, the embedding E blue, positions P terracotta,
attention plum, MLP sage, head ochre).

Audio (Whisper, Radford et al. 2022): a 30 s window of speech becomes a log-Mel spectrogram of 80 bands x 3,000
frames (10 ms apart); two small convolutions (the second with stride 2) turn it into 1,500 tokens of width d;
positions are added; an encoder reads them and a decoder writes the transcript, attending to the encoder through
cross-attention. The spectrogram is SYNTHETIC: harmonic stacks of a voice with drifting pitch, shaped by moving
formants, plus noise bursts for consonants, generated in numpy with a fixed seed (np.random.default_rng(7)); it is
drawn at 80 x 300 (one column per 10 frames).
  d2-s7-audio-tokens-1  the spectrogram, 80 x 3000
  d2-s7-audio-tokens-2  cut along time into slices; a convolution turns them into 1,500 tokens (1500 x d)
  d2-s7-audio-tokens-3  + positions, encoder, then a decoder with cross-attention writes the text

Tables: one row of a small (illustrative, invented) table of districts becomes a SET of cell tokens, one per feature
column: token = the value's embedding + the column's embedding (as in FT-Transformer, Gorishniy et al. 2021). The
column embedding plays the part that position plays for words, so the order of the cells does not matter.
  d2-s7-table-tokens-1  the table, one row picked; the target column (turnout) is what we predict
  d2-s7-table-tokens-2  each cell becomes one token: value + column: 4 x d
  d2-s7-table-tokens-3  [CLS] in front, the same encoder, a head on [CLS] predicts turnout

Combined, d2-s7-beyond-tokens-1..3: image, audio, table, each cut into tokens, all into the one encoder
(196 x d, 1,500 x d, 4 x d), one row added per frame."""
import sys
import os
import importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s6_common import (Canvas, OUT, INK, MUTED, DARK, DATA, C_E, C_P, C_ATT, C_MLP, C_HEAD, tint, W, T, arr,
                          line, rbox, snap, write_gif)

_spec = importlib.util.spec_from_file_location("vit", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                   "d2-s7-vit-patches.py"))
vit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vit)

GREYARR = "#6a6a6a"


# ---------------------------------------------------------------- data
def spectrogram(nb=80, nt=300, seed=7):
    """Synthetic log-Mel spectrogram (bands x time), values 0..1, low frequencies in row 0."""
    rng = np.random.default_rng(seed)
    mel = lambda f: 2595 * np.log10(1 + f / 700)                         # noqa: E731
    top = mel(8000)
    band = np.arange(nb)[:, None]
    S = np.zeros((nb, nt))
    t = 4
    while t < nt - 6:
        if rng.random() < 0.3:                                            # a pause between words
            t += rng.integers(2, 5)
            continue
        dur = int(rng.integers(5, 10))
        f0 = rng.uniform(105, 150)
        formants = rng.uniform([300, 900, 2200], [800, 1900, 3200])
        for k in range(dur):
            tt = t + k
            env = np.sin(np.pi * (k + .5) / dur) ** .6
            pitch = f0 * (1 + .08 * np.sin(k / 3 + f0))
            for h in range(1, 60):
                f = h * pitch
                if f > 7800:
                    break
                b = nb * mel(f) / top
                amp = (sum(a * np.exp(-((f - F) / (150 + .08 * F)) ** 2) for a, F in zip((1, .6, .2), formants))
                       + .03) / h ** .7
                S[:, tt] += env * amp * np.exp(-((band[:, 0] - b) / .7) ** 2)
        if rng.random() < .45:                                            # a consonant: broadband hiss, high bands
            w = int(rng.integers(1, 3))
            S[nb // 2:, t + dur:t + dur + w] += rng.uniform(.004, .012) * rng.random((nb - nb // 2, w))
            dur += w
        t += dur
    S += .004 * rng.random(S.shape)
    L = np.log10(S + 1e-3)
    return (L - L.min()) / (L.max() - L.min())


SPEC = spectrogram()

COLS = ["district", "jobless %", "income", "urban"]
TARGET = "turnout %"
ROWS = [["North", "6.1", "31k", "yes", "68"],
        ["Harbour", "8.4", "27k", "yes", "61"],
        ["Hills", "4.2", "36k", "no", "74"],
        ["Valley", "5.0", "33k", "no", "?"]]
PICK = 3


# ---------------------------------------------------------------- pieces
def draw_spec(c, x0, y0, w, h, strips=False, pick=None):
    c.ax.imshow(SPEC, cmap="Greys", vmin=0.08, vmax=0.92, extent=(x0, x0 + w, y0 + h, y0), origin="lower",
                aspect="auto", zorder=1, interpolation="bilinear")
    c.ax.set_xlim(0, c.W)
    c.ax.set_ylim(c.H, 0)
    c.ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec="#9a9a9a", lw=2, zorder=3))
    if strips:
        ns = 30
        for i in range(1, ns):
            line(c, (x0 + i * w / ns, y0), (x0 + i * w / ns, y0 + h), color="white", lw=2.2, z=2)
        if pick is not None:
            c.ax.add_patch(Rectangle((x0 + pick * w / ns, y0), w / ns, h, fc="none", ec=INK, lw=4, zorder=4))
    return x0 + (pick + .5) * w / 30 if pick is not None else None


def token_stack(c, x, ym, rows, rh, w, dark=None, cls=False, fc=DATA):
    for r in range(rows):
        c.ax.add_patch(Rectangle((x, ym + r * rh), w, rh, fc="#8a8a8a" if r == dark else fc, ec="white", lw=1.4,
                                 zorder=3))
    if cls:
        c.ax.add_patch(Rectangle((x, ym - rh), w, rh, fc=tint(C_E, .45), ec="white", lw=1.4, zorder=3))


def plus_p(c, x, ym, rows, rh, extra=1):
    c.ax.add_patch(Rectangle((x, ym - extra * rh), 46, (rows + extra) * rh, fc=tint(C_P, .3), ec=C_P, lw=3, zorder=3))
    c.text(x + 23, ym - extra * rh - 36, r"$P$", fs=30, color=C_P)


def encoder(c, xe, yc, w=290, h=290, title="encoder", n_label=True):
    rbox(c, xe, yc, w, h, None, ec="#5a5a5a", fc="#fafafa", lw=4, r=18)
    c.text(xe, yc - h / 2 + 45, W(title), fs=28)
    rbox(c, xe, yc - 15, w - 70, 60, W("attention"), ec=C_ATT, fc=tint(C_ATT, .18), lw=3, fs=24, r=10)
    rbox(c, xe, yc + 65, w - 70, 60, W("FFN"), ec=C_MLP, fc=tint(C_MLP, .18), lw=3, fs=24, r=10)
    if n_label:
        c.text(xe + w / 2 + 12, yc - h / 2 - 10, r"$\times N$", fs=28, ha="left")


# ---------------------------------------------------------------- audio
def audio(k):
    CW, CH = 2600, 900
    c = Canvas(CW, CH)
    caps = ["speech becomes a picture of sound: a log-Mel spectrogram",
            "cut along time: a small convolution turns the slices into tokens",
            "add positions; an encoder reads, a decoder writes the transcript"]
    YC = 470
    x0, w, h = 90, 700, 320
    y0 = YC - h / 2
    xs = draw_spec(c, x0, y0, w, h, strips=k >= 2, pick=12 if k >= 2 else None)
    c.text(x0 + w / 2, y0 - 50, W("spectrogram, 30 s"), fs=28)
    c.text(x0 + w / 2, y0 + h + 42, r"$80 \times 3{,}000$", fs=26, color=MUTED)
    c.text(x0 + w / 2, y0 + h + 92, W("Mel bands") + r"$\ \times\ $" + W("frames"), fs=25, color=MUTED)
    c.text(x0 - 16, y0 + h, W("low"), fs=22, ha="right", color=MUTED, rotation=90, va="bottom")
    c.text(x0 - 16, y0, W("high"), fs=22, ha="right", color=MUTED, rotation=90, va="top")
    if k >= 2:
        xc = 930
        rbox(c, xc, YC, 150, 110, W("conv"), ec=C_E, fc=tint(C_E, .2), lw=4, fs=26, r=10)
        c.text(xc, YC + 95, W("stride 2"), fs=24, color=MUTED)
        line(c, (xs, y0 + h + 4), (xs, y0 + h + 4), color=GREYARR)
        arr(c, (x0 + w + 12, YC), (xc - 80, YC), color=GREYARR, lw=3.4, head=22)
        rows, rh, xt = 9, 26, 1050
        ym = YC - rows * rh / 2
        token_stack(c, xt, ym, rows, rh, 140, dark=4)
        arr(c, (xc + 80, YC), (xt - 14, YC), color=GREYARR, lw=3.4, head=22)
        c.text(xt + 70, ym - 40, W("tokens"), fs=26)
        c.text(xt + 70, ym + rows * rh + 20, r"$\vdots$", fs=26, color=MUTED)
        c.text(xt + 70, ym + rows * rh + 85, r"$1{,}500 \times d$", fs=26, color=MUTED)
    if k >= 3:
        c.text(1240, YC, r"$+$", fs=32, color=DARK)
        plus_p(c, 1275, ym, rows, rh, extra=0)
        xe = 1545
        arr(c, (1335, YC), (xe - 155, YC), color=GREYARR, lw=3.6, head=24)
        encoder(c, xe, YC)
        # decoder: masked self-attention, cross-attention, MLP
        xd, wd, hd = 2030, 380, 360
        rbox(c, xd, YC, wd, hd, None, ec="#5a5a5a", fc="#fafafa", lw=4, r=18)
        c.text(xd, YC - hd / 2 + 42, W("decoder"), fs=28)
        rbox(c, xd, YC - 55, wd - 30, 56, W("causal attention"), ec=C_ATT, fc=tint(C_ATT, .18), lw=3, fs=22, r=10)
        rbox(c, xd, YC + 15, wd - 30, 56, W("cross-attention"), ec=C_ATT, fc=tint(C_ATT, .32), lw=3, fs=22, r=10)
        rbox(c, xd, YC + 85, wd - 30, 56, W("FFN"), ec=C_MLP, fc=tint(C_MLP, .18), lw=3, fs=22, r=10)
        arr(c, (xe + 147, YC + 15), (xd - wd / 2 + 15, YC + 15), color=GREYARR, lw=3.6, head=24, z=8)
        c.text((xe + 145 + xd - wd / 2) / 2, YC - 22, W("keys,"), fs=23, color=MUTED)
        c.text((xe + 145 + xd - wd / 2) / 2, YC + 55, W("values"), fs=23, color=MUTED)
        # the transcript, written token by token
        arr(c, (xd + wd / 2 + 8, YC), (xd + wd / 2 + 60, YC), color=GREYARR, lw=3.6, head=22)
        words = ["the", "court", "overturned", "the", "ban"]
        for i, wd_ in enumerate(words):
            c.text(xd + wd / 2 + 70, YC - 120 + 60 * i, rf"$\mathit{{{wd_}}}$", fs=27, ha="left")
        c.text(xd + wd / 2 + 70, YC + 190, W("transcript"), fs=24, ha="left", color=MUTED)
    return c


# ---------------------------------------------------------------- table
def table(c, x0, y0, cw, rh, k, show_target=True, fs=25, header_fs=23):
    cols = COLS + ([TARGET] if show_target else [])
    for j, name in enumerate(cols):
        tgt = name == TARGET
        c.text(x0 + (j + .5) * cw, y0 - 30, W(name), fs=header_fs, color=C_HEAD if tgt else MUTED)
    for i, row in enumerate(ROWS):
        for j, v in enumerate(row[:len(cols)]):
            pick = i == PICK
            tgt = cols[j] == TARGET
            fc = tint(C_HEAD, .25) if (tgt and pick) else ("#e6e6e6" if pick else "white")
            c.ax.add_patch(Rectangle((x0 + j * cw, y0 + i * rh), cw, rh, fc=fc, ec="#b5b5b5", lw=1.6, zorder=2))
            c.text(x0 + (j + .5) * cw, y0 + (i + .5) * rh, W(v.replace("%", "%")), fs=fs,
                   color=INK if pick else "#8a8a8a")
    c.ax.add_patch(Rectangle((x0, y0 + PICK * rh), len(COLS) * cw, rh, fc="none", ec=INK, lw=4, zorder=4))


def cell_tokens(c, x, ym, rh, w, label=True, fs=24):
    """One token per feature cell: [column | value] as two halves of one row."""
    for r, name in enumerate(COLS):
        y = ym + r * rh
        c.ax.add_patch(Rectangle((x, y), w * .42, rh, fc=tint(C_P, .35), ec="white", lw=2, zorder=3))
        c.ax.add_patch(Rectangle((x + w * .42, y), w * .58, rh, fc=tint(C_E, .35), ec="white", lw=2, zorder=3))
        if label:
            c.text(x - 14, y + rh / 2, W(name) + r"$\ =\ $" + W(ROWS[PICK][r]), fs=fs, ha="right")


def table_fig(k):
    CW, CH = 2600, 900
    c = Canvas(CW, CH)
    caps = ["a table: one row is one example; predict the last column",
            "each cell becomes a token: its value plus its column",
            "add [CLS], then the very same encoder; a head reads [CLS]"]
    YC = 470
    cw, rh = 215, 72
    x0, y0 = 60, YC - 2 * rh
    table(c, x0, y0, cw, rh, k, fs=27, header_fs=25)
    xt, trh, tw = 1600, 64, 240
    ym = YC - 2 * trh + 10
    if k >= 2:
        arr(c, (x0 + 5 * cw + 14, y0 + (PICK + .5) * rh), (1235, ym + 3.5 * trh), color=GREYARR, lw=3.4, head=22)
        cell_tokens(c, xt, ym, trh, tw, fs=26)
        c.text(xt + tw * .42 - 24, ym + 4 * trh + 34, W("column"), fs=24, color=C_P, ha="right")
        c.text(xt + tw * .42, ym + 4 * trh + 34, r"$+$", fs=24, color=MUTED)
        c.text(xt + tw * .42 + 24, ym + 4 * trh + 34, W("value"), fs=24, color=C_E, ha="left")
        c.text(xt + tw / 2, ym + 4 * trh + 85, r"$4 \times d$", fs=25, color=MUTED)
    if k >= 3:
        c.ax.add_patch(Rectangle((xt, ym - trh - 8), tw, trh - 6, fc=tint(C_E, .55), ec="white", lw=2, zorder=3))
        c.text(xt - 14, ym - trh / 2 - 11, W("[CLS]"), fs=26, ha="right", color=C_E)
        xe = 2065
        arr(c, (xt + tw + 15, YC), (xe - 160, YC), color=GREYARR, lw=3.6, head=24)
        encoder(c, xe, YC, w=300)
        arr(c, (xe + 153, YC - 15), (2262, YC - 15), color=GREYARR, lw=3.6, head=22)
        rbox(c, 2330, YC - 15, 130, 76, W("head"), ec=C_HEAD, fc=tint(C_HEAD, .2), lw=3.6, fs=25, r=10)
        c.text(2330, YC + 55, W("on [CLS]"), fs=23, color=MUTED)
        arr(c, (2398, YC - 15), (2440, YC - 15), color=GREYARR, lw=3.4, head=20)
        c.text(2450, YC - 15, r"$\hat{y}$", fs=30, ha="left", color=C_HEAD)
    return c


# ---------------------------------------------------------------- combined
def combined(k):
    CW, CH = 2600, 1340
    c = Canvas(CW, CH)
    ys = [330, 760, 1170]                   # row centres
    xt, tw, trh = 1270, 150, 24
    xe, ye = 2190, (ys[0] + ys[2]) / 2
    names = [("image", r"$196 \times d$", W("patches")), ("audio", r"$1{,}500 \times d$", W("time slices")),
             ("table row", r"$4 \times d$", W("cells"))]
    for r in range(3):
        y = ys[r]
        on = r < k
        if not on:
            continue
        c.text(70, y - 165, W(names[r][0], bf=True), fs=29, ha="left")
        if r == 0:                                             # image with patch grid
            s = 300
            x0, y0 = 160, y - s / 2 + 15
            c.ax.imshow(vit.scene(), cmap="gray", vmin=0, vmax=1, extent=(x0, x0 + s, y0 + s, y0), zorder=1,
                        interpolation="nearest")
            c.ax.set_xlim(0, CW)
            c.ax.set_ylim(CH, 0)
            for i in range(15):
                line(c, (x0 + i * s / 14, y0), (x0 + i * s / 14, y0 + s), color="white", lw=1.4, z=2)
                line(c, (x0, y0 + i * s / 14), (x0 + s, y0 + i * s / 14), color="white", lw=1.4, z=2)
            xr = x0 + s
        elif r == 1:
            x0, w, h = 160, 760, 260
            draw_spec(c, x0, y - h / 2 + 15, w, h, strips=True)
            xr = x0 + w
        else:
            cw, rh = 200, 64
            x0 = 160
            for j, name in enumerate(COLS):
                c.text(x0 + (j + .5) * cw, y - 40, W(name), fs=23, color=MUTED)
                c.ax.add_patch(Rectangle((x0 + j * cw, y - 10), cw, rh, fc="#e6e6e6", ec="#9a9a9a", lw=1.6, zorder=2))
                c.text(x0 + (j + .5) * cw, y - 10 + rh / 2, W(ROWS[PICK][j]), fs=27)
                if j:
                    line(c, (x0 + j * cw, y - 10), (x0 + j * cw, y - 10 + rh), color="white", lw=5, z=3)
            xr = x0 + 4 * cw
        # the tokens
        rows = 4 if r == 2 else 7
        ym = y + 15 - rows * trh / 2
        arr(c, (xr + 25, y + 15), (xt - 140, y + 15), color=GREYARR, lw=3.4, head=22)
        rbox(c, xt - 80, y + 15, 90, 80, r"$E$", ec=C_E, fc=tint(C_E, .2), lw=3.4, fs=30, r=10)
        arr(c, (xt - 33, y + 15), (xt - 10, y + 15), color=GREYARR, lw=3.4, head=18)
        token_stack(c, xt, ym, rows, trh, tw)
        c.text(xt + tw / 2, ym - 36, names[r][2], fs=24, color=MUTED)
        c.text(xt + tw / 2, ym + rows * trh + 36, names[r][1], fs=25, color=MUTED)
        # into the one encoder
        arr(c, (xt + tw + 25, y + 15), (xe - 200, ye + (r - 1) * 70), color=GREYARR, lw=3.4, head=24,
            rad=0.0)
    encoder(c, xe, ye, w=370, h=320, title="one encoder")
    c.text(xe, ye + 215, W("+ positions, [CLS]"), fs=24, color=MUTED)
    return c


def _crop(fn, y0, y1=None):
    """Same drawing, canvas cut to y0..y1 (layout units, same scale): the sentence that used to run across the top is
    gone (it is on the slide), so the empty band goes with it. Every frame gets the same cut: one canvas."""
    def wrapped(*a, **kw):
        c = fn(*a, **kw)
        bot = c.H if y1 is None else y1
        c.ax.set_ylim(bot, y0)
        c.fig.set_size_inches(c.W / 150, (bot - y0) / 150)
        return c
    return wrapped


audio = _crop(audio, 220)
table_fig = _crop(table_fig, 220)
combined = _crop(combined, 120)


if __name__ == "__main__":
    for name, fn, durs in (("d2-s7-audio-tokens", audio, [2800, 2800, 5000]),
                           ("d2-s7-table-tokens", table_fig, [2800, 2800, 5000]),
                           ("d2-s7-beyond-tokens", combined, [2400, 2400, 5000])):
        frames = [snap(fn(k), f"{name}-{k}") for k in (1, 2, 3)]
        write_gif(frames, durs, f"{name}.gif")
        fn(3).save(name, OUT)
