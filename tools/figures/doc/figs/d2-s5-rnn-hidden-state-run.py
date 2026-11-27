"""d2-s5-rnn-hidden-state-run: what the hidden state is. The cell of d2-s5-rnn-step-matmul (same W_xh, W_hh, b_h, same
3-number embeddings, d_h = 4) run over "the court overturned the ban", h_0 = 0.
Tokens along the bottom with their embeddings x_t (grey, 3 numbers); h_0..h_5 as columns of 4 cells on a diverging
greyscale heat map (0 = mid grey, -1 light, +1 dark, square cells, numbers printed; x_t on the same scale), each new column computed from the previous column (W_hh,
terracotta) and the new token (W_xh, blue). Every number is computed here, rounding to 2 decimals at each step exactly
as d2-s5-rnn-step-matmul does (its h_{t-1} and h_t are h_1 and h_2 here).
Frames -1..-7: h_0 = 0 | read "the" -> h_1 | ... | read "ban" -> h_5 | h_5 = the whole sentence in 4 numbers.
Note: "the" appears twice with the same embedding, but h_1 and h_4 differ: the state carries what came before.
Also -long.png: 5 tokens -> h_5 and (schematic) 50 tokens -> h_50, both ending in 4 numbers.
C3 style (c3_style.py): every state / embedding column is a c3 data block (greyscale, light shading on one fixed
-1..1 scale, ink numbers kept: the figure is about the arithmetic). hcell / ink stay for the scripts importing them."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import io
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from d2_common import Canvas, OUT, BLUE, TERRA, PLUM, SAGE, MUTED, INK, tint
from c3_style import block as c3block

# ---------------------------------------------------------------- numbers: identical to d2-s5-rnn-step-matmul.py
W_XH = np.array([[0.8, -0.5, 0.3, 0.6],
                 [-0.4, 0.9, 0.2, -0.7],
                 [0.5, 0.3, -0.8, 0.4]])
W_HH = np.array([[0.5, -0.3, 0.4, 0.2],
                 [0.3, 0.6, -0.2, -0.5],
                 [-0.4, 0.2, 0.7, 0.3],
                 [0.2, -0.4, 0.3, 0.6]])
B_H = np.array([0.1, -0.2, 0.0, 0.1])
EMB = {"the": [0.3, 0.5, -0.4], "court": [0.9, -0.6, 0.7], "overturned": [-0.5, 1.0, 0.8], "ban": [0.6, 0.4, -1.0]}
r2 = lambda v: np.round(np.asarray(v, float), 2) + 0.0                     # noqa: E731


def step(x, h):
    p1 = r2(np.asarray(x) @ W_XH)
    p2 = r2(h @ W_HH)
    return r2(np.tanh(r2(p1 + p2 + B_H)))


TOKENS = "the court overturned the ban".split()
HS = [np.zeros(4)]
for w in TOKENS:
    HS.append(step(EMB[w], HS[-1]))
T = len(TOKENS)

# ---------------------------------------------------------------- style
DIV = LinearSegmentedColormap.from_list("plum-white-sage", [PLUM, "white", SAGE])
S, SW, SE, SEW = 104, 104, 84, 84       # square cells: state, embedding
XG = "#d6d6d6"
DARK = "#555555"
CW, CH = 2400, 1250
X0, DX = 210, 400                      # centre of column h_0, spacing
YH = 170                               # top of the state columns
YE = YH + 4 * S + 150                  # top of the embedding columns
YTOK = YE + 3 * SE + 50                # token words
YBR = YTOK + 70                        # bracket (last frame)


def hcol(t):
    return X0 + t * DX


def hcell(v):
    """Data heat map in greyscale, 0 = mid grey, -1 light, +1 dark (weights keep the colours)."""
    g = 0.55 - 0.40 * float(np.clip(v, -1, 1))
    return (g, g, g)


def ink(v):
    return "white" if 0.55 - 0.40 * float(np.clip(v, -1, 1)) < 0.42 else INK


def c3col(c, x0, y0, vals, s, dec=2, fs=16, show=True):
    """C3: one state / embedding column as a c3 data block (greyscale, light shading on a fixed -1..1 scale so
    columns compare), its numbers kept in ink (this figure is about the arithmetic)."""
    vals = np.asarray(vals, float)
    c3block(c, x0, y0, vals[:, None], S=s, scale=1.0, show=show)
    if show:
        for i, v in enumerate(vals):                          # WIDE greyscale here (author: much more variety,
            g = wide(v)                                       # so the state visibly changes from step to step)
            c.ax.add_patch(Rectangle((x0, y0 + i * s), s, s, fc=(g, g, g), ec="#6e6e6e", lw=1.6, zorder=2.5))
            c.text(x0 + s / 2, y0 + (i + 0.5) * s, f"${v:.{dec}f}$", fs=fs, color="white" if g < 0.5 else INK, z=6)


def wide(v):
    """This figure's data shading: still greyscale (data), but a much wider range than plain C3, so the
    accumulated state reads at a glance: -1 near white, 0 mid-light grey, +1 dark grey."""
    return 0.70 - 0.27 * float(np.clip(v, -1, 1))


def state(c, t, vals, on, hl=False):
    x0 = hcol(t) - SW / 2
    c3col(c, x0, YH, vals, S, show=on)
    if hl:
        c.ax.add_patch(Rectangle((x0, YH), SW, 4 * S, fc="none", ec=INK, lw=4.5, zorder=5))
    c.text(hcol(t), YH - 62, rf"$\mathbf{{h}}_{{{t}}}$", fs=32, color=INK if on else "#bbbbbb")


def emb(c, t, on=True, hl=False):
    x0 = hcol(t) - SEW / 2
    v = EMB[TOKENS[t - 1]]
    c3col(c, x0, YE, v, SE, dec=1, show=on)
    if hl:
        c.ax.add_patch(Rectangle((x0, YE), SEW, 3 * SE, fc="none", ec=INK, lw=4, zorder=5))
    c.text(hcol(t), YTOK, rf"$\mathit{{{TOKENS[t - 1]}}}$", fs=32 if on else 30, color=INK if on else "#9a9a9a")
    c.text(x0 - 14, YE + 1.5 * SE, rf"$\mathbf{{x}}_{{{t}}}$", fs=22, color=DARK if on else "#bbbbbb", ha="right")


def arrows(c, t, mode):
    """mode: 'now' (coloured, thick), 'done' (light), None (nothing)."""
    if mode is None:
        return
    now = mode == "now"
    lw, head = (5.0, 30) if now else (3.0, 22)
    cr = TERRA if now else tint(TERRA, 0.45)
    cb = BLUE if now else tint(BLUE, 0.45)
    ym = YH + 2 * S
    c.arrow((hcol(t - 1), ym), (hcol(t), ym), SW / 2 + 6, SW / 2 + 6, color=cr, lw=lw, head=head)
    c.arrow((hcol(t), YE), (hcol(t), YH + 4 * S), 0, 0, color=cb, lw=lw, head=head, gap=10)
    if now:
        c.text((hcol(t - 1) + hcol(t)) / 2, ym - 44, r"$\mathbf{W}_{hh}$", fs=26, color=TERRA)
        c.text(hcol(t) + 22, (YE + YH + 4 * S) / 2, r"$\mathbf{W}_{xh}$", fs=24, color=BLUE, ha="left")


def key(c, x, y, w=260, h=20):
    c.ax.imshow(np.linspace(-1, 1, 200).reshape(1, -1), cmap=DIV, vmin=-1, vmax=1, aspect="auto",
                extent=(x, x + w, y + h, y), zorder=2)
    c.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#9aa3ad", lw=1.2, zorder=3))
    for xx, s in ((x, r"$-1$"), (x + w / 2, r"$0$"), (x + w, r"$+1$")):
        c.text(xx, y + h + 26, s, fs=19, color=MUTED)


def draw(k):
    """k = 0..T: states h_0..h_k are filled, step k is the one being taken; k = T + 1: the summary frame."""
    c = Canvas(CW, CH)
    upto = min(k, T)
    for t in range(T + 1):
        state(c, t, HS[t], t <= upto, hl=(t == k and 0 < k <= T) or (k == T + 1 and t == T))
    for t in range(1, T + 1):
        emb(c, t, on=True, hl=(t == k))
        arrows(c, t, "now" if t == k else ("done" if t < k else None))
    c.text(hcol(0), YE + 1.5 * SE, r"$\mathbf{h}_0 = \mathbf{0}$", fs=24, color=DARK)
    c.text(hcol(0), YE + 1.5 * SE + 50, r"$\mathrm{nothing\ read\ yet}$", fs=20, color=MUTED)
    if k == T + 1:
        xa, xb = hcol(1) - 60, hcol(T) + 60
        c.ax.plot([xa, xa, xb, xb], [YBR - 18, YBR, YBR, YBR - 18], color=INK, lw=2.6, zorder=6)
        c.text((xa + xb) / 2, YBR + 46, r"$\mathrm{everything\ read\ so\ far\ \ \to\ \ }\mathbf{h}_5\mathrm{,\ 4\ "
                                         r"numbers}$", fs=28, color=INK)
    return c


def snap(c, stem=None):
    if stem:
        c.fig.savefig(f"{OUT}/{stem}.png", dpi=250, facecolor="white")
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=90, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------- 5 tokens vs 50 tokens, same size at the end
H50 = [0.58, -0.31, 0.12, -0.74]          # illustrative state after 50 tokens (schematic)


def draw_long():
    c = Canvas(CW, CH)
    xh = CW - 330                      # the state column, right
    rows = [(130, TOKENS, HS[-1], r"$\mathbf{h}_5$"), (690, None, None, r"$\mathbf{h}_{50}$")]
    for y0, toks, h, lab in rows:
        ymid = y0 + 2 * S
        x = 110
        if toks:
            for w in toks:
                wpx = 60 + 25 * len(w)
                c.ax.add_patch(Rectangle((x, ymid - 40), wpx, 80, fc=XG, ec="#8a8a8a", lw=1.4, zorder=2))
                c.text(x + wpx / 2, ymid, rf"$\mathit{{{w}}}$", fs=27)
                x += wpx + 16
            c.text(110, ymid - 90, r"$5\ \mathrm{tokens}$", fs=26, color=MUTED, ha="left")
        else:
            for i in range(38):
                if 30 <= i < 33:
                    c.text(x + 20, ymid, r"$\cdots$", fs=24, color=DARK) if i == 31 else None
                    x += 40 if i == 31 else 0
                    continue
                c.ax.add_patch(Rectangle((x, ymid - 40), 36, 80, fc=XG, ec="#8a8a8a", lw=1.2, zorder=2))
                x += 44
            c.text(110, ymid - 90, r"$50\ \mathrm{tokens\ (schematic)}$", fs=26, color=MUTED, ha="left")
        xe = xh - SW / 2 - 50
        c.arrow((x + 10, ymid), (xe, ymid), 0, 0, color=TERRA, lw=4.5, head=28, gap=0)
        c3col(c, xh - SW / 2, y0, h if h is not None else H50, S)   # h_50 drawn like h_5: the same kind of thing
        c.text(xh, y0 - 62, lab, fs=32)
        c.text(xh + SW / 2 + 24, ymid, r"$1 \times 4$", fs=24, color=MUTED, ha="left")
    return c


if __name__ == "__main__":
    for t in range(T + 1):
        print(f"h_{t}", HS[t], "after", TOKENS[t - 1] if t else "-")
    draw(T + 1).save("d2-s5-rnn-hidden-state-run", OUT)
    draw_long().save("d2-s5-rnn-hidden-state-run-long", OUT)
    frames, durs = [], []
    for k in range(T + 2):
        frames.append(snap(draw(k), f"d2-s5-rnn-hidden-state-run-{k + 1}"))
        durs.append(1600 if k <= T else 3200)
    frames.append(snap(draw_long())); durs.append(3600)
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{OUT}/d2-s5-rnn-hidden-state-run.gif", save_all=True, append_images=q[1:], duration=durs, loop=0,
              optimize=True)
