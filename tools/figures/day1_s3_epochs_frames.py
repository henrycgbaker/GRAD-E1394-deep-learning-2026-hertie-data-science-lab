"""Click-through frames for Day 1 S3 "Rinse & repeat / Over epochs": the batches-epochs-early-stopping figure
(s2-loop-epochs, drawn by tools/figures/doc/figs/s2-loop-v2.py) redrawn state by state on its own canvas.

    .venv/bin/python tools/figures/day1_s3_epochs_frames.py

Same data and layout as the doc figure, on a less wide canvas so its labels read on the slide; every frame is
cut to one box (the ink of all frames), so every frame sits on the same pixels. Training "happens" as the clicks go: what has not been trained yet stays grey.

  0 start      everything grey; a dot at the far left: random weights, high loss
  1 batches    (GIF) the batches of epoch 1 light up one by one; the training loss follows them
  2 epoch      epoch 1 complete: the bracket, the band on the plot, the first validation point
  3 epochs     (GIF) epochs 2, 3, ... as chunks, one validation point each; from the best epoch on, the
               validation loss rises: a patience counter runs to 3 and training stops (epochs 10-12 never run)
  4 best       back to the epoch with the lowest validation loss: keep those weights

Output: assets/figures/d1-s3-epochs-{0-start,1-batches,2-epoch,3-epochs,4-best}.png and
d1-s3-epochs-{1-batches,3-epochs}.gif (half size; same aspect, shown at the same pinned height).
"""
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "figures" / "doc" / "figs"))
sys.path.insert(0, str(ROOT / "tools" / "figures" / "doc"))
from plot_style import LW, arrow_axes  # noqa: E402
from s1_common import BLUE, INK, MUTED, OCHRE, tint  # noqa: E402

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["cmr10"]
matplotlib.rcParams["axes.formatter.use_mathtext"] = True

OUT = ROOT / "assets" / "figures"
RED = "#b3302f"                             # the deck's accent
GHOST = "#dcdcdc"                           # not trained yet
GHOST_TXT = "#b8b8b8"

E, NB = 12, 5                               # epochs drawn, batches per epoch (as in the doc figure)
PATIENCE = 3
pal = [tint(BLUE, t) for t in (0.25, 0.4, 0.55, 0.7, 0.85)]
bw = 1 / NB
ep = np.linspace(0.2, E, 600)


def train_f(x):
    return 0.15 + 1.9 * np.exp(-x / 2.6)


def val_f(x):
    return 0.42 + 1.6 * np.exp(-x / 2.4) + 0.028 * (x - 5.5) ** 2 * (x > 5.5)


VAL_AT = {e: float(val_f(e)) for e in range(1, E + 1)}
BEST = min(range(1, E + 1), key=lambda e: VAL_AT[e] if e <= 9 else 9e9)   # 6
STOP = BEST + PATIENCE                                                      # 9


def draw(t_done: float, val_done: int, *, cur_batch: int | None = None, bracket=False, band=False,
         repeat_note=False, cur_epoch: int | None = None, patience: int = 0, stopped=False, overfit=False,
         best=False) -> Image.Image:
    """One state. t_done: training progress in epochs (batch steps); val_done: epochs with a validation point."""
    fig = plt.figure(figsize=(11, 8.41), dpi=200)               # taller than the doc figure: fills the slide
    top = fig.add_axes([0.065, 0.750, 0.90, 0.214])              # (727 x 540 px there, aspect 1.35)
    bot = fig.add_axes([0.065, 0.107, 0.90, 0.581])
    top.set_xlim(0, E); top.set_ylim(0, 3.2); top.axis("off")

    # ---- the data, cut into mini-batches
    done_batches = round(t_done * NB)
    for e in range(E):
        for b in range(NB):
            k = e * NB + b
            fc = pal[b] if k < done_batches else GHOST
            top.add_patch(Rectangle((e + b * bw + 0.01, 1.0), bw - 0.02, 0.8, fc=fc, ec="white", lw=1.2))
        top.plot([e, e], [0.75, 2.05], color="#bbbbbb", lw=1.2)
    top.plot([E, E], [0.75, 2.05], color="#bbbbbb", lw=1.2)
    if cur_batch is not None:                                  # the batch being stepped on
        e, b = divmod(cur_batch, NB)
        top.add_patch(Rectangle((e + b * bw + 0.005, 0.95), bw - 0.01, 0.9, fc="none", ec=INK, lw=2.6, zorder=5))
    if cur_epoch is not None:                                  # the epoch just finished
        top.add_patch(Rectangle((cur_epoch - 1 + 0.004, 0.93), 0.992, 0.94, fc="none", ec=INK, lw=2.6, zorder=5))
    if t_done > 0:                                             # 1 mini-batch = 1 step, pointing at the last step
        k = max(0, min(done_batches, NB) - 1)
        top.annotate("", xy=(k * bw + 0.5 * bw, 1.0), xytext=(1.9, 0.25),
                     arrowprops=dict(arrowstyle="-|>", lw=1.8, color=MUTED))
        top.text(1.95, 0.25, "1 mini-batch = 1 step (forward, loss, backward, update)", fontsize=16, color=MUTED,
                 va="center")
    if bracket:
        top.annotate("", xy=(0, 2.25), xytext=(1, 2.25), arrowprops=dict(arrowstyle="<->", lw=2, color=INK))
        top.text(0, 2.55, "1 epoch = every batch once", ha="left", fontsize=17, color=INK)
    if repeat_note:
        top.text(E, 2.55, "then the same data again, reshuffled: epoch 2, 3, ...", ha="right", fontsize=16,
                 color=MUTED)
    for e in range(2, val_done + 1):                           # epoch numbers, as each is reached, just above the
        top.text(e - 0.5, 1.93, rf"${e}$", ha="center", va="bottom", fontsize=16, color=INK)  # strip, clear of the notes

    # ---- the losses
    arrow_axes(bot, (0, E), (0, 2.2), xticks=range(0, E + 1, 2), xlabel=r"$\mathrm{epoch}$", ylabel=r"$\mathcal{L}$")
    tr, va = train_f(ep), val_f(ep)
    bot.plot(ep, tr, color=GHOST, lw=LW)
    bot.plot(ep, va, color=GHOST, lw=LW)
    if band:
        bot.axvspan(0, 1, color=tint(BLUE, 0.10), lw=0, zorder=0)
        bot.text(0.5, 2.12, "epoch 1", ha="center", va="top", fontsize=16, color=INK)
    m = ep <= t_done
    if m.any():
        bot.plot(ep[m], tr[m], color=BLUE, lw=LW, solid_capstyle="round")
        if t_done < STOP and val_done < t_done:                 # the head of the training curve
            bot.plot([t_done], [train_f(t_done)], "o", ms=11, color=BLUE, mec="white", mew=1.5, zorder=6)
    if t_done == 0:                                             # start: random weights
        bot.plot([ep[0]], [tr[0]], "o", ms=13, color=INK, mec="white", mew=1.5, zorder=6)
        bot.annotate(r"start: random $\theta$, high loss", xy=(ep[0] + 0.08, tr[0] + 0.02), xytext=(0.9, 2.0),
                     fontsize=17, color=INK, va="center", arrowprops=dict(arrowstyle="-|>", lw=1.8, color=INK))
    mv = ep <= val_done
    if val_done:
        bot.plot(ep[mv], va[mv], color=OCHRE, lw=LW, solid_capstyle="round")
        xs = list(range(1, val_done + 1))
        bot.plot(xs, [VAL_AT[e] for e in xs], "o", ms=10, color=OCHRE, mec="white", mew=1.5, zorder=6)
    lab_t = BLUE if t_done > 0 else GHOST_TXT
    lab_v = OCHRE if val_done else GHOST_TXT
    bot.text(E - 0.2, val_f(E) + 0.08, "validation loss", color=lab_v, fontsize=17, ha="right")
    bot.text(E - 0.2, train_f(E) + 0.08, "training loss", color=lab_t, fontsize=17, ha="right")

    if patience:                                                # epochs since the best validation loss
        bot.plot([BEST], [VAL_AT[BEST]], "o", ms=20, mfc="none", mec=INK, mew=2.2, zorder=7)
        bot.annotate("", xy=(BEST + patience, 1.08), xytext=(BEST, 1.08),
                     arrowprops=dict(arrowstyle="-|>", lw=2, color=RED, shrinkA=0, shrinkB=0))
        bot.plot([BEST, BEST], [1.02, 1.14], color=RED, lw=2)
        msg = f"no improvement: {patience} of {PATIENCE}" if not stopped else f"no improvement for {PATIENCE} epochs: stop"
        bot.text(BEST + 0.1, 1.2, msg, fontsize=16, color=RED, va="bottom")
    if stopped:
        bot.axvline(STOP, ymax=0.5, color=RED, lw=2.4)
    if overfit:
        bot.text(10.75, 0.62, "still falling on training data,\nrising on unseen data:\noverfitting", fontsize=13,
                 color=MUTED, ha="center", va="center")
    if best:
        bot.axvline(BEST, color=INK, lw=2, ls=(0, (4, 4)))
        bot.text(BEST - 0.15, 1.9, "early stopping:\nkeep the weights from here", fontsize=16, color=INK, va="top",
                 ha="right")
        bot.annotate("", xy=(BEST + 0.12, 1.55), xytext=(STOP - 0.05, 1.55),
                     arrowprops=dict(arrowstyle="-|>", lw=2.2, color=INK, connectionstyle="arc3,rad=0.25"))
        bot.text((BEST + STOP) / 2, 1.78, "back to the best epoch", fontsize=15, color=INK, ha="center")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def ink_box(ims: list[Image.Image], pad: int = 24) -> tuple[int, int, int, int]:
    """One box round the ink of every frame."""
    boxes = [Image.eval(im.convert("L"), lambda v: 255 if v < 250 else 0).getbbox() for im in ims]
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    w, h = ims[0].size
    return max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)


def save_png(im: Image.Image, name: str) -> None:
    im.save(OUT / f"d1-s3-epochs-{name}.png", optimize=True)


def save_gif(frames: list[tuple[Image.Image, int]], name: str) -> None:
    """Plays once and stays on its last frame (no loop block)."""
    half = [f.resize((f.width // 2, f.height // 2), Image.LANCZOS) for f, _ in frames]
    sheet = Image.new("RGB", (half[0].width, half[0].height * len(half)))
    for i, h in enumerate(half):
        sheet.paste(h, (0, i * h.height))
    pal_im = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    pal = pal_im.getpalette()[:765]
    for i in range(0, 765, 3):                              # near-white entries are the page: make them white
        if min(pal[i:i + 3]) >= 240:
            pal[i:i + 3] = [255, 255, 255]
    pal_im.putpalette(pal)
    q = [h.quantize(palette=pal_im, dither=Image.Dither.NONE) for h in half]
    q[0].save(OUT / f"d1-s3-epochs-{name}.gif", save_all=True, append_images=q[1:],
              duration=[d for _, d in frames], optimize=False, disposal=1)


if __name__ == "__main__":
    print("best epoch", BEST, "stop", STOP)
    s0 = draw(0, 0)
    # 1: the batches of epoch 1, one step each
    batch_frames = [(s0, 500)]
    for k in range(NB):
        batch_frames.append((draw((k + 1) / NB, 0, cur_batch=k), 700 if k < NB - 1 else 1500))
    s1 = draw(1.0, 0)
    batch_frames.append((s1, 1000))
    # 2: one full pass = an epoch
    s2 = draw(1.0, 1, bracket=True, band=True, cur_epoch=1)
    # 3: epochs as chunks, until the stopping criterion
    kw = dict(bracket=True, repeat_note=True)
    ep_frames = [(draw(1.0, 1, **kw, cur_epoch=1), 600)]
    for e in range(2, STOP + 1):
        pat = max(0, e - BEST)
        ep_frames.append((draw(float(e), e, **kw, cur_epoch=e, patience=pat), 900 if pat else 650))
    s3 = draw(float(STOP), STOP, **kw, patience=PATIENCE, stopped=True, overfit=True)
    ep_frames.append((s3, 1500))
    # 4: back to the best epoch
    s4 = draw(float(STOP), STOP, **kw, patience=PATIENCE, stopped=True, overfit=True, best=True)

    x0, y0, x1, y1 = ink_box([s0, s1, s2, s3, s4] + [f for f, _ in batch_frames + ep_frames])
    x1 -= (x1 - x0) % 2; y1 -= (y1 - y0) % 2                # even, so the half-size GIFs keep the aspect exactly
    box = (x0, y0, x1, y1)
    print("canvas", box, x1 - x0, "x", y1 - y0)
    for im, name in [(s0, "0-start"), (s1, "1-batches"), (s2, "2-epoch"), (s3, "3-epochs"), (s4, "4-best")]:
        save_png(im.crop(box), name)
    save_gif([(f.crop(box), d) for f, d in batch_frames], "1-batches")
    save_gif([(f.crop(box), d) for f, d in ep_frames], "3-epochs")
    print("wrote", OUT / "d1-s3-epochs-*")
