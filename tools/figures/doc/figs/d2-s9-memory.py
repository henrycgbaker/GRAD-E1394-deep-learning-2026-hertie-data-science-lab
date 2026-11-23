"""S9 LLMs in use: fine-tuning, full versus parameter-efficient. What has to fit on the GPU for a 7B model.

Stacked horizontal bars of GPU memory, before activations, frozen weights grey and trained parts BLUE (the d2-s7
LoRA colours), with a dashed line at 24 GB, one consumer GPU.

Assumptions, stated on the figure and computed below:
  * 7e9 parameters; every number stored in 16 bit (2 bytes), as the session's memory table; GB = 1e9 bytes.
  * full fine-tuning: weights 2 B + gradients 2 B + Adam's two moments 2 x 2 B = 8 B per parameter
    -> 14 + 14 + 28 = 56 GB. (Standard mixed precision keeps a 32-bit master copy and 32-bit Adam moments:
    16 B per parameter, about 112 GB; given as a footnote, as in the session's fold.)
  * LoRA: the 16-bit weights frozen (14 GB, no gradients, no Adam states) plus adapters of 0.2% of the weights
    (the share Dettmers et al. 2023 call "commonly used"), each adapter number with its own gradient and two
    Adam moments at 2 B each: 0.002 x 7e9 x 8 B = 0.11 GB. Total about 14 GB.
  * QLoRA: the frozen base stored in 4 bit. Dettmers, Pagnoni, Holtzman & Zettlemoyer (2023), "QLoRA:
    Efficient Finetuning of Quantized LLMs", NeurIPS 2023, arXiv:2305.14314, Section 2 ("Memory Requirement of
    Parameter-Efficient Finetuning"): for a 7B LLaMA model "the 4-bit base model consumes 5,048 MB of memory"
    (verified against the arXiv HTML, 2026-11-23); the same paragraph gives 26 MB for the LoRA parameters.
    Base 5.048 GB + the same 0.11 GB of adapters -> about 5 GB.

Frames: 1 full fine-tuning (56 GB, past the 24 GB line)  2 + LoRA (about 14 GB)  3 + QLoRA (about 5 GB).
Outputs: d2-s9-memory-1.png ... -3.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from matplotlib.patches import Rectangle
from d2_s7_llm_common import Canvas, INK, MUTED, BLUE, BF, txt, arr, progress, render, tint

NAME = "d2-s9-memory"
P = 7e9
B16 = 2                                         # bytes per 16-bit number
GB = 1e9
W16 = P * B16 / GB                              # 14 GB of weights
GRAD = P * B16 / GB                             # 14 GB of gradients
ADAM = P * 2 * B16 / GB                         # 28 GB: two moments per weight
ADAPT = 0.002 * P * (B16 + B16 + 2 * B16) / GB  # adapters + gradients + Adam: 0.11 GB
Q4 = 5.048                                      # QLoRA 4-bit 7B base, measured (Dettmers et al. 2023, Sec. 2)
FULL, LORA, QLORA = W16 + GRAD + ADAM, W16 + ADAPT, Q4 + ADAPT
assert (W16, GRAD, ADAM, FULL) == (14, 14, 28, 56)
assert abs(ADAPT - 0.112) < 1e-9
GPU = 24
WB = dict(fc="white", ec="none", pad=3)         # text sits on top of the 24 GB line

CW, CH = 2400, 1340
XA, XB, GMAX = 590, 2230, 60                    # axis: 0 .. 60 GB
YR = [330, 590, 850]                            # bar centres
BH = 112
STEPS = ["full fine-tuning", "LoRA", "QLoRA"]


def xg(v):
    return XA + v / GMAX * (XB - XA)


def seg(c, x0, x1, y, fc, label=None, lcol=INK, hatch=None, ec="white", box=False):
    c.ax.add_patch(Rectangle((x0, y - BH / 2), max(x1 - x0, 7), BH, fc=fc, ec=ec, lw=2.4, hatch=hatch, zorder=3))
    if label:
        txt(c, (x0 + x1) / 2, y, label, fs=24, color=lcol, bbox=dict(fc=fc, ec="none", pad=7) if box else None)


def name(c, k, title, sub):
    txt(c, 40, YR[k] - 22, title, fs=28, ha="left", fam=BF)
    txt(c, 40, YR[k] + 26, sub, fs=22, ha="left", color=MUTED)


def adapters(c, x, y, k):
    """The trained sliver: adapters with their gradients and Adam states, pointed at from below."""
    c.ax.add_patch(Rectangle((x, y - BH / 2), 9, BH, fc=BLUE, ec="none", zorder=4))
    arr(c, (x + 4, y + BH / 2 + 62), (x + 4, y + BH / 2 + 8), color=BLUE, lw=2.6, head=18)
    txt(c, x + 22, y + BH / 2 + 50, f"trained: adapters + their gradients and Adam states, {ADAPT:.1f} GB",
        fs=21, ha="left", color=BLUE, bbox=WB)


def draw(f):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 40, 62, "fine-tuning a 7B model: what has to fit on the GPU", fs=32, ha="left")
    txt(c, 40, 120, "before activations; every number in 16 bit (2 bytes);  GB = " + r"$10^9$" + " bytes",
        fs=22, ha="left", color=MUTED)

    # axis
    ya = 1025
    c.ax.plot([XA, XB], [ya, ya], color="#9a9a9a", lw=2, zorder=1)
    for v in range(0, GMAX + 1, 10):
        c.ax.plot([xg(v)] * 2, [ya, ya + 12], color="#9a9a9a", lw=2, zorder=1)
        c.ax.plot([xg(v)] * 2, [215, ya], color="#f0f0f0", lw=1.4, zorder=0)
        txt(c, xg(v), ya + 42, f"{v}", fs=22, color="#7a7a7a")
    txt(c, XB + 45, ya + 42, "GB", fs=22, ha="left", color="#7a7a7a")

    # one consumer GPU
    c.ax.plot([xg(GPU)] * 2, [205, ya], color=INK, lw=2.6, ls=(0, (7, 5)), zorder=5)
    txt(c, xg(GPU) + 14, 200, f"one consumer GPU: {GPU} GB", fs=23, ha="left", va="bottom", color=INK)

    # 1 full fine-tuning: every weight trained, plus its gradient and two Adam moments
    y = YR[0]
    name(c, 0, "full", "every weight trained")
    x = [xg(0), xg(W16), xg(W16 + GRAD), xg(FULL)]
    seg(c, x[0], x[1], y, BLUE, f"weights {W16:.0f}", lcol="white")
    seg(c, x[1], x[2], y, tint(BLUE, 0.55), f"gradients {GRAD:.0f}", box=True)
    seg(c, x[2], x[3], y, tint(BLUE, 0.28), f"Adam states (2 per weight) {ADAM:.0f}")
    txt(c, x[3] + 18, y, f"{FULL:.0f} GB", fs=28, ha="left", fam=BF)
    txt(c, XA, y + BH / 2 + 38, r"$7 \times 10^9$" + " weights " + r"$\times\ (2 + 2 + 4)$" + " bytes",
        fs=21, ha="left", color=MUTED, bbox=WB)

    if f >= 2:                                   # 2 LoRA: frozen 16-bit weights + adapters
        y = YR[1]
        name(c, 1, "LoRA", "weights frozen")
        seg(c, xg(0), xg(W16), y, "#cfcfcf", f"frozen weights {W16:.0f}")
        adapters(c, xg(W16), y, 1)
        txt(c, xg(LORA) + 30, y, f"about {LORA:.0f} GB", fs=28, ha="left", fam=BF, bbox=WB)

    if f >= 3:                                   # 3 QLoRA: the frozen base in 4 bit
        y = YR[2]
        name(c, 2, "QLoRA", "frozen, stored in 4 bit")
        seg(c, xg(0), xg(Q4), y, "#e2e2e2", hatch="///", ec="#9a9a9a")
        adapters(c, xg(Q4), y, 2)
        txt(c, xg(QLORA) + 30, y - 22, f"about {QLORA:.0f} GB", fs=28, ha="left", fam=BF)
        txt(c, xg(QLORA) + 30, y + 32, f"4-bit base: {Q4 * 1000:,.0f} MB, measured (Dettmers et al., 2023)",
            fs=21, ha="left", color=MUTED, bbox=WB)

    txt(c, 40, 1170, "with standard mixed precision (32-bit master weights and Adam states), full fine-tuning "
        "needs about 112 GB", fs=21, ha="left", color=MUTED)
    progress(c, f - 1, STEPS, CW, CH, w=500, fs=21, y=CH - 120)
    return c


if __name__ == "__main__":
    render(NAME, draw, [1, 2, 3], 2600, hold=5000)
    print(f"full {FULL} | LoRA {LORA:.2f} | QLoRA {QLORA:.2f} | adapters {ADAPT:.3f} GB")
