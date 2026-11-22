"""S7 LLMs: what the numbers on a model card mean - parameters, training tokens, context length.

Every number below was checked against the model card or paper (fetched 2026-11-22):
  LLaMA 7B          6.7B params, 1.0T tokens             LLaMA paper, Touvron et al. 2023, Table 2 (arXiv 2302.13971)
                    (context not stated on the checked page, so LLaMA is left out of the context panel)
  Llama 2 7B / 70B  7B / 70B, 2.0T tokens, 4k context    huggingface.co/meta-llama/Llama-2-7b model card table
  Llama 3 8B        8B, 15T+ tokens, 8k context           huggingface.co/meta-llama/Meta-Llama-3-8B model card
  Llama 3.1 405B    405B, 15T+ tokens, 128k context       huggingface.co/meta-llama/Llama-3.1-405B model card
  Gemma 2 2B / 27B  2T / 13T tokens, 8192 context         Gemma 2 report (arXiv 2408.00118), section 3; sizes as named
  OLMo 2 7B         7B, 4T tokens, 4096 context           huggingface.co/allenai/OLMo-2-1124-7B model card
  Qwen3 0.6B / 32B  0.6B / 32B, 36T tokens (all sizes), 32K / 128K context
                                                          Qwen3 technical report (arXiv 2505.09388) sections 3.1-3.2
  DeepSeek-V3       671B total (37B active per token), 14.8T tokens, 128K context
                                                          huggingface.co/deepseek-ai/DeepSeek-V3 model card
  Chinchilla        70B, 1.4T tokens (closed; the "about 20 tokens per parameter" reference)
                                                          Hoffmann et al. 2022 (arXiv 2203.15556), introduction
"15T+" is plotted at 15T. Gemma 2 2B is plotted at its nominal 2B. Years are release years.

Frames: 1 one model card read out  2 parameters against training tokens  3 the 20-tokens-per-parameter line
4 context lengths. Outputs: d2-s7-llm-scale-1.png ... -4.png, .gif, static .png/.svg (= last frame)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from matplotlib.patches import Rectangle
from d2_s7_llm_common import Canvas, BLUE, INK, MUTED, GHOST, txt, rbox, progress, render, tint

NAME = "d2-s7-llm-scale"
B, T = 1e9, 1e12
# name, params, tokens, context (None = not plotted), year, label offset (dx, dy) in layout units, ha
MODELS = [
    ("LLaMA 7B", 6.7 * B, 1.0 * T, None, 2023, (24, 26), "left"),
    ("Llama 2 7B", 7 * B, 2.0 * T, 4096, 2023, (24, 30), "left"),
    ("Llama 2 70B", 70 * B, 2.0 * T, 4096, 2023, (-20, -36), "right"),
    ("Gemma 2 2B", 2 * B, 2.0 * T, 8192, 2024, (-24, 0), "right"),
    ("OLMo 2 7B", 7 * B, 4.0 * T, 4096, 2024, (24, 4), "left"),
    ("Gemma 2 27B", 27 * B, 13 * T, 8192, 2024, (22, 30), "left"),
    ("Llama 3 8B", 8 * B, 15 * T, 8192, 2024, (-24, 0), "right"),
    ("Llama 3.1 405B", 405 * B, 15 * T, 131072, 2024, (-26, -30), "right"),
    ("DeepSeek-V3", 671 * B, 14.8 * T, 131072, 2024, (0, 52), "center"),
    ("Qwen3 0.6B", 0.6 * B, 36 * T, 32768, 2025, (24, 0), "left"),
    ("Qwen3 32B", 32 * B, 36 * T, 131072, 2025, (24, 0), "left"),
]
CHIN = ("Chinchilla (closed)", 70 * B, 1.4 * T)
assert abs(CHIN[2] / CHIN[1] - 20) < 1e-9

CW, CH = 2800, 1520
AX0, AX1, AY0, AY1 = 300, 1640, 1170, 230          # plot area: x left/right, y bottom/top (y grows down)
LP0, LP1 = np.log10(0.3 * B), np.log10(1500 * B)
LT0, LT1 = np.log10(0.1 * T), np.log10(80 * T)


def X(p):
    return AX0 + (np.log10(p) - LP0) / (LP1 - LP0) * (AX1 - AX0)


def Y(t):
    return AY0 - (np.log10(t) - LT0) / (LT1 - LT0) * (AY0 - AY1)


def ycol(year):
    return tint(BLUE, {2023: 0.35, 2024: 0.65, 2025: 1.0}[year])


def axes(c):
    c.ax.plot([AX0, AX1 + 30], [AY0, AY0], color=INK, lw=2.6, zorder=2)
    c.ax.plot([AX0, AX0], [AY0, AY1 - 30], color=INK, lw=2.6, zorder=2)
    for p, lab in [(1 * B, "1B"), (10 * B, "10B"), (100 * B, "100B"), (1000 * B, "1,000B")]:
        c.ax.plot([X(p)] * 2, [AY0, AY0 + 14], color=INK, lw=2, zorder=2)
        c.ax.plot([X(p)] * 2, [AY0, AY1], color="#eeeeee", lw=1.4, zorder=1)
        txt(c, X(p), AY0 + 46, lab, fs=22, color="#555555")
    for t, lab in [(0.1 * T, "0.1T"), (1 * T, "1T"), (10 * T, "10T")]:
        c.ax.plot([AX0 - 14, AX0], [Y(t)] * 2, color=INK, lw=2, zorder=2)
        c.ax.plot([AX0, AX1], [Y(t)] * 2, color="#eeeeee", lw=1.4, zorder=1)
        txt(c, AX0 - 26, Y(t), lab, fs=22, ha="right", color="#555555")
    txt(c, (AX0 + AX1) / 2, AY0 + 100, "parameters (log scale)", fs=24)
    txt(c, AX0 - 150, (AY0 + AY1) / 2, "training tokens (log scale)", fs=24, rotation=90)


def card(c, x0, y0, w, h):
    rbox(c, x0, y0, w, h, ec="#8a8a8a", fc="white", lw=3, r=20, z=2)
    txt(c, x0 + 40, y0 + 55, "Llama 3 8B, model card", fs=27, ha="left")
    rows = [("parameters", "8B", "numbers in the weight matrices;",
             r"in 16 bit: $8 \times 10^9 \times 2$ bytes $= 16$ GB"),
            ("training tokens", "15T+", "tokens read in pretraining;", "about 1,900 per parameter"),
            ("context length", "8k", "tokens it can read at once,", "prompt and answer together")]
    for n, (k, v, a, b) in enumerate(rows):
        y = y0 + 135 + n * 175
        txt(c, x0 + 40, y, k, fs=24, ha="left", color=MUTED)
        txt(c, x0 + 410, y, v, fs=30, ha="left", color=BLUE)
        txt(c, x0 + 40, y + 46, a, fs=21, ha="left", color=INK)
        txt(c, x0 + 40, y + 84, b, fs=21, ha="left", color=INK)


def context_panel(c, x0, y0):
    """Horizontal bars, log scale 1k ... 128k."""
    rows = sorted([m for m in MODELS if m[3]], key=lambda m: (m[3], m[1]))
    L0, L1 = np.log10(1024), np.log10(131072)
    W, rh = 540, 46
    xb = x0 + 250
    XC = lambda v: xb + (np.log10(v) - L0) / (L1 - L0) * W                  # noqa: E731
    txt(c, x0, y0 - 70, "context length, tokens (log scale)", fs=24, ha="left")
    for v, lab in [(1024, "1k"), (4096, "4k"), (16384, "16k"), (131072, "128k")]:
        c.ax.plot([XC(v)] * 2, [y0 - 22, y0 + len(rows) * rh - 10], color="#eeeeee", lw=1.4, zorder=1)
        txt(c, XC(v), y0 + len(rows) * rh + 18, lab, fs=20, color="#555555")
    for i, (name, p, t, ctx, yr, *_ ) in enumerate(rows):
        y = y0 + i * rh
        c.ax.add_patch(Rectangle((xb, y - 15), XC(ctx) - xb, 30, fc=ycol(yr), ec="none", zorder=3))
        txt(c, xb - 14, y, name, fs=20, ha="right", color="#333333")


def draw(k):
    c = Canvas(CW, CH)
    c.fig.canvas.draw()
    txt(c, 60, 80, "what the numbers on a model card mean", fs=34, ha="left")
    axes(c)

    if k >= 2:                                         # tokens = 20 x parameters
        ps = np.array([5 * B, 1500 * B])
        c.ax.plot([X(p) for p in ps], [Y(20 * p) for p in ps], color="#8a8a8a", lw=2.6, ls=(0, (6, 4)), zorder=2)
        txt(c, X(9 * B), Y(0.14 * T), "20 tokens per parameter (2022)", fs=20, ha="left", color="#6a6a6a")
        c.ax.add_patch(Rectangle((X(CHIN[1]) - 11, Y(CHIN[2]) - 11), 22, 22, fc="white", ec="#6a6a6a", lw=2.6,
                                 zorder=4))
        txt(c, X(CHIN[1]) + 24, Y(CHIN[2]) + 30, CHIN[0], fs=20, ha="left", color="#6a6a6a")
        txt(c, X(0.6 * B) + 24, Y(36 * T) + 40, "60,000 tokens per parameter", fs=19, ha="left", color=MUTED)
        txt(c, X(0.42 * B), Y(7 * T), "above the line: trained far past", fs=19, ha="left", color=MUTED)
        txt(c, X(0.42 * B), Y(7 * T) + 35, "the 2022 rule of thumb", fs=19, ha="left", color=MUTED)

    for name, p, t, ctx, yr, (dx, dy), ha in MODELS:
        if k == 0 and name != "Llama 3 8B":
            continue
        hot = name == "Llama 3 8B" and k == 0
        r = 15 if hot else 12
        c.ax.add_patch(__import__("matplotlib").patches.Circle((X(p), Y(t)), r, fc=ycol(yr),
                                                               ec=INK if hot else "white", lw=3 if hot else 1.5,
                                                               zorder=5))
        txt(c, X(p) + dx, Y(t) + dy, name, fs=21, ha=ha, color=INK if hot or k >= 1 else MUTED)
    if k >= 1:
        txt(c, AX1 - 10, AY0 - 150, "DeepSeek-V3: 671B in total,", fs=19, ha="right", color=MUTED)
        txt(c, AX1 - 10, AY0 - 115, "37B used per token", fs=19, ha="right", color=MUTED)
        for n, (yr, lab) in enumerate([(2023, "2023"), (2024, "2024"), (2025, "2025")]):
            xx = AX1 - 330 + n * 120
            c.ax.add_patch(__import__("matplotlib").patches.Circle((xx, Y(60 * T)), 12, fc=ycol(yr), ec="white",
                                                                   zorder=5))
            txt(c, xx + 22, Y(60 * T), lab, fs=19, ha="left", color=MUTED)

    card(c, 1830, 130, 920, 640)
    if k >= 3:
        context_panel(c, 1880, 900)

    progress(c, k, ["a model card", "parameters and tokens", "20 tokens per parameter", "context length"],
             CW, CH, w=520)
    return c


if __name__ == "__main__":
    render(NAME, draw, list(range(4)), [3000] * 4)
    for name, p, t, *_ in MODELS:
        print(f"{name:16s} {t / p:9.0f} tokens per parameter")
