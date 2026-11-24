"""d2-s5-flatten-sequence-dims: d2-s5-flatten-sequence (Problem #1 / #2 of S5) redrawn with longer token vectors,
no numbers in X (shading only) and no sentence inside the figure (it is slide text now).
  -d5-2, -d8-2, -d10-2   mock-ups of frame 2 (the sixth token, no weights) at d = 5, 8, 10, to compare
  -1 .. -3               the click frames at the chosen d (D_CHOSEN)
  -2-ring                frame 2 with a red ring round the new position (its x block and its missing weights)
  -ring.gif              the ring grows and fades gently, as the rings of Day 1 S3's 'every factor is already available'
The original script is unchanged; this one sets its layout globals and reuses its drawing functions."""
import importlib.util
import io
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
from PIL import Image

D_CHOSEN = 10
RING = "#ef7f7a"


def load(D):
    spec = importlib.util.spec_from_file_location(f"fl{D}", os.path.join(HERE, "d2-s5-flatten-sequence.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rng = np.random.default_rng(20 + D)
    m.D = D
    m.EMB = {w: np.round(rng.uniform(-0.9, 0.9, D), 1) for w in m.EMB}
    m.WV = rng.uniform(0.25, 0.9, 5 * D)
    m.S = int((1380 / 6 - m.GB) / D)
    m.PITCH = D * m.S + m.GB
    m.UX = m.XB + (5 * m.PITCH - m.GB) / 2
    m.XL = m.XB + 6 * m.PITCH + 20
    m.SMW = max(22, int(300 / D))

    def matrix(c, words):
        for i, w in enumerate(words):
            for j, v in enumerate(m.EMB[w]):
                c.ax.add_patch(Rectangle((m.XM + j * m.SMW, m.YM + i * m.SMH), m.SMW, m.SMH, fc=m.grey(v),
                                         ec="#8a8a8a", lw=1.4, zorder=3))
            c.text(m.XM - 16, m.YM + (i + 0.5) * m.SMH, rf"$\mathrm{{{w}}}$", fs=19, ha="right", color=m.INK)
        c.ax.add_patch(Rectangle((m.XM, m.YM), D * m.SMW, len(words) * m.SMH, fc="none", ec=m.INK, lw=3.0, zorder=4))
        c.text(m.XM + D * m.SMW / 2, m.YM + len(words) * m.SMH + 40, rf"$X\ \ (T \times d = {len(words)} \times {D})$",
               fs=21, color=m.INK)
    m.matrix = matrix
    return m


def clean(m, c):
    for t in list(c.ax.texts):
        x, y = t.get_position()
        s = t.get_text()
        if abs(y - 905) < 1:                                   # the sentence under the figure: slide text now
            t.remove()
        elif "15 \\times 1" in s:
            t.set_text(rf"$w\ \ ({5 * m.D} \times 1)$")
    return c


def draw(m, k, ring=None):
    c = clean(m, m.draw(k))
    if ring is not None:
        a, grow = ring
        x6 = m.block_x(5)
        pad = 18 + grow
        c.ax.add_patch(FancyBboxPatch((x6 - pad, m.YW - pad), m.D * m.S + 2 * pad, m.YX + m.S - m.YW + 2 * pad,
                                      boxstyle="round,pad=0,rounding_size=16", fc="none", ec=RING, lw=5,
                                      alpha=a, zorder=9))
    return c


def png(c, dpi=90):
    buf = io.BytesIO()
    c.fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(c.fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    for D in (5, 8, 10):
        m = load(D)
        draw(m, 2).fig.savefig(f"{HERE}/d2-s5-flatten-sequence-dims-d{D}-2.png", dpi=200, facecolor="white")
        plt.close("all")
    m = load(D_CHOSEN)
    for k in (1, 2, 3):
        draw(m, k).fig.savefig(f"{HERE}/d2-s5-flatten-sequence-dims-{k}.png", dpi=250, facecolor="white")
        plt.close("all")
    draw(m, 2, ring=(1.0, 0)).fig.savefig(f"{HERE}/d2-s5-flatten-sequence-dims-2-ring.png", dpi=250, facecolor="white")
    plt.close("all")
    frames, durs = [], []
    for a, g in [(0.0, 0)] + [(t, 14 * t) for t in np.linspace(0.15, 1, 7)] + [(1 - t, 14) for t in np.linspace(0, .85, 6)]:
        frames.append(png(draw(m, 2, ring=(a, g)))); durs.append(110)
    durs[0] = 900
    durs[7] = 900
    q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(f"{HERE}/d2-s5-flatten-sequence-dims-ring.gif", save_all=True, append_images=q[1:], duration=durs,
              loop=0, optimize=True)
