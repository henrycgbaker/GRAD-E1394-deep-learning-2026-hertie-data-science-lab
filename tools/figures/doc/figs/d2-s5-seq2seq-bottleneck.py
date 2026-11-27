"""S5 Limit #3 (Henry, 2026-11-26): the bottleneck frame of d2-s5-seq2seq-run (imported, same numbers), reversed:
the encoder and the context c are drawn in full, c ringed in red ('the bottleneck'); the decoder is greyed out
(it cannot start until c exists). No formula panel, no p_t bubble. Writes d2-s5-seq2seq-bottleneck.png/.svg."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("s2s", os.path.join(HERE, "d2-s5-seq2seq-run.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

NAME = "d2-s5-seq2seq-bottleneck"
GREY_T = "#b8b8b8"


def draw():
    c = m.Canvas(m.CW, m.CH)
    c.fig.canvas.draw()
    # ---- encoder, in full
    m.strip(c, m.X0, m.Y_S, m.H[0], muted=True)
    c.text(m.X0, m.Y_S + 52, r"$h_0 = 0$", fs=20, color=m.MUTED)
    prev = m.X0
    for t in range(5):
        x = m.XE[t]
        c.text(x, m.Y_IN, m.tok(m.SRC[t]), fs=22, color=m.INK)
        m.arr(c, (x, m.Y_IN - 30), (x, m.Y_S + m.SC / 2 + 6), m.BLUE)
        m.arr(c, (prev + 2 * m.SC + 4, m.Y_S), (x - 2 * m.SC - 6, m.Y_S), m.TERRA)
        m.strip(c, x, m.Y_S, m.H[t + 1])
        c.text(x - 2 * m.SC + 2, m.Y_S - 46, rf"$h_{t + 1}$", fs=22, ha="left", color=m.INK)
        prev = x
    c.text((m.XE[0] + m.XE[-1]) / 2, m.Y_CAP, r"$\mathrm{encoder\ reads\ the\ source}$", fs=24, color=m.MUTED)
    # ---- context + the bottleneck
    m.arr(c, (m.XE[-1] + 2 * m.SC + 4, m.Y_S), (m.XC - 2 * m.SCC - 6, m.Y_S), m.TERRA)
    m.strip(c, m.XC, m.Y_S, m.C, S=m.SCC, numbers=True, fs=16)
    c.text(m.XC, m.Y_S - m.SCC / 2 - 48, r"$c = h_5$", fs=26, color=m.INK)
    c.text(m.XC, m.Y_S + m.SCC / 2 + 34, r"$\mathrm{context}$", fs=22, color=m.MUTED)
    m.bottleneck(c)
    # ---- decoder, greyed out
    c.text((m.XD[0] + m.XD[-1]) / 2, m.Y_CAP, r"$\mathrm{decoder\ writes,\ one\ word\ at\ a\ time}$", fs=24,
           color=GREY_T)
    prev, prev_r = m.XC, 2 * m.SCC
    for t in range(7):
        x = m.XD[t]
        inp = "<bos>" if t == 0 else m.TGT[t - 1]
        c.text(x, m.Y_IN, m.tok(inp), fs=23, color=GREY_T)
        m.arr(c, (x, m.Y_IN - 30), (x, m.Y_S + m.SC / 2 + 6), m.tint(m.BLUE, 0.35))
        m.arr(c, (prev + prev_r + 4, m.Y_S), (x - 2 * m.SC - 6, m.Y_S), m.tint(m.TERRA, 0.35))
        m.strip(c, x, m.Y_S, m.S_[t + 1], muted=True)
        c.text(x - 2 * m.SC + 2, m.Y_S - 46, rf"$s_{t + 1}$", fs=22, ha="left", color=GREY_T)
        m.arr(c, (x, m.Y_S - m.SC / 2 - 6), (x, m.Y_OUT + 30), m.tint(m.OCHRE, 0.35))
        c.text(x, m.Y_OUT, m.tok(m.TGT[t]), fs=24, color=GREY_T)
        if t > 0:
            m.arr(c, (m.XD[t - 1] + 20, m.Y_OUT + 28), (x - 20, m.Y_IN - 32), "#dddddd", lw=2.4, head=20, z=4)
        prev, prev_r = x, 2 * m.SC
    c.ax.set_ylim(m.Y_CAP + 60, m.Y_OUT - 60)          # crop: no formula panel, no bubble
    c.fig.set_size_inches(m.CW / 150, (m.Y_CAP + 60 - (m.Y_OUT - 60)) / 150)
    return c


if __name__ == "__main__":
    draw().save(NAME, m.OUT, png_dpi=250)
