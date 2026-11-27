"""S6 variants of three figures drawn for the transformer session, made with those scripts' own draw() functions
(the original scripts and their outputs are unchanged). In every S6 variant the sentence the original writes across
the top of the canvas is dropped (Henry, 2026-11-23: figures hold only the diagram and its labels; the slide text
under the figure says it), and numbers are set a size smaller so they sit inside their cells.
  d2-s6-order-blind-x-1..3.png (+ .gif)     d2-s6-order-blind with "E[ids]" relabelled X (S6 has not introduced the
                                            embedding E) and the P label "P: one vector per position"
  d2-s6-causal-steps-1..9.png               the causal-mask slide, opening on plain self-attention (Henry: "it opens
                                            with just the self-attention -> softmax row by row -> A, then the mask"):
                                            1 the scores S; 2 A = softmax(S), every row uses every word;
                                            3 S + M, A cleared; 4..8 softmax row by row with the mask (the e^s
                                            arithmetic under the row); 9 the lower-triangular A
  d2-s6-causal-mask-trim-1, -2, -8.png      (kept for the record) frames 1, 2 and 8 of d2-s6-causal-mask, bottom cut
  d2-s6-quadratic-cost-trim-1..4.png        d2-s6-quadratic-cost with the empty top and bottom margins cut"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from d2_s6_common import OUT, Canvas, snap, write_gif


def load(stem):
    spec = importlib.util.spec_from_file_location(stem.replace("-", "_"), os.path.join(HERE, f"{stem}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Relabel(Canvas):
    """A Canvas whose text() swaps the transformer-session labels for the S6 ones, drops the sentence written across
    the top of the canvas, and sets numbers and -inf a size smaller."""
    SWAP = {r"$E[\mathrm{ids}]$": r"$X$"}
    SHRINK = True

    def text(self, x, y, s, *a, **kw):
        if y <= 62 and abs(x - self.W / 2) < 2:               # the caption across the top
            return
        s = self.SWAP.get(s, s)
        if s.startswith(r"$P$") and "position" in s and "(" in s:
            s = r"$P$" + r"$\mathrm{:\ one\ vector\ per\ position}$"
        body = s.strip("$")
        if self.SHRINK and s.startswith("$") and (body.replace(".", "").replace("-", "").isdigit() or body == r"-\infty"):
            kw["fs"] = min(kw.get("fs", 30), 17)
        super().text(x, y, s, *a, **kw)


class TopOnly(Relabel):
    SHRINK = False


def crop(c, y0, y1):
    """Keep canvas rows y0..y1 (layout units), same scale."""
    c.ax.set_ylim(y1, y0)
    c.fig.set_size_inches(c.W / 150, (y1 - y0) / 150)
    return c


def causal_steps(cm):
    from d2_s6_common import W, arr, tint
    S, n = cm.S, cm.n

    def nomask(full):
        """2026-11-25 C3 (as d2-s6-causal-mask's a_block): A grey on the nonnegative scale with a plum glow (1b)."""
        from c3_style import block, glow, ACT as C_ACT
        c = Relabel(cm.CW, cm.CH)
        cm.scores(c, masked=False)
        arr(c, (cm.XS + n * S + 40, cm.Y0 + 2.5 * S), (cm.XA - 345, cm.Y0 + 2.5 * S), color=C_ACT, lw=3.6,
            head=26)
        c.text((cm.XS + n * S + cm.XA) / 2 - 90, cm.Y0 + 2.5 * S - 40, W("softmax") + r"$\ $" + W("row by row"),
               fs=22, color=C_ACT)
        if full:
            glow(c, cm.XA, cm.Y0, n * S, n * S, cm.C_A)
        block(c, cm.XA, cm.Y0, cm.A_NOMASK, S=S, prob=True, show=full)
        if full:
            for i in range(n):
                for j in range(n):
                    c.text(cm.XA + (j + .5) * S, cm.Y0 + (i + .5) * S, cm.num(cm.A_NOMASK[i, j], 2), fs=17,
                           color=cm.INK, z=8)
        cm.axes_labels(c, cm.XA, cm.Y0, lift=18)
        c.text(cm.XA + n * S / 2, cm.Y0 + n * S + 52, r"$A = \mathrm{softmax}(S)$", fs=26, color=cm.C_A)
        c.text(cm.XA + n * S / 2, cm.Y0 + n * S + 99, W("rows sum to 1"), fs=21, color=cm.MUTED)
        return c

    frames = [nomask(False), nomask(True)] + [cm.draw(k) for k in range(1, 8)]
    for k, c in enumerate(frames):
        c = crop(c, 100, 1130)
        c.fig.savefig(f"{OUT}/d2-s6-causal-steps-{k + 1}.png", dpi=200, facecolor="white")
        import matplotlib.pyplot as plt
        plt.close(c.fig)


if __name__ == "__main__":
    ob = load("d2-s6-order-blind")
    ob.Canvas = Relabel
    frames = [snap(ob.draw(k), f"d2-s6-order-blind-x-{k + 1}") for k in range(3)]
    write_gif(frames, [3000, 3500, 5000], "d2-s6-order-blind-x.gif")

    cm = load("d2-s6-causal-mask")
    cm.Canvas = Relabel
    _cells = cm.cells
    cm.cells = lambda *a, **k: _cells(*a, **{**k, "fs": min(k.get("fs", 17), 17)})
    causal_steps(cm)
    for k in (0, 1, 7):
        c = cm.draw(k)
        if k == 1:                       # the mask M redrawn larger (the original's is too small to read)
            from matplotlib.patches import Rectangle
            c.ax.add_patch(Rectangle((955, 640), 290, 330, fc="white", ec="none", zorder=20))
            x0, y0, sm = 885, 630, 72
            for i in range(5):
                for j in range(5):
                    f = cm.FUT[i, j]
                    c.ax.add_patch(Rectangle((x0 + j * sm, y0 + i * sm), sm, sm, fc=cm.MASKC if f else "white",
                                             ec="#bdbdbd", lw=1.4, zorder=21))
                    c.text(x0 + (j + .5) * sm, y0 + (i + .5) * sm, r"$-\infty$" if f else r"$0$", fs=16,
                           color="#7a7a7a" if f else cm.INK, z=22)
            c.text(x0 + 2.5 * sm, y0 + 5 * sm + 36, r"$M$", fs=26, z=22)
        c = crop(c, 0, 1060)
        c.fig.savefig(f"{OUT}/d2-s6-causal-mask-trim-{k + 1}.png", dpi=250, facecolor="white")

    qc = load("d2-s6-quadratic-cost")
    qc.Canvas = TopOnly
    for k in range(4):
        c = crop(qc.draw(k), 90, 1225)
        c.fig.savefig(f"{OUT}/d2-s6-quadratic-cost-trim-{k + 1}.png", dpi=250, facecolor="white")
    print("order-blind-x 3, causal-steps 9, causal-mask-trim 3, quadratic-cost-trim 4")
