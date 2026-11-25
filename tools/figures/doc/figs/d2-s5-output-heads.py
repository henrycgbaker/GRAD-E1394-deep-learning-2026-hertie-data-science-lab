"""d2-s5-output-heads: 'Same state, different heads' for sequences, built on Day 1 S2's three-heads figure
(s2-three-heads-steps.py) as a template: three panels, the same body in each (here a recurrent layer: the token
x_t in, the state h_t with its loop back from h_{t-1}), a different head on top. The head's width and its
activation follow from what each output is:
  regression       width 1, identity   y-hat_t in R            e.g. next hour's electricity demand (GW)
  yes/no           width 1, sigmoid    P(y = 1)                e.g. is the review positive? (read at the last step)
  one of K         width K, softmax    p_1 .. p_K (sum = 1)    e.g. the next word: K = V, one probability per word
Colours as Day 2's stage figures: x_t -> h_t weights blue, the loop terracotta, the head (W_hy) ochre,
activations red. Frames (one GIF): 0 everything; 1 the body only (the same h_t in all three); 2, 3, 4 one head
each. Run: python d2-s5-output-heads.py [outdir]"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from nn_style import Canvas, EDGE, BLUE, TERRA, OCHRE
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
ACT, GH, MUTED = "#b3302f", "#d9d9d9", "#8a8a8a"
NAME = "d2-s5-output-heads"

PANELS = [  # cx, title, width (output units), squash, output, example
    (360, r"Regression", 1, None, r"$\hat{y}_t \in \mathbb{R}$", r"next hour's demand (GW)"),
    (1050, r"Binary\ classification", 1, "sigmoid", r"$P(y = 1)$", r"is the review positive?"),
    (1740, r"Multi-class\ classification", 3, "softmax", r"$p_1 \dots p_K\ \ (\mathrm{sum} = 1)$", r"the next word (K = V)")]
WIDTH = {1: r"$\mathrm{width}\ 1$", 3: r"$\mathrm{width}\ K$"}


def heads(lit, stem):
    """lit: set of panel indices whose head is drawn in colour; 'body' in lit lights the bodies."""
    c = Canvas(2120, 1120)
    R = 34
    body = "body" in lit
    for p, (cx, title, k, squash, out, ex) in enumerate(PANELS):
        head = p in lit
        col = lambda on, c_: c_ if on else GH                                 # noqa: E731
        xin = [cx - 120, cx, cx + 120]
        xh = [cx - 195, cx - 65, cx + 65, cx + 195]
        xo = [cx] if k == 1 else [cx - 160, cx, cx + 160]
        Yi, Yh, Yo = 940, 680, 410
        for a in xin:
            for b in xh:
                c.arrow((a, Yi), (b, Yh), R, R, color=col(body, BLUE), lw=2.2, head=16)
        for a in xh:
            for b in xo:
                c.arrow((a, Yh), (b, Yo), R, R, color=col(head, OCHRE), lw=2.6, head=18)
        # the recurrent input: h_{t-1} from the right into h_t (terracotta)
        c.arrow((xh[-1] + 85, Yh + 95), (xh[-1], Yh), 0, R + 2, color=col(body, TERRA), lw=2.8, head=18)
        c.text(xh[-1] + 80, Yh + 135, r"$\mathbf{h}_{t-1}$", fs=22, color=col(body, TERRA))
        for a in xin:
            c.node((a, Yi), R, lw=4, ec=col(body, EDGE))
        for a in xh:
            c.node((a, Yh), R, icon="tanh", lw=4, ec=col(body, EDGE), icon_color=col(body, ACT))
        for a in xo:
            ic = {"sigmoid": "sigmoid", "softmax": "exp", None: "identity"}[squash]
            c.node((a, Yo), R + 6, icon=ic, lw=4.5, ec=col(head, OCHRE), icon_color=col(head, ACT))
        if k > 1:
            c.text(cx + 80, Yo, r"$\cdots$", fs=22, color=col(head, EDGE))
        c.text(xin[0] - 70, Yi, r"$\mathbf{x}_t$", fs=26, color=col(body, EDGE), ha="right")
        c.text(xh[0] - 70, Yh, r"$\mathbf{h}_t$", fs=26, color=col(body, EDGE), ha="right")
        lab = {None: r"$\mathrm{identity}$", "sigmoid": r"$\mathrm{sigmoid}\ \sigma$", "softmax": r"$\mathrm{softmax}$"}
        c.text(cx, Yo - 85, lab[squash] + r"$,\ $" + WIDTH[k], fs=24, color=col(head, OCHRE))
        c.text(cx, Yo - 150, out, fs=28, color=col(head, EDGE))
        # (examples removed from the figure: they live in the slide text)
        ttl = "-".join(rf"$\mathbf{{{part}}}$" for part in title.split("-"))   # a real hyphen, not a maths minus
        c.text(cx, 60, ttl, fs=29, color=col(head or lit == {"body"}, EDGE), fontweight="bold")
    for xd in (705, 1395):
        c.ax.plot([xd, xd], [120, 1010], ls=(0, (2, 4)), color="#cccccc", lw=2)
    c.save(stem, OUT)
    return os.path.join(OUT, stem + ".png")


if __name__ == "__main__":
    FRAMES = [{"body", 0, 1, 2}, {"body"}, {"body", 0}, {"body", 1}, {"body", 2}]
    paths = [heads(on, f"{NAME}-{i}") for i, on in enumerate(FRAMES)]
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims[0].save(os.path.join(OUT, f"{NAME}.gif"), save_all=True, append_images=ims[1:],
                duration=[2500, 2000, 2200, 2200, 3000], loop=0)
    print("wrote", paths)
