"""s2-collapse-anim: why two linear layers collapse, shown geometrically (2 -> 2 -> 2 for visibility).
Left: no activation. Grid -> x W1 + b1 -> (nothing) -> x W2 + b2: every grid line stays straight and parallel,
      and the result is exactly the single layer x(W1 W2) + (b1 W2 + b2) (dashed overlay at the end).
Right: sigmoid between the layers: the grid bends, and no single matrix can undo / reproduce that.
Outputs: s2-collapse-anim.gif (doc) and key-frame PNGs s2-collapse-k1..k4.png (Quarto click-through)."""
import sys, os
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from nn_style import BLUE, TEAL
RED = "#b3302f"; GREYL = "#9aa3ab"
matplotlib.rcParams["mathtext.fontset"] = "cm"
D = os.path.dirname(os.path.abspath(__file__)); FR = os.path.join(D, "_collapse_frames")

W1 = np.array([[1.6, 0.9], [-0.7, 1.4]]); b1 = np.array([0.2, -0.3])
W2 = np.array([[1.1, -0.6], [0.5, 1.2]]); b2 = np.array([0.1, 0.2])
sig = lambda z: 1 / (1 + np.exp(-z))
S = 3.0   # scale of the second-stage inputs so the right panel stays comparable
t = np.linspace(-1.5, 1.5, 241)
lines = [np.c_[t, np.full_like(t, v)] for v in np.linspace(-1.5, 1.5, 11)] + \
        [np.c_[np.full_like(t, v), t] for v in np.linspace(-1.5, 1.5, 11)]
rng = np.random.default_rng(4)
P = rng.uniform(-1.3, 1.3, size=(40, 2)); cls = (np.linalg.norm(P, axis=1) < 0.8).astype(int)

def stages(X, act):
    z1 = X @ W1 + b1
    h1 = (sig(z1) - 0.5) * 2 * S if act else z1        # centred sigmoid, rescaled, so both panels share a scale
    out = h1 @ W2 + b2
    return [X, z1, h1, out]

TITLES = [r"$\mathrm{input}\ \mathbf{x}$", r"$\mathrm{layer\ 1:}\ \mathbf{x}W^{(1)}+\mathbf{b}^{(1)}$",
          r"$\mathrm{activation}\ g$", r"$\mathrm{layer\ 2:}\ \mathbf{h}^{(1)}W^{(2)}+\mathbf{b}^{(2)}$"]

def draw(ax, k, s, act, overlay=False):
    for L in lines:
        st = stages(L, act); A = st[k] + s * (st[k + 1] - st[k]) if k < 3 else st[3]
        ax.plot(A[:, 0], A[:, 1], color=GREYL, lw=1.3, zorder=1)
    st = stages(P, act); A = st[k] + s * (st[k + 1] - st[k]) if k < 3 else st[3]
    for p, c_ in zip(A, cls):
        ax.plot(*p, "^" if c_ else "o", ms=9, mfc="white", mec=RED if c_ else BLUE, mew=2.2, zorder=4)
    if overlay:
        Wc, bc = W1 @ W2, b1 @ W2 + b2
        for L in lines:
            A = L @ Wc + bc
            ax.plot(A[:, 0], A[:, 1], color=TEAL, lw=2.4, ls=(0, (5, 3)), zorder=2)
    ax.set_xlim(-4.6, 4.6); ax.set_ylim(-4.6, 4.6); ax.set_aspect("equal"); ax.axis("off")

def frame(k, s, label_k, overlay=False):
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.6), dpi=110)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.04, wspace=0.08)
    for ax, act, head in ((axs[0], False, r"$\mathrm{no\ activation:}\ g(z)=z$"),
                          (axs[1], True, r"$\mathrm{with\ activation:}\ g = \mathrm{sigmoid}$")):
        draw(ax, k, s, act, overlay and not act)
        ax.set_title(head, fontsize=24, pad=12)
    fig.text(0.5, 0.93, TITLES[label_k], fontsize=26, ha="center")
    if overlay:
        fig.text(0.26, 0.06, r"$\mathrm{dashed:\ ONE\ layer}\ \mathbf{x}(W^{(1)}W^{(2)}) + (\mathbf{b}^{(1)}W^{(2)}+\mathbf{b}^{(2)})$",
                 fontsize=17, ha="center", color=TEAL)
        fig.text(0.74, 0.06, r"$\mathrm{bent:\ no\ single\ matrix\ does\ this}$", fontsize=17, ha="center", color="#555555")
    fig.canvas.draw()
    im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig); return im

frames, durs, keys = [], [], []
ease = lambda u: 0.5 - 0.5 * np.cos(np.pi * u)
for k in range(3):
    im = frame(k, 0, k); frames.append(im); durs.append(1400); keys.append(im)
    for u in np.linspace(0, 1, 14)[1:]:
        frames.append(frame(k, ease(u), k + 1)); durs.append(70)
im = frame(3, 0, 3); frames.append(im); durs.append(1600)
im = frame(3, 0, 3, overlay=True); frames.append(im); durs.append(3500); keys.append(im)
q = [f.quantize(colors=96, method=Image.MEDIANCUT) for f in frames]
q[0].save(os.path.join(D, "s2-collapse-anim.gif"), save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
for i, im in enumerate(keys, 1):
    im.save(os.path.join(D, f"s2-collapse-k{i}.png"))
print(len(frames), os.path.getsize(os.path.join(D, "s2-collapse-anim.gif")) // 1024, "KB")
