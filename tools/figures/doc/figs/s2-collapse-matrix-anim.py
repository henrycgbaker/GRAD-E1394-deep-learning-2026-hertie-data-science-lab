"""s2-collapse-matrix-anim: how two layers' W and b become one, in matrices (house matrix style, as s1-linear-collapse).
(x W1 + b1) W2 + b2  ->  x W1 W2 + b1 W2 + b2  ->  W1 W2 multiplied out (row . column, cell by cell) = one 4x2 W
->  b1 W2 + b2 = one 1x2 b  ->  x W + b: one layer, the hidden width 3 is gone.
Outputs s2-collapse-matrix.gif (doc) and key frames s2-collapse-matrix-k1..k5.png (Quarto click-through)."""
import sys, os, copy
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from nn_style import MUTED, BLUE, TEAL
matplotlib.rcParams["mathtext.fontset"] = "cm"
D = os.path.dirname(os.path.abspath(__file__))

def tint(h, t):
    h = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]); return tuple((255 + (h - 255) * t) / 255)
GREY = (0.85, 0.85, 0.85); P1, P2 = tint(BLUE, .35), tint(TEAL, .35); PM = tuple((np.array(P1) + np.array(P2)) / 2)
H1, H2 = tint(BLUE, .85), tint(TEAL, .85); HM = tuple((np.array(H1) + np.array(H2)) / 2)
S, WD, HT = 44, 1560, 800
Y1, Y2 = 250, 560

def M(x, y, r, k, fc, name, shape, ncol="#111111", nfs=28, alpha=1.0):
    return dict(t="m", x=x, y=y, r=r, k=k, fc=fc, name=name, shape=shape, ncol=ncol, nfs=nfs, a=alpha, hl=set(), fill=None)
def T(x, y, s, fs=34, alpha=1.0, col="#555555"):
    return dict(t="t", x=x, y=y, s=s, fs=fs, a=alpha, col=col)

def row(items, y, x0=40, gap=78):
    """lay out [(key, obj or op-string)] left to right; returns dict"""
    out, e = {}, x0
    for key, it in items:
        if isinstance(it, str):
            fs = 60 if it in "()" else 34
            w = 36 if it in "()" else gap
            out[key] = T(e + w / 2, y, rf"${it}$" if it not in "()" else rf"${it}$", fs=fs); e += w
        else:
            it = dict(it); it["x"], it["y"] = e, y; out[key] = it; e += it["k"] * S + 10
    return out

xM = M(0, 0, 1, 4, GREY, r"$\mathbf{x}$", r"$1\times4$")
W1 = M(0, 0, 4, 3, P1, r"$W^{(1)}$", r"$4\times3$", ncol=BLUE)
b1 = M(0, 0, 1, 3, P1, r"$\mathbf{b}^{(1)}$", r"$1\times3$", ncol=BLUE)
W2 = M(0, 0, 3, 2, P2, r"$W^{(2)}$", r"$3\times2$", ncol=TEAL)
b2 = M(0, 0, 1, 2, P2, r"$\mathbf{b}^{(2)}$", r"$1\times2$", ncol=TEAL)
X = r"\times"

A = row([("lp", "("), ("x", xM), ("t1", X), ("W1", W1), ("p1", "+"), ("b1", b1), ("rp", ")"), ("t2", X), ("W2", W2), ("p2", "+"), ("b2", b2)], Y1)
B = row([("x", xM), ("t1", X), ("W1", W1), ("t2", X), ("W2", W2), ("p1", "+"), ("b1", b1), ("t3", X), ("W2b", W2), ("p2", "+"), ("b2", b2)], Y1, x0=60)
for k in ("lp", "rp"):
    B[k] = dict(A[k]); B[k]["a"] = 0.0
A["t3"] = dict(B["t3"]); A["t3"]["x"] = A["t2"]["x"]; A["t3"]["a"] = 0.0
A["W2b"] = dict(A["W2"]); A["W2b"]["a"] = 0.0            # second copy of W2 is born from the first
title = lambda s: T(WD / 2, 60, "$" + s + "$", fs=32, col="#111111")
A["title"] = title(r"\mathrm{two\ layers,\ no\ activation\ in\ between}")
B["title"] = title(r"\mathrm{multiply\ out\ the\ bracket}")

# ---- C: W1 W2 multiplied out below, cell by cell
def with_result(st, keys_from, rkey, r, k, fc, name, shape, ttl):
    st = copy.deepcopy(st)
    xa = st[keys_from[0]]["x"]; xb = st[keys_from[-1]]["x"] + st[keys_from[-1]]["k"] * S
    st[rkey] = M((xa + xb) / 2 - k * S / 2, Y2, r, k, fc, name, shape, nfs=26)
    st[rkey]["fill"] = 0
    st["title"] = title(ttl)
    return st
C0 = with_result(B, ["W1", "W2"], "W", 4, 2, PM, r"$W = W^{(1)}W^{(2)}$", r"$(4\times3)(3\times2)=4\times2$",
                 r"W^{(1)}W^{(2)}\mathrm{:\ each\ cell\ =\ a\ row\ of\ }W^{(1)}\ \cdot\ \mathrm{a\ column\ of\ }W^{(2)}")
B["W"] = dict(C0["W"]); B["W"]["a"] = 0.0

def fillstate(st, rk, big, small, n, r, k):
    st = copy.deepcopy(st); st[rk]["fill"] = n
    if n < r * k:
        i, j = divmod(n, k)
        st[big]["hl"] = {(i, c) for c in range(st[big]["k"])}
        st[small]["hl"] = {(rr, j) for rr in range(st[small]["r"])}
        st[rk]["hl"] = {(i, j)}
    return st
Cs = [fillstate(C0, "W", "W1", "W2", n, 4, 2) for n in range(9)]

# ---- D: W replaces W1 W2 in the top row
Dst = row([("x", xM), ("t1", X), ("W", Cs[-1]["W"]), ("p1", "+"), ("b1", b1), ("t3", X), ("W2b", W2), ("p2", "+"), ("b2", b2)], Y1, x0=60)
Dst["W"]["fill"] = None
for k in ("W1", "W2", "t2"):
    Dst[k] = dict(Cs[-1][k]); Dst[k]["a"] = 0.0; Dst[k]["hl"] = set() if k != "t2" else None
Dst["title"] = title(r"\mathrm{two\ weight\ matrices\ \to\ one:}\ 4\times3\ \mathrm{and}\ 3\times2\ \to\ 4\times2")
for k in ("lp", "rp"):
    Dst[k] = dict(B[k])

# ---- E: biases
E0 = with_result(Dst, ["b1", "b2"], "b", 1, 2, PM, r"$\mathbf{b} = \mathbf{b}^{(1)}W^{(2)} + \mathbf{b}^{(2)}$", r"$1\times2$",
                 r"\mathbf{b}^{(1)}W^{(2)} + \mathbf{b}^{(2)}\mathrm{:\ the\ biases\ fold\ into\ one}")
Dst["b"] = dict(E0["b"]); Dst["b"]["a"] = 0.0
Es = [fillstate(E0, "b", "b1", "W2b", n, 1, 2) for n in range(3)]
for st in Es[:-1]:
    st["b2"]["hl"] = set()
Es[-1]["b2"]["hl"] = {(0, 0), (0, 1)}

F = row([("x", xM), ("t1", X), ("W", Es[-1]["W"]), ("p1", "+"), ("b", Es[-1]["b"])], Y1, x0=380, gap=150)
F["W"]["fill"] = None; F["b"]["fill"] = None; F["W"]["hl"] = set(); F["b"]["hl"] = set()
for k in ("b1", "W2b", "b2", "t3", "p2", "W1", "W2", "t2", "lp", "rp"):
    F[k] = dict(Es[-1][k]); F[k]["a"] = 0.0
    if "hl" in F[k]: F[k]["hl"] = set()
F["title"] = title(r"\mathrm{=\ ONE\ layer}\ \mathbf{x}W+\mathbf{b}\ (4 \to 2)\mathrm{:\ the\ width}\ 3\ \mathrm{hidden\ layer\ is\ gone}")

def lerp(a, b, u):
    out = {}
    for k in set(a) | set(b):
        oa, ob = a.get(k), b.get(k)
        if oa is None: oa = dict(ob); oa["a"] = 0.0
        if ob is None: ob = dict(oa); ob["a"] = 0.0
        o = dict(ob if u > 0.5 else oa)
        for f in ("x", "y", "a"):
            o[f] = oa[f] + u * (ob[f] - oa[f])
        out[k] = o
    return out

STEPS = ["two layers", "multiply out", "W1 W2 \u2192 W", "biases \u2192 b", "one layer"]
CUR = [0]
def progress(ax):
    n = len(STEPS); w = 250; x0 = WD / 2 - n * w / 2; y = HT - 70
    for i, lab in enumerate(STEPS):
        on, done = i == CUR[0], i < CUR[0]
        col = "#4a4a4a" if on else ("#9a9a9a" if done else "#d9d9d9")
        ax.add_patch(Rectangle((x0 + i * w + 6, y), w - 12, 10, fc=col, ec="none"))
        ax.text(x0 + i * w + w / 2, y + 34, f"{i + 1}  {lab}", fontsize=11, ha="center", va="center",
                color="#111111" if on else "#9a9a9a", fontweight="bold" if on else "normal")
def draw(st):
    fig = plt.figure(figsize=(WD / 150, HT / 150), dpi=150); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WD); ax.set_ylim(HT, 0); ax.axis("off")
    for o in st.values():
        a = max(0.0, min(1.0, o["a"]))
        if a < 0.02: continue
        if o["t"] == "t":
            ax.text(o["x"], o["y"], o["s"], fontsize=o["fs"] * 0.5, ha="center", va="center", color=o["col"], alpha=a); continue
        y0 = o["y"] - o["r"] * S / 2
        n = 0
        for i in range(o["r"]):
            for j in range(o["k"]):
                fc = o["fc"]
                if o["fill"] is not None and n >= o["fill"]: fc = (1, 1, 1)
                if (i, j) in o["hl"]:
                    fc = {P1: H1, P2: H2, PM: HM}.get(o["fc"], (0.7, 0.7, 0.7))
                ax.add_patch(Rectangle((o["x"] + j * S, y0 + i * S), S, S, fc=fc, ec="#888888", lw=1.6, alpha=a))
                n += 1
        cx = o["x"] + o["k"] * S / 2
        ax.text(cx, y0 - 30, o["name"], fontsize=o["nfs"] * 0.5, ha="center", va="center", color=o["ncol"], alpha=a)
        ax.text(cx, y0 + o["r"] * S + 28, o["shape"], fontsize=10, ha="center", va="center", color=MUTED, alpha=a)
    progress(ax)
    fig.canvas.draw()
    im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig); return im

frames, durs, keys = [], [], []
def hold(st, ms, key=False):
    im = draw(st); frames.append(im); durs.append(ms)
    if key: keys.append(im)
def tween(a, b, n=12):
    for u in np.linspace(0, 1, n + 1)[1:]:
        u = 0.5 - 0.5 * np.cos(np.pi * u); frames.append(draw(lerp(a, b, u))); durs.append(60)
CUR[0] = 0; hold(A, 2200, True); CUR[0] = 1; tween(A, B); hold(B, 1800, True)
CUR[0] = 2; tween(B, Cs[0], 8)
for st in Cs[:-1]:
    hold(st, 550)
hold(Cs[-1], 1400, True)
tween(Cs[-1], Dst); hold(Dst, 1400)
CUR[0] = 3; tween(Dst, Es[0], 8)
for st in Es:
    hold(st, 900)
hold(Es[-1], 900, True)
CUR[0] = 4; tween(Es[-1], F); hold(F, 4000, True)
q = [f.quantize(colors=96, method=Image.MEDIANCUT) for f in frames]
q[0].save(os.path.join(D, "s2-collapse-matrix.gif"), save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)
for i, im in enumerate(keys, 1):
    im.save(os.path.join(D, f"s2-collapse-matrix-k{i}.png"))
print(len(frames), os.path.getsize(os.path.join(D, "s2-collapse-matrix.gif")) // 1024, "KB", len(keys), "keys")
