"""Figures for Day 1, Session 1 "The Engine" (group s1).

Writes into assets/figures/:
  s1-neuron.svg            diagram: inputs -> weights -> sum + bias -> g -> h
  s1-activations.svg       plot: sigmoid and ReLU with their derivatives
  s1-ridges-to-bump.svg    plot: two sigmoid steps -> a bump -> many bumps fit a curve
  s1-matmul-1.svg          diagram: row x times column w plus b = z
  s1-matmul-2.svg          diagram: row x times matrix W plus row b = row z
  s1-matmul-2b.svg         diagram: matrix X times column w plus b = column z
  s1-matmul-3.svg          diagram: matrix X times W plus b = Z, row i / column j / cell ij lit
  s1-output-widths.svg     diagram: one body, three heads (regression, yes/no, K classes)
  s1-first-layer-weights.svg plot: first-layer weights of the trained digits MLP as 8x8 images
  s1-image-to-row.svg      diagram: an 8x8 digit flattened to one row of X
  s1-mlp-dims.svg          diagram: circles network above a block pipeline with every shape
  s1-gradient-shapes.svg   diagram: each gradient has the shape of its parameter
  s1-minibatch-sgd.svg     plot: full-batch GD vs noisy mini-batch SGD on a quadratic bowl

Plots: numpy + matplotlib, deterministic (svg.hashsalt fixed, fixed seed, text kept as text).
Diagrams: SVG built from strings with the small helpers below, in the style of
03-network-layers.svg (viewBox, white background, house font stack, <title> + <desc>).
Run:  python3 tools/figures/fig_s1_engine.py
"""
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "assets" / "figures"

RED, BLUE, TEAL, AMBER = "#a8001c", "#2f4b7c", "#1b7f79", "#b86e00"
INK, INK_SOFT, G100, G200, G400 = "#1f2933", "#52606d", "#f5f7fa", "#e4e7eb", "#9aa5b1"
PURPLE = "#6b3fa0"
# light tints of the palette for cell fills
RED_T, BLUE_T, TEAL_T, AMBER_T, PURPLE_T = "#fbeaec", "#e6ebf3", "#e2f0ef", "#f7ecdc", "#ece4f5"

FONT = "'Source Sans 3', 'Source Sans Pro', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

plt.rcParams.update({
    "svg.hashsalt": "dl-workshop-2026",
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Source Sans Pro", "Segoe UI",
                        "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 13,
    "axes.edgecolor": INK_SOFT,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "text.color": INK,
    "axes.titlesize": 14,
    "axes.titlecolor": INK,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, format="svg", bbox_inches="tight",
                metadata={"Date": None})
    plt.close(fig)


# =============================================================== SVG helpers
def _f(v):
    return f"{v:.1f}"


def svg_doc(name, w, h, title, desc, body):
    colours = (RED, INK_SOFT, G400, BLUE, TEAL, AMBER)
    markers = "".join(
        f'<marker id="ah-{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{c}"/></marker>' for c in colours)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" '
        f'font-family="{FONT}" font-size="16" fill="{INK}">\n'
        f"<title>{escape(title)}</title>\n<desc>{escape(desc)}</desc>\n"
        f"<defs>{markers}</defs>\n"
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n'
        + "\n".join(body) + "\n</svg>\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(svg, encoding="utf-8")


def rect(x, y, w, h, fill="#ffffff", stroke=G400, sw=1.2, rx=0):
    return (f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def circle(cx, cy, r, fill="#ffffff", stroke=G400, sw=2):
    return (f'<circle cx="{_f(cx)}" cy="{_f(cy)}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>')


def line(x1, y1, x2, y2, stroke=G400, sw=1.3, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def arrow(x1, y1, x2, y2, colour=INK_SOFT, sw=1.6):
    return (f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{colour}" '
            f'stroke-width="{sw}" marker-end="url(#ah-{colour[1:]})"/>')


def text(x, y, s, size=16, fill=INK, anchor="middle", italic=False, weight=None):
    st = ' font-style="italic"' if italic else ""
    wt = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{_f(x)}" y="{_f(y)}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}"{st}{wt}>{s}</text>')


def ctext(cx, cy, s, size=16, **kw):
    """Text vertically centred on cy."""
    return text(cx, cy + 0.35 * size, s, size, **kw)


def sub(s, size=13, shift=4):
    """Subscript tspan that resets the baseline afterwards (dy works in every browser)."""
    return f'<tspan dy="{shift}" font-size="{size}">{s}</tspan><tspan dy="-{shift}">​</tspan>'


def grid(x, y, rows, cols, cell, style):
    """A rows x cols grid of square cells; style(r, c) -> (fill, stroke, stroke_width)."""
    plain, lit = [], []
    for r in range(rows):
        for c in range(cols):
            fill, stroke, sw = style(r, c)
            (lit if sw > 1.3 else plain).append(
                rect(x + c * cell, y + r * cell, cell, cell, fill, stroke, sw))
    return plain + lit  # highlighted cells last so their borders sit on top


def layout(widths, gap, total):
    """Left x of each item laid out in a row with fixed gaps, centred in `total`."""
    x = (total - (sum(widths) + gap * (len(widths) - 1))) / 2
    out = []
    for w in widths:
        out.append(x)
        x += w + gap
    return out


def matrix_equation(items, total_w, cy, label_y, dims_y, gap=18, op_w=22):
    """Draw [matrix, op, matrix, op, ...]; matrices are dicts with rows, cols, cell,
    style, label, dims. Returns (body, {label: (x, y, w, h)})."""
    widths = [it["cols"] * it["cell"] if isinstance(it, dict) else op_w for it in items]
    xs = layout(widths, gap, total_w)
    body, boxes = [], {}
    for it, x, w in zip(items, xs, widths):
        if isinstance(it, str):
            body.append(ctext(x + w / 2, cy, it, 26, fill=INK_SOFT))
            continue
        h = it["rows"] * it["cell"]
        y = cy - h / 2
        body += grid(x, y, it["rows"], it["cols"], it["cell"], it["style"])
        body.append(text(x + w / 2, label_y, it["label"], 20, italic=True, weight=600))
        body.append(text(x + w / 2, dims_y, it["dims"], 16, fill=INK_SOFT))
        boxes[it["label"]] = (x, y, w, h)
    return body, boxes


def solid(fill, stroke, sw=1.2):
    return lambda r, c: (fill, stroke, sw)


# =============================================================== diagrams
def neuron():
    W, H = 520, 300
    cy, r_in, r_sum, r_out = 135, 22, 30, 24
    xin, xsum, xout = 60, 255, 468
    gx, gw, gh = 340, 50, 46
    ys = [cy - 70, cy, cy + 70]
    body = []
    for k, y in enumerate(ys, start=1):
        dx, dy = xsum - xin, cy - y
        n = np.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        x1, y1 = xin + r_in * ux, y + r_in * uy
        x2, y2 = xsum - (r_sum + 2) * ux, cy - (r_sum + 2) * uy
        body.append(arrow(x1, y1, x2, y2, G400, 1.6))
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        body.append(text(mx + 2, my - 10 - 6 * abs(uy), f"w{chr(0x2080 + k)}", 18,
                         italic=True, fill=INK))
    for k, y in enumerate(ys, start=1):
        body.append(circle(xin, y, r_in, BLUE_T, BLUE))
        body.append(ctext(xin, y, f"x{chr(0x2080 + k)}", 18, italic=True))
    body.append(circle(xsum, cy, r_sum, TEAL_T, TEAL, 2.2))
    body.append(ctext(xsum, cy, "Σ", 26, fill=TEAL, weight=600))
    # bias from below
    by = cy + 105
    body.append(arrow(xsum, by - 18, xsum, cy + r_sum + 2, G400, 1.6))
    body.append(text(xsum, by, "+ b", 18, italic=True))
    # z -> g -> h
    body.append(arrow(xsum + r_sum, cy, gx - 2, cy, INK_SOFT))
    body.append(text((xsum + r_sum + gx) / 2, cy - 10, "z", 18, italic=True))
    body.append(rect(gx, cy - gh / 2, gw, gh, TEAL_T, TEAL, 2, rx=6))
    body.append(ctext(gx + gw / 2, cy, "g", 22, italic=True, fill=TEAL))
    body.append(arrow(gx + gw, cy, xout - r_out - 2, cy, INK_SOFT))
    body.append(circle(xout, cy, r_out, AMBER_T, AMBER, 2.2))
    body.append(ctext(xout, cy, "h", 20, italic=True))
    body.append(text(xin, ys[-1] + r_in + 24, "inputs", 16, fill=INK_SOFT))
    body.append(text(xout, cy + r_out + 24, "output", 16, fill=INK_SOFT))
    body.append(text(W / 2, H - 14, "z = x w + b,\u2003\u2003h = g(z)", 20, italic=True))
    svg_doc("s1-neuron.svg", W, H, "One neuron",
            "Three inputs x1, x2, x3 are multiplied by weights w1, w2, w3 and summed; a bias b "
            "is added to give z; the activation g turns z into the output h. "
            "Beneath: z = x w + b, h = g(z).", body)


def matmul_1():
    W, H = 640, 220
    cell = 36
    items = [
        dict(rows=1, cols=4, cell=cell, style=solid(BLUE_T, BLUE), label="x", dims="(1 × d)"),
        "×",
        dict(rows=4, cols=1, cell=cell, style=solid(TEAL_T, TEAL), label="w", dims="(d × 1)"),
        "+",
        dict(rows=1, cols=1, cell=cell, style=solid(G100, INK_SOFT), label="b", dims="(1)"),
        "=",
        dict(rows=1, cols=1, cell=cell, style=solid(AMBER_T, AMBER, 2), label="z", dims="(1)"),
    ]
    body, _ = matrix_equation(items, W, cy=110, label_y=26, dims_y=208, gap=26)
    svg_doc("s1-matmul-1.svg", W, H, "A dot product",
            "One observation x, a row of d = 4 numbers, times one unit's weight column w "
            "(4 by 1), plus a bias b, gives one number z. Shapes (1 × d)(d × 1) + (1) = (1).",
            body)


def matmul_2():
    W, H = 680, 250
    cell = 34
    units = [(TEAL_T, TEAL), (AMBER_T, AMBER), (PURPLE_T, PURPLE)]
    per_col = lambda r, c: (*units[c], 1.2)  # noqa: E731
    items = [
        dict(rows=1, cols=4, cell=cell, style=solid(BLUE_T, BLUE), label="x", dims="(1 × d)"),
        "×",
        dict(rows=4, cols=3, cell=cell, style=per_col, label="W", dims="(d × H)"),
        "+",
        dict(rows=1, cols=3, cell=cell, style=per_col, label="b", dims="(1 × H)"),
        "=",
        dict(rows=1, cols=3, cell=cell, style=per_col, label="z", dims="(1 × H)"),
    ]
    body, boxes = matrix_equation(items, W, cy=112, label_y=28, dims_y=206, gap=20)
    x, y, w, h = boxes["W"]
    body.append(text(x + w / 2, 232, "column j = unit j", 16, fill=INK_SOFT))
    svg_doc("s1-matmul-2.svg", W, H, "A vector times a matrix",
            "One observation x (1 by 4) times the weight matrix W (4 by 3), plus the bias row b, "
            "gives z (1 by 3). Each column of W, coloured differently, is one unit's weights and "
            "produces one entry of z. Shapes (1 × d)(d × H) + (1 × H) = (1 × H).", body)


def matmul_3():
    W, H = 700, 310
    cell = 30
    i, j = 2, 1
    white = ("#ffffff", G400, 1.2)
    x_style = lambda r, c: (RED_T, RED, 2.2) if r == i else white  # noqa: E731
    w_style = lambda r, c: (BLUE_T, BLUE, 2.2) if c == j else white  # noqa: E731
    z_style = lambda r, c: (PURPLE, PURPLE, 2.2) if (r, c) == (i, j) else white  # noqa: E731
    items = [
        dict(rows=5, cols=4, cell=cell, style=x_style, label="X", dims="(n × d)"),
        "×",
        dict(rows=4, cols=3, cell=cell, style=w_style, label="W", dims="(d × H)"),
        "+",
        dict(rows=1, cols=3, cell=cell, style=solid(G100, INK_SOFT), label="b", dims="(1 × H)"),
        "=",
        dict(rows=5, cols=3, cell=cell, style=z_style, label="Z", dims="(n × H)"),
    ]
    cy = 132
    body, boxes = matrix_equation(items, W, cy=cy, label_y=34, dims_y=234, gap=22)
    x, y, w, h = boxes["X"]
    body.append(ctext(x - 10, y + (i + 0.5) * cell, "row i", 16, fill=RED, anchor="end",
                      italic=True))
    x, y, w, h = boxes["W"]
    body.append(text(x + (j + 0.5) * cell, y - 8, "column j", 16, fill=BLUE, italic=True))
    x, y, w, h = boxes["Z"]
    body.append(ctext(x + (j + 0.5) * cell, y + (i + 0.5) * cell, "z" + sub("ij", 12, 3), 16,
                      fill="#ffffff", italic=True, weight=600))
    x, y, w, h = boxes["b"]
    body.append(text(x + w / 2, 256, "broadcast to every row", 15, fill=INK_SOFT))
    body.append(text(
        W / 2, 294,
        f'<tspan fill="{PURPLE}" font-weight="600">z' + sub("ij", 14, 4)
        + f'</tspan> = <tspan fill="{RED}">row i of X</tspan> · '
        f'<tspan fill="{BLUE}">column j of W</tspan>', 19, italic=True))
    svg_doc("s1-matmul-3.svg", W, H, "A matrix times a matrix",
            "A batch X of n = 5 rows and d = 4 features times W (4 by 3) plus the bias row b, "
            "broadcast to every row, gives Z (5 by 3). Row i of X (red) dotted with column j of "
            "W (blue) gives the single entry z_ij of Z (purple).", body)


SEVEN = [  # 8x8 crude "7": 2 = dark ink, 1 = mid grey, 0 = background
    "01222220",
    "00001220",
    "00000220",
    "00001210",
    "00002200",
    "00012100",
    "00022000",
    "00022000",
]
PIX = {"0": G100, "1": G400, "2": "#3e4c59"}


def image_to_row():
    W, H = 760, 250
    cell, gx, gy = 18, 34, 46
    n = 8
    body = [text(gx + n * cell / 2, gy - 14, "an image", 16, fill=INK_SOFT)]
    hl = {0: RED, n - 1: BLUE}
    body += grid(gx, gy, n, n, cell, lambda r, c: (PIX[SEVEN[r][c]], "#ffffff", 1))
    for r, col in hl.items():
        body.append(rect(gx, gy + r * cell, n * cell, cell, "none", col, 2.4))
    gcy = gy + n * cell / 2
    body.append(text(gx + n * cell / 2, gy + n * cell + 26, "8 × 8 digit = 64 pixels", 16))
    body.append(text(gx + n * cell / 2, gy + n * cell + 48, "28 × 28 MNIST → 784", 16,
                     fill=INK_SOFT))
    # flatten arrow
    ax1, ax2 = gx + n * cell + 18, gx + n * cell + 104
    body.append(arrow(ax1, gcy, ax2, gcy, INK_SOFT, 2))
    body.append(text((ax1 + ax2) / 2, gcy - 12, "flatten", 16))
    body.append(text((ax1 + ax2) / 2, gcy + 26, "(reshape)", 15, fill=INK_SOFT))
    # the row: first 8 and last 8 pixels with a gap for the ellipsis
    rcell, gap = 18, 36
    rx0, ry = ax2 + 14, gcy - rcell / 2
    first = [PIX[v] for v in SEVEN[0]]
    last = [PIX[v] for v in SEVEN[-1]]
    rx1 = rx0 + 8 * rcell + gap
    body += grid(rx0, ry, 1, 8, rcell, lambda r, c: (first[c], G400, 1))
    body += grid(rx1, ry, 1, 8, rcell, lambda r, c: (last[c], G400, 1))
    body.append(rect(rx0, ry, 8 * rcell, rcell, "none", RED, 2.4))
    body.append(rect(rx1, ry, 8 * rcell, rcell, "none", BLUE, 2.4))
    body.append(ctext(rx0 + 8 * rcell + gap / 2, gcy, "…", 22, fill=INK_SOFT))
    row_mid = (rx0 + rx1 + 8 * rcell) / 2
    body.append(text(row_mid, ry - 22, "one row of <tspan font-style=\"italic\">X</tspan>,"
                     " (1 × 64)", 17))
    body.append(text(rx0 + 4 * rcell, ry + rcell + 24, "pixels 1–8", 15, fill=RED))
    body.append(text(rx1 + 4 * rcell, ry + rcell + 24, "pixels 57–64", 15, fill=BLUE))
    # times W[1]
    rend = rx1 + 8 * rcell
    body.append(ctext(rend + 22, gcy, "×", 26, fill=INK_SOFT))
    ww, wh = 46, 128
    wx = rend + 44
    body.append(rect(wx, gcy - wh / 2, ww, wh, G100, RED, 2, rx=3))
    body.append(text(wx + ww / 2, gcy - wh / 2 - 12, "W[1]", 18, italic=True, weight=600))
    body.append(text(wx + ww / 2, gcy + wh / 2 + 24, "(64 × H)", 16, fill=INK_SOFT))
    svg_doc("s1-image-to-row.svg", W, H, "An image becomes a row",
            "An 8 by 8 grey-scale digit 7 is flattened, row after row, into one row of 64 numbers: "
            "the first image row becomes pixels 1 to 8, the last becomes pixels 57 to 64. "
            "That row is one row of X, shape (1 × 64), and is multiplied by W[1], shape (64 × H). "
            "A 28 by 28 MNIST image flattens to 784 numbers.", body)


def mlp_dims():
    W, H = 920, 340
    x0, x3 = 70, 850
    S = (x3 - x0) / 3
    cols = [x0 + k * S for k in range(4)]
    sizes = [3, 4, 4, 2]
    ring = [(BLUE_T, BLUE), (TEAL_T, TEAL), (TEAL_T, TEAL), (AMBER_T, AMBER)]
    r, dy, ncy = 13, 34, 92
    pos = [[(cx, ncy + (k - (m - 1) / 2) * dy) for k in range(m)] for cx, m in zip(cols, sizes)]
    body = []
    for a, b in zip(pos[:-1], pos[1:]):
        for (xa, ya) in a:
            for (xb, yb) in b:
                d = np.hypot(xb - xa, yb - ya)
                ux, uy = (xb - xa) / d, (yb - ya) / d
                body.append(line(xa + r * ux, ya + r * uy, xb - r * ux, yb - r * uy, G400, 1.1))
    for layer, (fill, stroke) in zip(pos, ring):
        for (cx, cy) in layer:
            body.append(circle(cx, cy, r, fill, stroke, 2))

    # pipeline
    py, nw, nh = 246, 56, 44
    ww, wh = 62, 56
    nodes = [  # (centre x, kind, label, dims)
        (cols[0], "x", "x", "(1 × d)"),
        (cols[0] + S / 3, "W", ("W[1]", "b[1]"), "(d × d₁)"),
        (cols[0] + 2 * S / 3, "z", "z[1]", "(1 × d₁)"),
        (cols[1], "h", "h[1]", "(1 × d₁)"),
        (cols[1] + S / 3, "W", ("W[2]", "b[2]"), "(d₁ × d₂)"),
        (cols[1] + 2 * S / 3, "z", "z[2]", "(1 × d₂)"),
        (cols[2], "h", "h[2]", "(1 × d₂)"),
        (cols[2] + S / 2, "W", ("W[3]", "b[3]"), "(d₂ × K)"),
        (cols[3], "y", "ŷ", "(1 × K)"),
    ]
    half = {"W": ww / 2}
    for (xa, ka, *_), (xb, kb, *_) in zip(nodes[:-1], nodes[1:]):
        a1, a2 = xa + half.get(ka, nw / 2) + 3, xb - half.get(kb, nw / 2) - 3
        body.append(arrow(a1, py, a2, py, INK_SOFT, 1.6))
        if ka == "z":
            body.append(text((a1 + a2) / 2, py - 10, "g", 19, italic=True, fill=TEAL,
                             weight=600))
    style = {"x": (BLUE_T, BLUE), "z": ("#ffffff", TEAL), "h": (TEAL_T, TEAL),
             "y": (AMBER_T, AMBER)}
    for cx, kind, label, dims in nodes:
        if kind == "W":
            body.append(rect(cx - ww / 2, py - wh / 2, ww, wh, G100, RED, 2, rx=5))
            body.append(ctext(cx, py - 11, label[0], 17, italic=True, weight=600))
            body.append(ctext(cx, py + 12, label[1], 15, italic=True, fill=INK_SOFT))
        else:
            fill, stroke = style[kind]
            body.append(rect(cx - nw / 2, py - nh / 2, nw, nh, fill, stroke, 2, rx=6))
            body.append(ctext(cx, py, label, 18, italic=True))
        body.append(text(cx, py + wh / 2 + 24, dims, 15, fill=INK_SOFT))
    for cx, name in zip(cols, ["input", "hidden 1", "hidden 2", "output: logits"]):
        body.append(text(cx, py + wh / 2 + 50, name, 16, weight=600))
        body.append(line(cx, ncy + 2 * dy + r + 6, cx, py - nh / 2 - 8, G200, 1.4, dash="4 4"))
    svg_doc("s1-mlp-dims.svg", W, H, "An MLP and its shapes",
            "Top: a fully connected network with 3 inputs, two hidden layers of 4 units and 2 "
            "outputs. Beneath, aligned with each layer: x (1 × d) goes through W[1] (d × d1) and "
            "b[1] to z[1], the activation g gives h[1] (1 × d1); W[2], b[2] give z[2], g gives "
            "h[2] (1 × d2); W[3] (d2 × K), b[3] give the output y-hat, the logits (1 × K).", body)


def brace(x, y0, y1, w=14):
    ym = (y0 + y1) / 2
    d = (f"M{x},{y0} q{w},0 {w},{w} L{x + w},{ym - w} q0,{w} {w},{w} "
         f"q-{w},0 -{w},{w} L{x + w},{y1 - w} q0,{w} -{w},{w}")
    return f'<path d="{d}" fill="none" stroke="{INK_SOFT}" stroke-width="2"/>'


def gradient_shapes():
    W, H = 790, 330
    k = 1.7
    size = lambda n: k * n ** 0.6  # noqa: E731  compressed so 784 and 10 both fit
    params = [("1", 784, 256), ("2", 256, 128), ("3", 128, 10)]
    lab_x, px, gx = 178, 192, 330
    strip, sgap, group_gap = 6, 10, 20
    y = 64
    body = [text(110, 28, "parameters θ", 18, weight=600),
            text(400, 28, "gradients ∂L/∂θ", 18, weight=600, fill=RED),
            text(400, 48, "same shapes", 15, fill=INK_SOFT)]
    top = y
    for idx, din, dout in params:
        h, w = size(din), size(dout)
        sy = y + h + sgap
        for x0, fill, stroke in [(px, G200, INK_SOFT), (gx, RED_T, RED)]:
            body.append(rect(x0, y, w, h, fill, stroke, 1.8))
            body.append(rect(x0, sy, w, strip, fill, stroke, 1.4))
        body.append(ctext(lab_x, y + h / 2, f"W[{idx}]  ({din} × {dout})", 16, anchor="end",
                          italic=True))
        body.append(ctext(lab_x, sy + strip / 2 + 4, f"b[{idx}]  ({dout})", 16, anchor="end",
                          italic=True, fill=INK_SOFT))
        gl = gx + size(256) + 14
        body.append(ctext(gl, y + h / 2, f"∂L/∂W[{idx}]", 16, anchor="start", italic=True,
                          fill=RED))
        body.append(ctext(gl, sy + strip / 2 + 4, f"∂L/∂b[{idx}]", 16, anchor="start",
                          italic=True, fill=RED))
        y = sy + strip + group_gap
    bottom = y - group_gap + 8
    bx = 482
    body.append(brace(bx, top - 4, bottom))
    ym = (top + bottom) / 2
    tx = bx + 34
    nabla = "∇" + sub("θ", 14, 5) + "L"
    body.append(text(tx, ym - 40, nabla, 24, anchor="start", italic=True, weight=600, fill=RED))
    body.append(text(tx, ym - 10, "one number per parameter", 17, anchor="start"))
    body.append(text(tx, ym + 16, "P = 235,146", 17, anchor="start", weight=600))
    ox, ow, oh = tx - 8, 258, 44
    oy = ym + 66
    body.append(arrow(tx + 50, ym + 26, tx + 50, oy - 3, INK_SOFT, 1.8))
    body.append(rect(ox, oy, ow, oh, BLUE_T, BLUE, 2, rx=6))
    body.append(ctext(ox + ow / 2, oy + oh / 2,
                      "optimiser: θ ← θ − η ∇" + sub("θ", 13, 4) + "L", 17, italic=True))
    svg_doc("s1-gradient-shapes.svg", W, H, "Gradients have the parameters' shapes",
            "Left: the six parameter tensors of a 784-256-128-10 MLP, W[1] (784 × 256), b[1] "
            "(256), W[2] (256 × 128), b[2] (128), W[3] (128 × 10), b[3] (10), drawn with "
            "proportions that hint at their shapes. Middle: the matching gradients dL/dW and "
            "dL/db, identical shapes, in red. A brace groups them as the gradient vector, one "
            "number per parameter, P = 235,146, which goes to the optimiser: "
            "theta <- theta - eta times the gradient.", body)


# =============================================================== plots
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def activations():
    z = np.linspace(-6, 6, 601)
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3))
    s = sigmoid(z)
    a.plot(z, s, color=BLUE, lw=2.4, label="σ(z)")
    a.plot(z, s * (1 - s), color=RED, lw=2, ls="--", label="σ′(z)")
    a.annotate("max slope 0.25 at z = 0", xy=(0, 0.25), xytext=(1.0, 0.52),
               fontsize=12, color=RED,
               arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))
    a.set(xlim=(-6, 6), ylim=(-0.05, 1.08), yticks=[0, 0.25, 0.5, 1])
    a.set_title("sigmoid", loc="left")
    a.set_xlabel("$z$")
    a.legend(frameon=False, loc="upper left", fontsize=12)

    relu = np.maximum(0, z)
    d = np.where(z < 0, 0.0, 1.0)
    d[np.argmin(np.abs(z))] = np.nan  # break the line at the jump
    b.plot(z, relu, color=BLUE, lw=2.4, label="ReLU(z)")
    b.plot(z, d, color=RED, lw=2, ls="--", label="ReLU′(z)")
    b.text(5.9, 0.5, "slope exactly\n0 or 1", fontsize=12, color=RED, ha="right",
           va="center")
    b.set(xlim=(-6, 6), ylim=(-0.2, 3.2), yticks=[0, 1, 2, 3])
    b.set_title("ReLU", loc="left")
    b.set_xlabel("$z$")
    b.legend(frameon=False, loc="upper left", fontsize=12)
    fig.tight_layout(w_pad=2.5)
    save(fig, "s1-activations.svg")


def ridges_to_bump():
    x = np.linspace(-3, 3, 601)
    h1, h2 = sigmoid(8 * (x + 1)), sigmoid(8 * (x - 1))
    target = 0.55 * np.sin(1.6 * x) + 0.3 * np.cos(3.1 * x) + 0.2 * x + 0.2
    centres = np.linspace(-2.5, 2.5, 6)
    width = centres[1] - centres[0]
    t_at = np.interp(centres, x, target)
    approx = sum(t * (sigmoid(8 * (x - c + width / 2)) - sigmoid(8 * (x - c - width / 2)))
                 for t, c in zip(t_at, centres))

    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharex=True)
    panels = [
        (h1, BLUE, r"$h_1 = \sigma(8(x + 1))$"),
        (h2, BLUE, r"$h_2 = \sigma(8(x - 1))$"),
        (h1 - h2, RED, r"$h_1 - h_2$: a bump"),
    ]
    for ax, (y, col, title) in zip(axes, panels):
        ax.plot(x, y, color=col, lw=2.4)
        ax.set(ylim=(-0.15, 1.15), yticks=[0, 1])
        ax.set_title(title, fontsize=13)
    ax = axes[3]
    ax.plot(x, target, color=G400, lw=4, label="target")
    ax.plot(x, approx, color=RED, lw=2, label="6 bumps")
    ax.set_title("many bumps ≈ any curve", fontsize=13)
    ax.set(yticks=[-1, 0, 1])
    ax.legend(frameon=False, fontsize=10, loc="lower right", handlelength=1.2)
    for ax in axes:
        ax.set(xlim=(-3, 3), xticks=[-2, 0, 2])
        ax.set_xlabel("$x$")
    fig.tight_layout(w_pad=1.2)
    save(fig, "s1-ridges-to-bump.svg")


def minibatch_sgd():
    grad = lambda p: np.array([p[0], 8 * p[1]])  # noqa: E731  f = (x^2 + 8 y^2) / 2
    start, lr = np.array([2.2, 1.2]), 0.12
    gd = [start]
    for _ in range(12):
        gd.append(gd[-1] - lr * grad(gd[-1]))
    rng = np.random.default_rng(0)
    sgd = [start]
    for _ in range(40):
        g = grad(sgd[-1]) + rng.normal(0, [1.2, 2.2])
        sgd.append(sgd[-1] - lr * g)
    gd, sgd = np.array(gd), np.array(sgd)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    xs, ys = np.meshgrid(np.linspace(-2.7, 2.7, 300), np.linspace(-1.55, 1.55, 200))
    ax.contour(xs, ys, 0.5 * (xs ** 2 + 8 * ys ** 2), levels=[0.1, 0.4, 1, 2, 3.5, 5.5, 8],
               colors=G400, linewidths=1)
    ax.plot(sgd[:, 0], sgd[:, 1], color=RED, lw=1.4, marker="o", ms=3, label="mini-batch")
    ax.plot(gd[:, 0], gd[:, 1], color=BLUE, lw=2.4, marker="o", ms=4.5, label="full batch")
    ax.plot(0, 0, marker="+", color="black", ms=14, mew=2.5)
    ax.plot(*start, marker="o", color=INK, ms=7)
    ax.text(start[0], start[1] + 0.17, "start", ha="center", fontsize=12, color=INK)
    ax.set(xlim=(-2.7, 2.7), ylim=(-1.55, 1.55), xticks=[], yticks=[])
    ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=12, bbox_to_anchor=(0, -0.2), ncol=2)
    save(fig, "s1-minibatch-sgd.svg")


def matmul_2b():
    W, H = 640, 280
    cell = 30
    items = [
        dict(rows=5, cols=4, cell=cell, style=solid(RED_T, RED, 2.2), label="X", dims="(n × d)"),
        "×",
        dict(rows=4, cols=1, cell=cell, style=solid(BLUE_T, BLUE, 2.2), label="w",
             dims="(d × 1)"),
        "+",
        dict(rows=1, cols=1, cell=cell, style=solid(G100, INK_SOFT), label="b", dims="(1)"),
        "=",
        dict(rows=5, cols=1, cell=cell, style=solid(AMBER_T, AMBER, 2), label="z",
             dims="(n × 1)"),
    ]
    body, boxes = matrix_equation(items, W, cy=128, label_y=30, dims_y=226, gap=26)
    x, y, w, h = boxes["b"]
    body.append(text(x + w / 2, 248, "added to every row", 15, fill=INK_SOFT))
    body.append(text(W / 2, 270, "same unit, every row: n dot products in one column", 17,
                     italic=True))
    svg_doc("s1-matmul-2b.svg", W, H, "A batch through one unit",
            "A batch X of n = 5 rows and d = 4 features, every row highlighted in red, times one "
            "unit's weight column w (4 by 1, blue), plus its bias b, gives a column z of n "
            "pre-activations (5 by 1). Shapes (n × d)(d × 1) + (1) = (n × 1).", body)


def output_widths():
    W, H = 900, 360
    centres = [150, 450, 750]
    y_in, y_hid, y_out = 300, 210, 120
    r = 12
    heads = [
        ("regression", 1, None, "ŷ ∈ ℝ", "1 unit, no squash"),
        ("yes/no", 1, "σ", "P(y = 1)", "1 unit, sigmoid"),
        ("one of K classes", 3, "softmax", "p" + sub("1") + " … p" + sub("K") + ", sum to 1", "K units, softmax"),
    ]
    body = []
    for cx, (title, k, squash, out, note) in zip(centres, heads):
        ins = [(cx + (i - 1) * 40, y_in) for i in range(3)]
        hid = [(cx + (i - 1.5) * 40, y_hid) for i in range(4)]
        outs = [(cx + (i - (k - 1) / 2) * 40, y_out) for i in range(k)]
        for a, b, colour in ((ins, hid, G200), (hid, outs, G400)):
            for (xa, ya) in a:
                for (xb, yb) in b:
                    d = np.hypot(xb - xa, yb - ya)
                    ux, uy = (xb - xa) / d, (yb - ya) / d
                    body.append(line(xa + r * ux, ya + r * uy, xb - r * ux, yb - r * uy,
                                     colour, 1.1))
        for (x, y) in ins:
            body.append(circle(x, y, r, G100, G400, 1.6))
        for (x, y) in hid:
            body.append(circle(x, y, r, G100, G400, 1.6))
        for (x, y) in outs:
            body.append(circle(x, y, r, AMBER_T, AMBER, 2.2))
        top = y_out - r - 8
        if squash:
            bw = 34 if squash == "σ" else 86
            body.append(rect(cx - bw / 2, top - 28, bw, 26, TEAL_T, TEAL, 1.8, rx=5))
            body.append(ctext(cx, top - 15, squash, 16, italic=squash == "σ", fill=TEAL,
                              weight=600))
            top -= 34
        body.append(text(cx, top - 6, out, 16, italic=True))
        body.append(text(cx, 30, title, 19, weight=600))
        body.append(text(cx, y_in + r + 26, note, 15, fill=INK_SOFT))
    body.append(line(300, 50, 300, 330, G200, 1.2, dash="4 4"))
    body.append(line(600, 50, 600, 330, G200, 1.2, dash="4 4"))
    svg_doc("s1-output-widths.svg", W, H, "The same body, three heads",
            "Three copies of the same small network, 3 inputs and 4 hidden units in grey. Only "
            "the output layer differs. Left, regression: one output unit, no squash, any real "
            "number. Middle, yes/no: one output unit with a sigmoid, a probability. Right, one "
            "of K classes: K output units passed together through a softmax.", body)


def first_layer_weights():
    import torch
    import torch.nn as nn
    from sklearn.datasets import load_digits
    from torch.utils.data import DataLoader, TensorDataset

    # the in-class notebook's final network, trained the same way (cell 1.8)
    seed = 0
    torch.manual_seed(seed)
    np.random.seed(seed)
    digits = load_digits()
    X = torch.tensor(digits.data, dtype=torch.float32) / 16
    y = torch.tensor(digits.target)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    n_train = int(0.8 * len(X))
    X_train, y_train = X[perm[:n_train]], y[perm[:n_train]]
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
                          nn.Linear(16, 10))
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
    for _ in range(30):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(model(xb), yb).backward()
            optimizer.step()
    w = model[0].weight.detach().numpy()          # (32, 64): one row per unit

    fig, axes = plt.subplots(2, 4, figsize=(6.4, 3.6))
    for u, ax in enumerate(axes.flat):
        m = np.abs(w[u]).max()
        ax.imshow(w[u].reshape(8, 8), cmap="gray", vmin=-m, vmax=m)
        ax.set_title(f"unit {u + 1}", fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    plt.tight_layout()
    save(fig, "s1-first-layer-weights.svg")


if __name__ == "__main__":
    neuron()
    matmul_1()
    matmul_2()
    matmul_2b()
    matmul_3()
    output_widths()
    first_layer_weights()
    image_to_row()
    mlp_dims()
    gradient_shapes()
    activations()
    ridges_to_bump()
    minibatch_sgd()
