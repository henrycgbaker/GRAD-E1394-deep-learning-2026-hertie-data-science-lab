"""S5: the LSTM and GRU cells in the Day 1 architecture-zoo style (nn_style.Canvas, as gen_architectures.lstm()).
Writes d2-s5-lstm-cell-zoo.png/.svg and d2-s5-gru-cell-zoo.png/.svg.  Memory highway teal, state blue, gates sigmoid circles."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nn_style import Canvas, ARROW_LIGHT, ARROW_DARK, EDGE, BLUE, TEAL

OUT = os.path.dirname(os.path.abspath(__file__))
Yc, Ym, Yg, Yin1, Yin2 = 160, 340, 540, 670, 810
rg, ro = 50, 32


def lstm():
    c = Canvas(1300, 880)
    gx = {"f": 340, "i": 530, "g": 720, "o": 970}
    c.node((95, Yc), 62, label=r"$c_{t-1}$", fs=22, lw=4, ec=TEAL)
    c.node((1190, Yc), 62, label=r"$c_t$", fs=26, lw=4, ec=TEAL)
    c.arrow((95, Yc), (gx["f"], Yc), 62, ro, color=TEAL, lw=5.5, head=30)
    c.arrow((gx["f"], Yc), (660, Yc), ro, ro, color=TEAL, lw=5.5, head=30)
    c.arrow((660, Yc), (1190, Yc), ro, 62, color=TEAL, lw=5.5, head=30)
    c.arrow((gx["f"], Yg), (gx["f"], Yc), rg, ro)
    c.arrow((gx["i"], Yg), (660, Ym), rg, ro)
    c.arrow((gx["g"], Yg), (660, Ym), rg, ro)
    c.arrow((660, Ym), (660, Yc), ro, ro)
    c.ax.plot([845], [Yc], "o", ms=11, color=ARROW_DARK, zorder=4)
    c.arrow((845, Yc), (845, Ym), 0, 46)
    c.arrow((845, Ym), (gx["o"], Ym), 46, ro)
    c.arrow((gx["o"], Yg), (gx["o"], Ym), rg, ro)
    c.arrow((gx["o"], Ym), (1190, Ym), ro, 62)
    for src in [(95, Yin1), (95, Yin2)]:
        for k in "figo":
            c.arrow(src, (gx[k], Yg), 62, rg, color=ARROW_LIGHT, lw=2.8, head=22)
    c.node((95, Yin1), 62, label=r"$h_{t-1}$", fs=22, lw=4, ec=BLUE)
    c.node((95, Yin2), 62, label=r"$x_t$", fs=26, lw=4)
    for k, lab in zip("figo", [r"$f_t$", r"$i_t$", r"$\tilde{c}_t$", r"$o_t$"]):
        c.node((gx[k], Yg), rg, icon="tanh" if k == "g" else "sigmoid", lw=4.5)
        c.text(gx[k] + (78 if k in "go" else -78), Yg - 62, lab, fs=28)
    for (x, y), sym in [((gx["f"], Yc), r"$\times$"), ((660, Yc), r"$+$"),
                        ((660, Ym), r"$\times$"), ((gx["o"], Ym), r"$\times$")]:
        c.node((x, y), ro, label=sym, fs=28, lw=4, ec=TEAL if sym == r"$+$" else EDGE)
    c.node((845, Ym), 46, icon="tanh", lw=4)
    c.node((1190, Ym), 62, label=r"$h_t$", fs=26, lw=4, ec=BLUE)
    c.save("d2-s5-lstm-cell-zoo", OUT)


def gru():
    c = Canvas(1300, 880)
    gx = {"r": 340, "z": 530, "g": 720}
    c.node((95, Yc), 62, label=r"$h_{t-1}$", fs=22, lw=4, ec=BLUE)
    c.node((1190, Yc), 62, label=r"$h_t$", fs=26, lw=4, ec=BLUE)
    # the state highway: kept part (1 - z) times old h, plus z times the candidate
    c.arrow((95, Yc), (530, Yc), 62, ro, color=BLUE, lw=5.5, head=30)
    c.arrow((530, Yc), (660, Yc), ro, ro, color=BLUE, lw=5.5, head=30)
    c.arrow((660, Yc), (1190, Yc), ro, 62, color=BLUE, lw=5.5, head=30)
    c.ax.plot([340], [Yc], "o", ms=11, color=ARROW_DARK, zorder=4)
    # reset branch: r times old h feeds the candidate
    c.arrow((340, Yc), (340, Ym), 0, ro)
    c.arrow((gx["r"], Yg), (340, Ym), rg, ro)
    c.arrow((340, Ym), (gx["g"], Yg), ro, rg)
    # update gate: keeps old h at x (1 - z), and weights the candidate at the second x
    c.arrow((gx["z"], Yg), (gx["z"], Yc), rg, ro)
    c.arrow((gx["z"], Yg), (660, Ym), rg, ro)
    c.arrow((gx["g"], Yg), (660, Ym), rg, ro)
    c.arrow((660, Ym), (660, Yc), ro, ro)
    for src in [(95, Yin1), (95, Yin2)]:
        for k in "rzg":
            c.arrow(src, (gx[k], Yg), 62, rg, color=ARROW_LIGHT, lw=2.8, head=22)
    c.node((95, Yin1), 62, label=r"$h_{t-1}$", fs=22, lw=4, ec=BLUE)
    c.node((95, Yin2), 62, label=r"$x_t$", fs=26, lw=4)
    for k, lab in zip("rzg", [r"$r_t$", r"$z_t$", r"$\tilde{h}_t$"]):
        c.node((gx[k], Yg), rg, icon="tanh" if k == "g" else "sigmoid", lw=4.5)
        c.text(gx[k] + (78 if k == "g" else -78), Yg - 62, lab, fs=28)
    for (x, y), sym in [((530, Yc), r"$\times$"), ((660, Yc), r"$+$"),
                        ((660, Ym), r"$\times$"), ((340, Ym), r"$\times$")]:
        c.node((x, y), ro, label=sym, fs=28, lw=4, ec=BLUE if sym == r"$+$" else EDGE)
    c.text(530, Yc - 66, r"$1-z_t$", fs=24, color="#777777")
    c.save("d2-s5-gru-cell-zoo", OUT)


if __name__ == "__main__":
    lstm()
    gru()
