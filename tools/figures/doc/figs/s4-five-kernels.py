"""s4-five-kernels: the five 3x3 kernels A-E of the 'what does each kernel do?' exercise
(vertical edges, blur, identity, horizontal edges, sharpen). Cell shade = weight value."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from s34_common import Canvas, grid, grey_cells, OUT, TEXT, MUTED

K = {"A": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
     "B": [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
     "C": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
     "D": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
     "E": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]}
CELL, GAP = 120, 110
c = Canvas(5 * 3 * CELL + 4 * GAP + 80, 3 * CELL + 170)
for k, (name, W) in enumerate(K.items()):
    W = np.array(W)
    x = 40 + k * (3 * CELL + GAP)
    fcs, tcs = grey_cells(np.clip(W, -2, 2), -2, 2)
    grid(c, x, 120, W, CELL, fcs=fcs, tc=tcs, fs=34, fmt=(lambda v: f"{v:d}") if name == "B" else (lambda v: f"{v:+d}" if v else "0"))
    c.text(x + 1.5 * CELL, 55, rf"$\mathbf{{{name}}}$", fs=40)
    if name == "B":
        c.text(x - 50, 120 + 1.5 * CELL, r"$\frac{1}{9}$", fs=38, color=TEXT)
c.save("s4-five-kernels", OUT)
