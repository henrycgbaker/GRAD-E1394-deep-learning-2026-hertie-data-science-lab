"""Cross-attention numbers, v2 (Henry, 2026-11-27: "why have you suddenly got smaller matrices than before?" -> option
a): the cross-attention example at the sizes of the S7 running example, d = 8, d_k = d_v = 4 (v1: d2_s6_xattn_nums,
d = 4, d_k = 3).
  X_source = the English 'the court overturned the ban' = rows 0..4 of the running example's X (word vector + position,
             from d2-s6-attn-unpacked), m = 5 x 8.
  X_target = the German 'das Gericht hob das Verbot auf', n = 6 x 8: word vectors drawn here (seed 2027, uniform -1..1,
             the two 'das' share one), plus the same 0.5-scaled sinusoidal position code, rounded to 0.1.
  W_V = the running example's W_V (8 x 4). W_Q, W_K (8 x 4) fitted (L-BFGS, cross-entropy to the targets below, ridge
  0.01, best of 10 starts, rounded to 0.1) so that das(1) -> the(1), Gericht -> court, hob -> overturned,
  das(2) -> the(2) (position tells the two apart), Verbot -> ban, auf -> overturned.
  Q = X_target W_Q, K = X_source W_K, V = X_source W_V (rounded to 0.1); A = softmax(Q K^T / 2) (6 x 5); Z = A V.
The fit runs once on import (a few seconds) and is asserted. Running this file prints the rows."""
import importlib.util
import os

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
_s = importlib.util.spec_from_file_location("u_x2", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
_u = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_u)

SRC = ["the", "court", "overturned", "the", "ban"]
TGT = ["das", "Gericht", "hob", "das", "Verbot", "auf"]
XS = _u.X[:5].copy()
_r = np.random.default_rng(2027)
_E = np.round(_r.uniform(-1, 1, (6, 8)), 1)
_E[3] = _E[0]
_pos, _m = np.arange(6)[:, None], np.arange(4)[None, :]
_ang = _pos / 10000 ** (2 * _m / 8)
_P = np.zeros((6, 8))
_P[:, 0::2], _P[:, 1::2] = np.sin(_ang), np.cos(_ang)
XT = np.round(_E + 0.5 * _P, 1) + 0.0
WV_X = _u.WV.copy()
TARGET = [0, 1, 2, 3, 4, 2]


def _sm(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _fit():
    tg = np.full((6, 5), 0.3 / 4)
    for i, j in enumerate(TARGET):
        tg[i, j] = 0.7

    def loss(p):
        WQ, WK = p[:32].reshape(8, 4), p[32:].reshape(8, 4)
        return -(tg * np.log(_sm((XT @ WQ) @ (XS @ WK).T / 2) + 1e-12)).sum() + 0.01 * (p @ p)

    best = None
    for r in range(10):
        res = minimize(loss, np.random.default_rng(100 + r).normal(0, .6, 64), method="L-BFGS-B",
                       options={"maxiter": 5000})
        if best is None or res.fun < best.fun:
            best = res
    return (np.round(best.x[a:a + 32].reshape(8, 4), 1) + 0.0 for a in (0, 32))


WQ_X, WK_X = _fit()
Q_X, K_X, V_X = (np.round(M, 1) + 0.0 for M in (XT @ WQ_X, XS @ WK_X, XS @ WV_X))
S_X = Q_X @ K_X.T / 2
A_X = _sm(S_X)
Z_X = A_X @ V_X
assert list(A_X.argmax(1)) == TARGET, A_X.argmax(1)

if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    for i, w in enumerate(TGT):
        print(w.ljust(8), A_X[i], SRC[A_X[i].argmax()], round(A_X[i].max(), 2))
