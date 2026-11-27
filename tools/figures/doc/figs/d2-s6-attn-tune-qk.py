"""Fit W_Q and W_K of the S7 running example (d2-s6-attn-unpacked.py) so that every row of A tells a sensible story.
Version 2 (Henry, 2026-11-27, positions assumed): token vectors X = round(E + P, 1), E the word vectors, P the
sinusoidal position code scaled by 0.5 (both taken from d2-s6-attn-unpacked). Targets (rest spread evenly):
  the(1) -> court .6; court -> overturned .6; overturned -> court .35, ban .35; the(2) -> ban .6; ban -> overturned .55;
  because -> overturned .3, unlawful .3; it -> ban .55, court .2; was -> it .55; unlawful -> it .35, ban .35.
Loss: weighted cross-entropy (the two 'the' rows x4, row it x3) + 0.01 ||W||^2; L-BFGS from the current weights and
9 random starts (seeds 1..9), best kept, rounded to 0.1. Prints the arrays pasted into d2-s6-attn-unpacked.py.
Run: python d2-s6-attn-tune-qk.py"""
import importlib.util
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
os.environ.pop("D2_NOPOS", None)
s = importlib.util.spec_from_file_location("u", os.path.join(HERE, "d2-s6-attn-unpacked.py"))
u = importlib.util.module_from_spec(s)
s.loader.exec_module(u)
X, IT, SENT = np.round(u.E + u.P, 1), u.IT, u.SENT


def sm(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


T = {0: {1: .6}, 1: {2: .6}, 2: {1: .35, 4: .35}, 3: {4: .6}, 4: {2: .55}, 5: {2: .3, 8: .3}, 6: {4: .55, 1: .2},
     7: {6: .55}, 8: {6: .35, 4: .35}}
tg = np.zeros((9, 9))
for j, t in T.items():
    for k, v in t.items():
        tg[j, k] = v
    tg[j][tg[j] == 0] = (1 - tg[j].sum()) / (9 - len(t))
wr = np.ones(9)
wr[[0, 3]], wr[IT] = 4.0, 3.0


def loss(p):
    WQ, WK = p[:32].reshape(8, 4), p[32:].reshape(8, 4)
    A = sm((X @ WQ) @ (X @ WK).T / 2)
    return -(wr[:, None] * tg * np.log(A + 1e-12)).sum() + 0.01 * (p @ p)


best = None
for r in range(10):
    p0 = np.concatenate([u.WQ.ravel(), u.WK.ravel()]) if r == 0 else np.random.default_rng(r).normal(0, .6, 64)
    res = minimize(loss, p0, method="L-BFGS-B", options={"maxiter": 5000})
    if best is None or res.fun < best.fun:
        best = res
WQ, WK = (np.round(best.x[a:a + 32].reshape(8, 4), 1) + 0.0 for a in (0, 32))
A = sm(np.round(X @ WQ, 1) @ np.round(X @ WK, 1).T / 2)
for j in range(9):
    top = np.argsort(-A[j])[:2]
    print(SENT[j].ljust(11), [(SENT[k], round(float(A[j, k]), 2)) for k in top])
print("WQ = np.array(" + repr(WQ.tolist()) + ")")
print("WK = np.array(" + repr(WK.tolist()) + ")")
