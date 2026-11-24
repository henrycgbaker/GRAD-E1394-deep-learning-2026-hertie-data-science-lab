"""Toy numbers for the S6 cross-attention figures (d2-s6-cross-xattn, d2-s6-cross-steps): X_target (the German being
written, n = 6 x d = 4) and X_source (the English, m = 5 x d = 4), integer entries; three different non-identity
projections W_Q, W_K, W_V (4 x 3).  Q = X_target W_Q, K = X_source W_K, V = X_source W_V; weights A = softmax(Q K^T /
sqrt(3)) (6 x 5), output Z = A V.  Found by random search so that das -> the, Gericht -> court, hob and auf ->
overturned, Verbot -> ban.  The two "das" and the two "the" share one row (no position information).
Separate from d2_s5_attn_common on purpose: the S5 figures keep ENC/DEC.  Running this file does nothing."""
import numpy as np

XS = np.array([[0, 0, 1, 2], [1, 2, 1, 1], [2, 1, 1, 0], [0, 0, 1, 2], [2, 0, -1, 2]], float)
XT = np.array([[2, 2, -1, -1], [1, 0, -1, -1], [-1, 0, 2, 2], [2, 2, -1, -1], [0, 0, 1, 0], [2, 2, 0, 1]], float)
WQ_X = np.array([[0, 0, -1], [0, 1, -1], [1, 0, -1], [1, 1, -1]], float)
WK_X = np.array([[0, -1, 0], [0, -1, 1], [-1, 1, 1], [-1, -1, 1]], float)
WV_X = np.array([[0, 1, 1], [0, 0, 1], [0, 0, -1], [1, 0, 1]], float)
Q_X, K_X, V_X = XT @ WQ_X, XS @ WK_X, XS @ WV_X


def _softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


S_X = Q_X @ K_X.T / np.sqrt(3)
A_X = _softmax(S_X)
C_X = A_X @ V_X
assert list(A_X.argmax(1)) == [0, 1, 2, 0, 4, 2] and A_X[:, 2][[2, 5]].min() > 0.7
