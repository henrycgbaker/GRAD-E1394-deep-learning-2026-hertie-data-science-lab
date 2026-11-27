"""Shared example for the S6 (attention) figures that work on the square, self-attention case
(d2-s6-attention-matmul-self, d2-s6-attention-variants, d2-s6-causal-mask-build).

Sentence "the court overturned the ban" (n = 5), token vectors X (n x d, d = 3, small integers; the two "the" share one
row, as they would with no position information) and three learned projections W_Q, W_K, W_V (d x 2, small integers),
so Q, K, V and every score are integers the class can check.  Picked by search so that the weights read:
"the" -> "ban", "court" -> "overturned", "overturned" -> "ban", "ban" -> "overturned"; with the causal mask the
rounded rows still sum to 1.  Same grammar as d2_s5_attn_common (Q blue, K ochre, V teal, A plum tints).
Running this file does nothing."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from d2_s5_attn_common import softmax

SENT5 = ["the", "court", "overturned", "the", "ban"]
XT = {"the": [1, 0, 0], "court": [0, 1, 1], "overturned": [0, 0, 1], "ban": [0, 1, 0]}
X5 = np.array([XT[w] for w in SENT5], float)
WQ5 = np.array([[2, 0], [-1, 2], [0, -1]], float)
WK5 = np.array([[-1, 1], [2, 0], [-1, 2]], float)
WV5 = np.array([[1, 0], [0, 2], [1, 1]], float)
Q5, K5, V5 = X5 @ WQ5, X5 @ WK5, X5 @ WV5
DK5 = 2
S5 = Q5 @ K5.T                                   # integer scores
ST5 = S5 / np.sqrt(DK5)
A5 = softmax(ST5)
O5 = A5 @ V5
FUT5 = np.triu(np.ones((5, 5), bool), 1)          # key later than query
AC5 = softmax(np.where(FUT5, -np.inf, ST5))       # causal weights
OC5 = AC5 @ V5
assert np.allclose(A5.round(2).sum(1), 1) and np.allclose(AC5.round(2).sum(1), 1)
assert list(A5.argmax(1)) == [4, 2, 4, 4, 2]
