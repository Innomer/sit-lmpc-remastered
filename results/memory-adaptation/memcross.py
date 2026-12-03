"""Train the normal/low grip classifier on one grip-drop run and test it on the other.   python memcross.py <K> <run a> <run b>"""
import sys
import numpy as np
K, a, b = sys.argv[1:4]
def feats(n):
    q = np.load(f"{K}/{n}-memtest.npz")
    m = q["x0"][:, 3] > 3
    return q["lap"][m], np.concatenate([q["h"], q["z"]], 1)[m], q["x0"][m][:, [2, 3, 5, 6]]
def fit(Z, y):
    m, sd = Z.mean(0), Z.std(0)+1e-6
    A = np.c_[(Z-m)/sd, np.ones(len(Z))]
    W = np.where(y > 0, .5/(y > 0).sum(), .5/(y < 0).sum())*len(y)
    c = np.linalg.solve(A.T@(A*W[:, None])+300*np.eye(A.shape[1]), A.T@(W*y))
    return lambda Q: np.c_[(Q-m)/sd, np.ones(len(Q))]@c
def square(Z):
    return np.concatenate([Z, Z**2, Z[:, :1]*Z[:, 1:], Z[:, 1:2]*Z[:, 2:]], 1)
for train, test in ((a, b), (b, a)):
    l, Z, S = feats(train)
    l2, Z2, S2 = feats(test)
    y = np.where(l >= 9, 1., -1.)
    for name, A, B in (("v11 memory", Z, Z2), ("state only", square(S), square(S2))):
        o = fit(A, y)(B) > 0
        per = [int(round(100*o[l2 == q].mean())) for q in np.unique(l2)]
        print(f"trained on {train}, tested on {test}, {name}: low grip called in {100*o[l2 < 9].mean():.0f}% of moments before the drop, {100*o[l2 >= 9].mean():.0f}% after | per lap from 4: {per}")
