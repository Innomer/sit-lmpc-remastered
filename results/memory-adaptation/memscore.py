import sys, numpy as np
K = sys.argv[1]; w = lambda a: (a+np.pi)%(2*np.pi)-np.pi
def load(n):
    q = np.load(f"{K}/{n}-memtest.npz"); return {k: q[k] for k in q.files}
def scores(D, laps, state_only=False):
    lap, v = D["lap"], D["x0"][:,3]; keep = np.isin(lap, laps)&(v > 3); lap = lap[keep]; y = (lap >= 9)*2.-1
    Z = D["x0"][keep][:,[2,3,5,6]] if state_only else np.concatenate([D["h"], D["z"]], 1)[keep]
    if state_only: Z = np.concatenate([Z, Z**2, Z[:,:1]*Z[:,1:], Z[:,1:2]*Z[:,2:]], 1)
    out = np.zeros(len(lap))
    for l in laps:
        tr = lap != l; m, sd = Z[tr].mean(0), Z[tr].std(0)+1e-6; A = np.c_[(Z[tr]-m)/sd, np.ones(tr.sum())]
        n1, n0 = (y[tr] > 0).sum(), (y[tr] < 0).sum(); W = np.where(y[tr] > 0, .5/n1, .5/n0)*tr.sum()
        c = np.linalg.solve(A.T@(A*W[:,None])+300*np.eye(A.shape[1]), A.T@(W*y[tr])); out[~tr] = np.c_[(Z[~tr]-m)/sd, np.ones((~tr).sum())]@c
    return lap, y, out
def auc(y, s): r = np.argsort(np.argsort(s)); p = y > 0; return (r[p].sum()-p.sum()*(p.sum()-1)/2)/(p.sum()*(~p).sum())
for n, laps in (("car-v11-grip07c", range(4,14)), ("car-v11-grip07c", range(4,31)), ("car-v11-steerslip2", range(4,14)), ("car-v11-steerslip", range(4,14))):
    D = load(n)
    for so in (False, True):
        l, y, o = scores(D, list(laps), so); lm = np.array([o[l==q].mean() for q in laps])
        print(n, f"laps {laps[0]}-{laps[-1]}", "state only " if so else "v11 memory ", f"held-out lap: steps right {np.mean(.5*((o[y>0]>0).mean()+(o[y<0]<0).mean())):.2f} AUC {auc(y,o):.2f} | lap averages on the right side {sum((lm>0)==(np.array(laps)>=9))}/{len(laps)}", np.round(lm,2)[:12])
