import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
K, out = sys.argv[1:3]; BLUE, ORANGE, AQUA, INK, MUTED, GRID, BG = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
def load(n): q = np.load(f"{K}/{n}-memtest.npz"); return {k: q[k] for k in q.files}
R, C1, C2 = load(sys.argv[3] if len(sys.argv) > 3 else "car-v11-grip07c"), load("car-v11-steerslip"), load("car-v11-steerslip2")
def feats(D): m = D["x0"][:,3] > 3; return D["lap"][m], np.concatenate([D["h"], D["z"]], 1)[m]
def fit(Z, y):
    m, sd = Z.mean(0), Z.std(0)+1e-6; A = np.c_[(Z-m)/sd, np.ones(len(Z))]; W = np.where(y > 0, .5/(y > 0).sum(), .5/(y < 0).sum())*len(y)
    c = np.linalg.solve(A.T@(A*W[:,None])+300*np.eye(A.shape[1]), A.T@(W*y)); return lambda Q: np.c_[(Q-m)/sd, np.ones(len(Q))]@c
l, Z = feats(R); y = np.where(l >= 9, 1., -1.); laps = np.unique(l); sc = np.zeros(len(l))
for q in laps: sc[l == q] = fit(Z[l != q], y[l != q])(Z[l == q])
f = fit(Z, y); ctr = []
for D in (C1, C2): lc, Zc = feats(D); o = f(Zc); ctr.append((lc, o))
share = lambda l, o: (np.unique(l), np.array([100*np.mean(o[l == q] > 0) for q in np.unique(l)]))
print("share of steps read as low grip: drop run before %.0f%% after %.0f%%; normal-grip runs %s" % (100*np.mean(sc[y<0] > 0), 100*np.mean(sc[y>0] > 0), [f"{100*np.mean(o>0):.0f}%" for _, o in ctr]))
print("per lap", dict(zip(*[a.tolist() for a in share(l, sc)])) ); print([np.round(share(*c)[1]).tolist() for c in ctr])
turn = lambda D: (np.max(np.abs(D["tr"][:,:,3]), 1) > .8) & (D["x0"][:,3] > 3) & D["ok"]
err = lambda D, i: 100*np.hypot(D[f"p{i}"][:,9,0]-D["tr"][:,10,0], D[f"p{i}"][:,9,1]-D["tr"][:,10,1])
fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.2), facecolor=BG, gridspec_kw={"width_ratios": [1.15, .85, 1.15]})
fig.subplots_adjust(left=.045, right=.985, top=.74, bottom=.17, wspace=.22)
fig.text(.045, .955, "v11 adapts to the grip drop inside its memory", fontsize=17, weight="bold", color=INK, va="top")
fig.text(.045, .885, "Car-matched simulator, Levine, grip 1.05 until lap 8, then 0.7. Nobody tells the model. Compared with the car's true motion, above 3 m/s.", fontsize=11, color=MUTED, va="top")
def dress(a, t, s):
    a.set_facecolor(BG); a.set_axisbelow(True); a.grid(axis="y", color=GRID); a.tick_params(labelsize=9, colors=MUTED)
    a.set_title(t, loc="left", fontsize=12, color=INK, weight="bold", pad=24); a.text(0, 1.025, s, transform=a.transAxes, fontsize=9.5, color=MUTED)
    for q in ("top", "right"): a.spines[q].set_visible(False)
a = ax[0]; m = turn(R); mean = lambda i: [err(R, i)[m&(R["lap"] == q)].mean() for q in laps]
a.plot(laps, mean(0), "o-", color=ORANGE, lw=2, ms=5); a.plot(laps, mean(2), "o-", color=BLUE, lw=2, ms=5)
post = laps >= 9; a.plot(laps[post], np.array(mean(1))[post], "--", color=MUTED, lw=1.8); a.text(30, 7.0, "bicycle told the true grip (best case)", color=INK, ha="right", fontsize=10)
a.axvline(8.5, color=INK, lw=1.2); top = 25 if max(mean(0)) < 24 else 29; a.text(8.7, top-.4, "grip drops to 0.7", fontsize=9, color=INK, va="top"); a.set_ylim(0, top); a.set_xlabel("lap", color=MUTED); a.xaxis.set_major_locator(MaxNLocator(integer=True))
a.text(30, mean(0)[-1]+2.6, "bicycle, fixed grip", color=INK, ha="right", fontsize=10); a.text(30.2, mean(2)[-1]+2.1, "v11", color=INK, ha="right", fontsize=10)
dress(a, "1. v11 keeps predicting well", "Error of the position predicted 1 s ahead, in turns [cm]")
a = ax[1]; vals = []
for nm, D in (("Grip drop", R), ("Grip never\nchanged", C1), ("Grip never\nchanged (2)", C2)):
    k = turn(D) & (D["lap"] >= 9); bad = (D["lap"] >= 9); vals.append((nm, err(D, 4)[k].mean(), err(D, 3)[k].mean()))
for i, (nm, good, wrong) in enumerate(vals):
    for dx, v, col in ((-.19, good, BLUE), (.19, wrong, ORANGE)):
        a.bar(i+dx, v, .35, color=col); a.text(i+dx, v+.3, f"{v:.1f}", ha="center", fontsize=9.5, color=INK)
a.set_xticks(range(3), [v[0] for v in vals]); a.set_ylim(0, 24)
a.legend([plt.Rectangle((0,0),1,1,color=BLUE), plt.Rectangle((0,0),1,1,color=ORANGE)], ["memory of another lap from 9 on", "memory of a lap from 4 to 8"], fontsize=9, frameon=False, loc="upper right")
dress(a, "2. Give it the memory of another lap", "Same place and speed, laps from 9 on, same error [cm]")
a = ax[2]
for (lc, o), q in zip(ctr, ("first", "repeat")): a.plot(*share(lc, o), "o-", color=MUTED, lw=1.5, ms=4)
a.plot(*share(l, sc), "o-", color=BLUE, lw=2, ms=5); a.axvline(8.5, color=INK, lw=1.2); a.set_ylim(-3, 108); a.set_xlabel("lap", color=MUTED); a.xaxis.set_major_locator(MaxNLocator(integer=True))
a.text(29.5, 52, "grip-drop run (each lap is\njudged by a classifier trained\non the other laps only)", ha="right", va="center", fontsize=10, color=INK); a.text(14, 26, "two other runs where the grip\nnever changed", fontsize=10, color=INK, va="center")
dress(a, "3. The grip can be read from the memory", "Share of moments a classifier calls low grip, from the memory alone [%]")
fig.savefig(out, dpi=150); print([(v[0].replace("\n"," "), round(v[1],1), round(v[2],1)) for v in vals])
k = turn(R) & (R["lap"] < 9); print("before the drop, in turns: own %.1f, memory before %.1f, memory after %.1f" % tuple(err(R,i)[k].mean() for i in (2,3,4)))
rng = np.random.default_rng(0); kk = turn(R) & (R["lap"] >= 9); d = err(R,3)-err(R,4); L9 = np.arange(9,31); per = np.array([d[kk&(R["lap"]==q)].mean() for q in L9]); print("laps where the wrong memory predicts worse:", (per>0).sum(), "of", len(per)); bs=[rng.choice(per,len(per)).mean() for _ in range(5000)]; print("difference %.1f cm, 95%% %.1f to %.1f" % (per.mean(), *np.percentile(bs,[2.5,97.5])))
