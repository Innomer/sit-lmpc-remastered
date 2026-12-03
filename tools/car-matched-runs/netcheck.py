import sys, json, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.data.checkpoints import load_value
from sit_lmpc.training.value import predict_value
R = {"car-bike-matched": "first X X ok", "car-bike-wheel": "first ok", "car-v11-wheel": "0/10", "car-v11-nocorr": "first ok, 10/10", "car-v11-memfix": "first ok, 9/10", "car-v11-grip07": "first X X ok", "car-v11-grip07b": "0/17"}
z = np.load("results/dryrun/car-v11-memfix/plan_log.npz"); F = z["frenet"]; S0 = F[:,0]
pick = (S0[:,0] > 0) & (S0[:,0] < 20) & (F[:,-1,3] > 3)
E_ = F[pick][:,-1]; print("plan end states used:", len(E_), "speed %.1f-%.1f" % (E_[:,3].min(), E_[:,3].max()))
out = {}
for n, note in R.items():
    d = Path("results/dryrun")/n/"checkpoints"/"trial-000003"
    if not d.exists(): print(n, "no checkpoint"); continue
    c = load_config(str(d/"config.yaml"))
    snap = load_value(d/"value_model" if not (d/"value_metadata.json").exists() else d, c.value, 0)
    lo, hi = np.asarray(snap.normalization.low), np.asarray(snap.normalization.high)
    P = np.asarray(predict_value(snap, jnp.asarray(E_, jnp.float32), jax.random.key(0), 20))
    # same end state, only sideways position / speed changed
    b = np.zeros((1, 7)); b[0,3] = 4.; grid = []
    for s in np.arange(6, 20, 1.):
        for ey in (-.3, 0, .3): x = b.copy(); x[0,0], x[0,1] = s, ey; grid.append(x[0])
    G = np.asarray(predict_value(snap, jnp.asarray(np.array(grid), jnp.float32), jax.random.key(0), 20)).reshape(-1, 3)
    out[n] = P
    print(f"{n:18s} {note:16s} gen {int(snap.generation)} | trained speeds {lo[3]:.1f}-{hi[3]:.1f} m/s, ey {lo[1]:+.2f}..{hi[1]:+.2f}, allowed correction {lo[-1]:+.2f}..{hi[-1]:+.2f} s | on the same plan ends: mean {P.mean():+.2f}, spread {P.std():.2f} s | left minus right (ey +0.3 vs -0.3) mean {(G[:,2]-G[:,0]).mean():+.2f}, size {np.abs(G[:,2]-G[:,0]).mean():.2f} s")
K = list(out); C = np.corrcoef(np.array([out[k] for k in K])); print("agreement between networks on which plan end is better (1 = same, 0 = unrelated): median %.2f, lowest %.2f" % (np.median(C[np.triu_indices(len(K), 1)]), C.min()))
for i in range(len(K)): print(K[i], np.round(C[i], 2))
