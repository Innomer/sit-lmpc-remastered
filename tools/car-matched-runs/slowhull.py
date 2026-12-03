import json, numpy as np
from pathlib import Path
B = [0,3.2,3.5,3.75,4.0,4.3,9]
T = {}
for n in ["car-bike-matched","car-bike-wheel","car-v11-wheel","car-v11-nocorr","car-v11-memfix","car-v11-grip07","car-v11-grip07b"]:
    d = Path("results/dryrun")/n; z = np.load(d/"plan_log.npz"); S, F = z["state"], z["frenet"]; P = np.load(d/"planner_steps.npy")
    w = []
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l); q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, f = q["cartesian"], q["frenet"]
        if r["attempt_id"] < 4: w.append(f[:,3].max()); continue
        for i in range(1, len(x)-1):
            j = np.flatnonzero(np.abs(S[:,0]-x[i,0])+np.abs(S[:,1]-x[i,1]) < 1e-3)
            if not len(j): continue
            s = f[i,0]; k = "3-10 m" if 3 <= s < 10 else "32-42 m" if 32 <= s < 42 else None
            if k: T.setdefault(k, []).append((F[j[0],-1,3], P[j[0],5], P[j[0],2]))
        if r["outcome"] == "success": break
    print(n, "warm-up top speed", np.round(w, 2))
for k, v in T.items():
    v = np.array(v); print(k, "before the first finished learned lap: plan end speed -> share whose end is near stored laps, median share of plans near")
    for a, b in zip(B, B[1:]):
        m = (v[:,0] >= a) & (v[:,0] < b)
        if m.sum(): print(f"   {a}-{b}: {np.mean(v[m,1] <= 0.03):.2f}  {np.median(v[m,2]):.0f}/256  n {m.sum()}")
