import json, numpy as np
from pathlib import Path
R = ["car-bike-matched","car-bike-wheel","car-bike-grip07b","car-v11-matched","car-v11-wheel","car-v11-nocorr","car-v11-memfix","car-v11-grip07","car-v11-grip07b","car-v11-slowfirst"]
def seg(f, x, u, a, b):
    m = (f[:len(u),0] >= a) & (f[:len(u),0] < b)
    m[:1] = False
    if m.sum() < 3: return None
    return f[:len(u)][m,3].mean(), f[:len(u)][m,3].max(), np.abs(f[:len(u)][m,1]).max(), np.abs(x[:len(u)][m,5]).max(), np.abs(np.diff(u[m,0])).mean()
for n in R:
    d = Path("results/dryrun")/n
    if not (d/"plan_log.npz").exists():
        print(n, "no plan log yet"); z = None
    else:
        z = np.load(d/"plan_log.npz"); S = z["state"]; P = np.load(d/"planner_steps.npy")
    print("==", n); k = 0; done = False
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l); k += 1
        if r["attempt_id"] < 4: continue
        q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, f, u = q["cartesian"], q["frenet"], q["controls"]
        ok = r["outcome"] == "success"
        s = f[1:,0]; end = s[-1]
        row = f"{r['attempt_id']:3d} {'done' if ok else 'FAIL'} {'after ' if done else 'before'} end {end:5.1f}"
        for a, b in ((2,6),(6,10),(34,39),(39,44)):
            v = seg(f, x, u, a, b)
            row += " | " + (f"v {v[0]:.2f} ey {v[2]:.2f} yaw {v[3]:.1f}" if v else "        -         ")
        if z is not None:
            c = []
            for i in range(1, len(u)):
                if not 2 <= f[i,0] < 6: continue
                j = np.flatnonzero(np.abs(S[:,0]-x[i,0])+np.abs(S[:,1]-x[i,1]) < 1e-3)
                if len(j): c.append((np.abs(z["frenet"][j[0],:,1]).max(), z["frenet"][j[0],-1,3], P[j[0],3]))
            if c: c = np.array(c); row += f" | 2-6 m plans: widest {c[:,0].mean():.2f} end v {c[:,1].mean():.2f} zero-legal {np.mean(c[:,2]==0):.2f}"
        print(row); done = done or ok
