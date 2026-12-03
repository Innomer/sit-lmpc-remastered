import json, numpy as np
from pathlib import Path
R = ["car-bike-matched","car-bike-wheel","car-bike-grip07b","car-v11-matched","car-v11-wheel","car-v11-nocorr","car-v11-memfix","car-v11-grip07","car-v11-grip07b"]
def at(f, p):
    s = f[1:,0]; i = np.flatnonzero((s[:-1] < p) & (s[1:] >= p) & (s[1:]-s[:-1] < 3))
    return np.interp(p, s[i[0]:i[0]+2], f[1:,3][i[0]:i[0]+2]) if len(i) else np.nan
rows = []
for n in R:
    d = Path("results/dryrun")/n; done = False
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l)
        f = np.load(d/"trajectories"/r["file"], allow_pickle=True)["frenet"]
        ok = r["outcome"] == "success"; end = 99 if ok else f[-1,0]
        rows.append((n, r["attempt_id"] < 4, done, end, at(f,4), at(f,6), at(f,38)))
        if r["attempt_id"] >= 4: done = done or ok
for name, col, lo, hi in (("corner 1, speed at 4 m",4,4,20),("corner 1, speed at 6 m",5,6,20),("corner 2, speed at 38 m",6,38,49)):
    print("\n"+name)
    w = [q[col] for q in rows if q[1] and np.isfinite(q[col])]; print(f"  warm-up laps: median {np.median(w):.2f}, range {min(w):.2f}-{max(w):.2f}, n {len(w)}")
    L = [q for q in rows if not q[1] and np.isfinite(q[col]) and q[3] > lo]
    for g, sel in (("all",lambda q:True),("bicycle",lambda q:"bike" in q[0]),("v11",lambda q:"v11" in q[0]),("v11 without the timing bug run/nocorr",lambda q:q[0] in("car-v11-memfix","car-v11-grip07","car-v11-grip07b")),("before first finished lap",lambda q:not q[2]),("after",lambda q:q[2])):
        G = [q for q in L if sel(q)]; v = np.array([q[col] for q in G]); c = np.array([q[3] < hi for q in G])
        e = [0,2.8,3.2,3.6,9] if col == 4 else ([0,3.4,3.8,4.2,9] if col == 5 else [0,4.0,4.3,4.6,9])
        print(f"  {g:38s}", "  ".join(f"{a}-{b}: {c[(v>=a)&(v<b)].sum()}/{((v>=a)&(v<b)).sum()}" for a,b in zip(e,e[1:])), f"| median crash {np.median(v[c]):.2f} pass {np.median(v[~c]):.2f}")
