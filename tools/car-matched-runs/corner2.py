import json, numpy as np
from pathlib import Path
R = ["car-bike-matched","car-bike-wheel","car-bike-grip07b","car-v11-nocorr","car-v11-memfix","car-v11-grip07","car-v11-grip07b","car-v11-slowfirst"]
G = np.arange(34, 52, 1.0)
W, good, slow, bad = [], [], [], []
for n in R:
    d = Path("results/dryrun")/n
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l)
        if n == "car-bike-grip07b" and r["attempt_id"] > 14: continue
        f = np.load(d/"trajectories"/r["file"], allow_pickle=True)["frenet"][1:]
        ok = r["outcome"] == "success"; s, e = f[:-1], f[-1,0]
        if not ok and not 34 <= e < 52: continue
        m = np.argmax(s[:,0] > 33.5) if (s[:,0] > 33.5).any() else 0
        s = s[m:]; s = s[(s[:,0] < 53)]
        row = np.array([[np.interp(g, s[:,0], s[:,c], right=np.nan) for g in G] for c in (3,1,4)])
        mn = s[(s[:,0] > 38) & (s[:,0] < 50), 3].min()
        (W if r["attempt_id"] < 4 else bad if not ok else slow if mn < 2 else good).append((n, r["attempt_id"], row, mn, r["termination_reason"], e))
print("s       ", " ".join(f"{g:5.0f}" for g in G))
for k, v in (("warm-up",W),("smooth",good),("slow",slow),("failed",bad)):
    a = np.array([q[2] for q in v]); print(k, len(v))
    for i, c in enumerate(("speed","ey","head")): print(f"  {c:6s}", " ".join(f"{x:5.2f}" for x in np.nanmedian(a[:,i], axis=0)))
    print("  |ey|-sd", " ".join(f"{x:5.2f}" for x in np.nanstd(a[:,1], axis=0)))
for q in bad: print(q[0], q[1], q[4], f"end {q[5]:.1f}")
from collections import Counter
print("slow passes", Counter(q[0] for q in slow)); print("smooth", Counter(q[0] for q in good))
