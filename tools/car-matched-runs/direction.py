import json, sys, numpy as np
from pathlib import Path
w = lambda a: (a+np.pi) % (2*np.pi)-np.pi
for n in sys.argv[1:]:
    d = Path(n); D = []
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l); q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x = q["cartesian"]; lm = np.asarray(q["controllers"]) == "lmppi"
        for i in range(1, len(x)-2):
            if not lm[i] or x[i:i+2,3].min() < 2.5 or abs(x[i+1,3]-x[i,3]) > .5: continue
            p = x[i+1,:2]-x[i,:2]; c = np.arctan2(p[1], p[0]); mid = x[i,4]+w(x[i+1,4]-x[i,4])/2
            D.append((x[i:i+2,5].mean(), w(c-mid), x[i:i+2,6].mean(), w(x[i+1,4]-x[i,4])/.1, np.hypot(*p)/.1/x[i:i+2,3].mean(), x[i:i+2,2].mean(), x[i:i+2,3].mean()))
    D = np.array(D); print(d.name, len(D)); a = np.c_[D[:,0]]
    for lo, hi in ((-2,-.4),(-.2,.2),(.4,1),(1,1.6),(1.6,2.5)):
        m = (D[:,0]>=lo)&(D[:,0]<hi)
        if m.sum() > 15: print(f"  yaw rate {lo}..{hi} n {m.sum()}: travel direction minus heading {np.median(D[m,1]):+.3f} | slip state {np.median(D[m,2]):+.3f} | heading change rate {np.median(D[m,3]):+.2f} vs yaw rate {np.median(D[m,0]):+.2f} | distance/speed {np.median(D[m,4]):.3f}")
    k = np.polyfit(D[:,0], D[:,1]-D[:,2], 1); print(f"  (direction - heading - slip) = {1000*k[0]:+.0f} ms x yaw rate")
