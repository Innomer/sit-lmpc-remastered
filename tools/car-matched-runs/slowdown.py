import json,sys,numpy as np
from pathlib import Path
LEN=61.7784; B=np.arange(0,61,4)
for n in sys.argv[1:]:
    d=Path("results/dryrun")/n; print("==",n,"| seconds per 4 m; fastest lap, then each lap minus the fastest")
    T=[];V=[]
    for l in open(d/"trajectories/index.jsonl"):
        r=json.loads(l); q=np.load(d/"trajectories"/r["file"],allow_pickle=True); s=q["frenet"][:,0].copy(); s[:5][s[:5]>LEN/2]-=LEN; s=np.maximum.accumulate(np.r_[s[:-5],np.where(s[-5:]<LEN/2,s[-5:]+LEN,s[-5:])]); t=np.arange(len(s))*.1
        T.append(np.diff(np.interp(B,s,t))); V.append(q["cartesian"][:,3])
    R=np.array(T)[3:]; b=int(np.argmin(R.sum(1))); print("      "," ".join(f"{x:5d}" for x in B[:-1]+2)); print(f"best{b+4:2d}"," ".join(f"{x:5.2f}" for x in R[b]))
    for i,x in enumerate(R-R[b]): print(f"{i+4:4d}  "," ".join(f"{v:+5.2f}" if abs(v)>.08 else "    ." for v in x),f"| {x.sum():+.1f} | top {V[i+3].max():.1f}")
