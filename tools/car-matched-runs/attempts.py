import sys,json,numpy as np
from pathlib import Path
d=Path(sys.argv[1]);P=np.load(d/'planner_steps.npy');cur=0
for l in open(d/'trajectories/index.jsonl'):
    r=json.loads(l);z=np.load(d/'trajectories'/r['file'],allow_pickle=True);f=z['frenet'];lm=np.asarray(z['controllers'])=='lmppi'
    if not lm.any():continue
    k=int(lm.sum());q=P[cur:cur+k];cur+=k
    print(f"#{r['attempt_id']} {r['outcome']} {r.get('termination_reason')} {len(z['controls'])*.1:.1f}s reached s {f[:,0].max():.0f} last s {f[-1,0]:.0f} v {f[-1,3]:.1f} ey {f[-1,1]:.2f} top {f[:,3].max():.1f} mean {f[:,3].mean():.1f} | no legal {np.mean(q[:,3]==0):.0%}, last 15 legal {q[-15:,3].astype(int).tolist()} near-laps {q[-15:,2].astype(int).tolist()}")
    print("   speeds last 3 s",np.round(f[-30::3,3],1).tolist(),"steer",np.round(f[-30::3,2],2).tolist(),"ey",np.round(f[-30::3,1],2).tolist())
