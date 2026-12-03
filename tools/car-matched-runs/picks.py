import json,sys,numpy as np
from scipy.stats import spearmanr
LEN=61.7784
for n in sys.argv[1:]:
    d="results/dryrun/"+n+"/"; S=np.load(d+"planner_steps.npy"); k=0; R=[]
    for lap,l in enumerate(open(d+"trajectories/index.jsonl"),1):
        r=json.loads(l); q=np.load(d+"trajectories/"+r["file"],allow_pickle=True); m=len(q["controls"])
        if "lmppi" not in [str(c) for c in q["controllers"]]: continue
        a=S[k:k+m]; k+=m; idx,nc=a[:,6],a[:,7]; R.append((lap,m/10,100*np.mean((idx>=252)&(idx<=254)),100*np.mean(idx==255),100*np.mean((nc!=idx)&(nc>=0)),100*np.mean(a[:,4]<1),np.mean(a[:,2]),np.mean(a[:,3])))
    R=np.array(R); print("==",n,"rows used",k,"of",len(S)); print("lap time | slower plans 252-254 % | last plan 255 % | picked differently without clearance % | no allowed plan % | plans inside hull | inside walls")
    for r in R: print(f"{int(r[0]):3d} {r[1]:5.1f} | {r[2]:4.0f} | {r[3]:4.0f} | {r[4]:4.0f} | {r[5]:4.0f} | {r[6]:4.0f} | {r[7]:4.0f}")
    T=R[2:]; print("rank correlation with lap time (after the limit): slower plans %.2f, last plan %.2f, together %.2f, clearance changed the pick %.2f"%tuple(spearmanr(T[:,1],x)[0] for x in (T[:,2],T[:,3],T[:,2]+T[:,3],T[:,4])))
