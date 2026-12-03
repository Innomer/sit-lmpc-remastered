import sys,json,numpy as np
from pathlib import Path
for a in sys.argv[1:]:
    d=Path(a);P=np.load(d/'planner_steps.npy');cur=0;R={'mppi':[], 'lmppi':[]};N=[]
    for l in open(d/'trajectories/index.jsonl'):
        r=json.loads(l);z=np.load(d/'trajectories'/r['file'],allow_pickle=True);f=z['frenet'];c=z['controls'];lm=np.asarray(z['controllers'])=='lmppi'
        n=min(len(f),len(c));f,c=f[:n],c[:n];m=f[:,3]>1
        dey=np.diff(f[:,1]);sg=np.sign(f[:,2])
        R['lmppi' if lm.any() else 'mppi'].append((np.std(f[m,1]),np.abs(c[m,0]).mean(),np.mean(np.diff(sg)!=0)*10,np.abs(f[:,1]).max(),np.mean(np.abs(f[m,2])>.23),f[m,3].mean()))
    for k,v in R.items():
        if v:print(d.name,k,"attempts",len(v),"| ey std %.2f | steer-rate cmd %.2f | steering sign flips/s %.1f | max|ey| %.2f | at steering limit %.0f%% | mean speed %.1f"%(*(np.mean(np.array(v),0)*[1,1,1,1,100,1]),))
    print("  no legal plan %.0f%%, none near stored laps %.0f%%"%(100*np.mean(P[:,3]==0),100*np.mean(P[:,2]==0)))
