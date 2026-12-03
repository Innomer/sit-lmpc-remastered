import sys,json,numpy as np
from pathlib import Path
for a in sys.argv[1:]:
    d=Path(a);U=[];X=[];G=[];ids=[]
    for l in open(d/'trajectories/index.jsonl'):
        r=json.loads(l);z=np.load(d/'trajectories'/r['file'],allow_pickle=True);lm=np.asarray(z['controllers'])=='lmppi';u=z['controls'];U.append(u);X.append(z['cartesian'][:len(u)]);G.append(lm);ids+= [r['attempt_id']]*len(u)
    U,X,G,ids=np.concatenate(U),np.concatenate(X),np.concatenate(G),np.array(ids)
    ms=d/'measured_states.npz'
    if ms.exists():
        M=np.load(ms,allow_pickle=True)['log'];assert len(M)==len(U),(len(M),len(U));V=M[:,4];PX=M[:,8:15]
        print(d.name,'| stored state equals the planner start state: max diff %.1e; differs from the measured (now) state by %.2f m median'%(0 if np.allclose(X[G][:,:5],PX[G][:,:5],atol=1e-3) else np.abs(X[G][:,:4]-PX[G][:,:4]).max(),np.median(np.hypot(*(X[G][:,:2]-M[G][:,1:3]).T))))
    else:V=X[:,3];print(d.name)
    for who,sel in(('learned',G),('warm-up',~G)):
        if sel.sum()<50:continue
        out=[]
        for D in range(0,7):
            i=np.arange(8,len(U)-4);i=i[sel[i]&(ids[i-8]==ids[i+3])&(V[i]>1.5)]
            real=(V[i+2]-V[i])/.2;cmd=(U[i-D,1]+U[i-D+1,1])/2
            c=np.corrcoef(real,cmd)[0,1];g=np.polyfit(cmd,real,1);out.append((c,D,g[0],g[1],len(i)))
        c,D,g,b,n=max(out)
        s=(sel&(V>1.5));i=np.flatnonzero(s);pos=U[i,1]>1
        print(f"   {who}: real acceleration = {g:.2f} x commanded {b:+.2f} m/s2, best at {D*100} ms after the command (corr {c:.2f}, n {n}) | commanded mean {U[i,1].mean():+.2f}; real mean {np.mean((V[1:]-V[:-1])[i[i<len(V)-1]][np.abs((V[1:]-V[:-1])[i[i<len(V)-1]])<1])/.1:+.2f}")
