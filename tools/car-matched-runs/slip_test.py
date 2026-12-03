import sys,json,numpy as np,jax,jax.numpy as jnp
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.dynamics.ensemble import predictor_rollout
for a in sys.argv[1:]:
    d=Path(a);c=load_config(str(d/'config.yaml'));_,st=build_vehicle_dynamics(c);sc=np.asarray(st.action_scale);H=5
    roll=jax.jit(jax.vmap(lambda s,v:predictor_rollout(st,s,v)));one=jax.jit(lambda s,v:predictor_rollout(st,s,v))
    A=[];B=[];U=[];T=[]
    for l in open(d/'trajectories/index.jsonl'):
        r=json.loads(l);z=np.load(d/'trajectories'/r['file'],allow_pickle=True);x,u=z['cartesian'].astype(np.float32),z['controls']/sc;lm=np.asarray(z['controllers'])=='lmppi'
        if not lm.any():continue
        b=float(x[0,6]);bs=[b]
        for t in range(len(u)):
            s=x[t].copy();s[6]=b;p=np.asarray(one(jnp.asarray(s),jnp.asarray(u[t:t+1],jnp.float32)))[-1];b=float(p[6]);bs.append(b)
        for t in range(0,len(u)-H):
            if x[t,3]>1.5:
                s=x[t].copy();s[6]=bs[t];A.append(x[t]);B.append(s);U.append(u[t:t+H]);T.append(x[t+1:t+H+1])
    A,B,U,T=(np.asarray(q,np.float32) for q in (A,B,U,T))
    out=[]
    for S in (A,B):
        P=np.asarray(roll(jnp.asarray(S),jnp.asarray(U)));P=P[:,-H:];th=T[:,:,4];dx,dy=P[:,:,0]-T[:,:,0],P[:,:,1]-T[:,:,1];out.append(np.abs(-dx*np.sin(th)+dy*np.cos(th)))
    print(d.name,len(A))
    for lo,hi in((1.5,2.5),(2.5,3.5),(3.5,4.5),(4.5,8)):
        k=(A[:,3]>=lo)&(A[:,3]<hi)
        if k.sum()<20:continue
        print(f"  {lo}-{hi} m/s n {k.sum()}: |slip used - model slip| median {np.median(abs(A[k,6]-B[k,6])):.3f} p90 {np.percentile(abs(A[k,6]-B[k,6]),90):.3f} rad, corr {np.corrcoef(A[k,6],B[k,6])[0,1]:+.2f} | sideways error 0.5 s: as run {np.median(out[0][k,4])*100:.0f}/{np.percentile(out[0][k,4],90)*100:.0f} cm, with model slip {np.median(out[1][k,4])*100:.0f}/{np.percentile(out[1][k,4],90)*100:.0f} cm")
