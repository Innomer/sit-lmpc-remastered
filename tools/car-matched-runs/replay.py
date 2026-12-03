import sys,json,numpy as np,jax,jax.numpy as jnp
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.dynamics.ensemble import predictor_rollout
for a in sys.argv[1:]:
    d=Path(a);c=load_config(str(d/'config.yaml'));_,st=build_vehicle_dynamics(c);sc=np.asarray(st.action_scale)
    H=5;S=[];U=[];T=[];I=[]
    for l in open(d/'trajectories/index.jsonl'):
        r=json.loads(l);z=np.load(d/'trajectories'/r['file'],allow_pickle=True);x,u=z['cartesian'],z['controls'];lm=np.asarray(z['controllers'])=='lmppi'
        for t in range(0,len(u)-H):
            if lm[t] and x[t,3]>1.5: S.append(x[t]);U.append(u[t:t+H]/sc);T.append(x[t+1:t+H+1]);I.append(r['attempt_id'])
    S,U,T=map(np.asarray,(S,U,T))
    roll=jax.jit(jax.vmap(lambda s,v:predictor_rollout(st,s,v)))
    P=np.asarray(roll(jnp.asarray(S,jnp.float32),jnp.asarray(U,jnp.float32)))
    if P.shape[1]==H+1:P=P[:,1:]
    th=T[:,:,4];dx,dy=P[:,:,0]-T[:,:,0],P[:,:,1]-T[:,:,1];la=np.abs(-dx*np.sin(th)+dy*np.cos(th));al=np.abs(dx*np.cos(th)+dy*np.sin(th));yr=np.abs(P[:,:,5]-T[:,:,5])
    print(f"{d.name}: {len(S)} starts")
    for lo,hi in((1.5,2.5),(2.5,3.5),(3.5,4.5),(4.5,8)):
        k=(S[:,3]>=lo)&(S[:,3]<hi)
        if k.sum()<20:continue
        print(f"  {lo}-{hi} m/s n {k.sum()}: sideways median/p90 cm 0.1s {np.median(la[k,0])*100:.1f}/{np.percentile(la[k,0],90)*100:.0f}, 0.3s {np.median(la[k,2])*100:.0f}/{np.percentile(la[k,2],90)*100:.0f}, 0.5s {np.median(la[k,4])*100:.0f}/{np.percentile(la[k,4],90)*100:.0f} | along 0.5s {np.median(al[k,4])*100:.0f} | yaw rate err 0.1s {np.median(yr[k,0]):.2f} 0.3s {np.median(yr[k,2]):.2f} rad/s")
