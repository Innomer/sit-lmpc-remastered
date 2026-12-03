import sys,json,numpy as np,jax,jax.numpy as jnp
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.dynamics.ensemble import predictor_rollout
w=lambda a:(a+np.pi)%(2*np.pi)-np.pi
for a in sys.argv[1:]:
    d=Path(a);c=load_config(str(d/'config.yaml'));_,st=build_vehicle_dynamics(c);sc=np.asarray(st.action_scale);H=5
    roll=jax.jit(jax.vmap(lambda s,v:predictor_rollout(st,s,v)));S=[];U=[];T=[]
    for l in open(d/'trajectories/index.jsonl'):
        r=json.loads(l);z=np.load(d/'trajectories'/r['file'],allow_pickle=True);x,u=z['cartesian'],z['controls']/sc;lm=np.asarray(z['controllers'])=='lmppi'
        for t in range(len(u)-H):
            if lm[t] and x[t,3]>1.5:S.append(x[t]);U.append(u[t:t+H]);T.append(x[t+1:t+H+1])
    S,U,T=(np.asarray(q,np.float32) for q in (S,U,T));P=np.asarray(roll(jnp.asarray(S),jnp.asarray(U)))[:,-H:]
    dx,dy=P[:,4,0]-T[:,4,0],P[:,4,1]-T[:,4,1];th=S[:,4];L=-dx*np.sin(th)+dy*np.cos(th);A=dx*np.cos(th)+dy*np.sin(th)
    dh=w(P[:,4,4]-T[:,4,4]);dd=P[:,4,2]-T[:,4,2];dv=P[:,4,3]-T[:,4,3]
    k=(S[:,3]>=3.5);v=S[k,3];ay=v*S[k,5]
    print(f"{d.name} v>3.5 n {k.sum()} | 0.5 s errors (pred-real): sideways mean {L[k].mean()*100:+.0f} sd {L[k].std()*100:.0f} cm, heading mean {np.degrees(dh[k].mean()):+.1f} sd {np.degrees(dh[k].std()):.1f} deg, steering sd {dd[k].std():.3f} rad, speed mean {dv[k].mean():+.2f} sd {dv[k].std():.2f} m/s, along mean {A[k].mean()*100:+.0f} sd {A[k].std()*100:.0f}")
    for n,q in(("lateral accel",ay),("heading err",dh[k]),("steering err",dd[k]),("steering now",S[k,2]),("steer rate cmd",U[k,0,0]),("end steering",P[k,4,2])):print(f"    corr of sideways error with {n}: {np.corrcoef(L[k],q)[0,1]:+.2f}",end='')
    print(f"\n    steering in prediction beyond 0.24: {np.mean(np.abs(P[k][:,:,2])>.245):.0%}, recorded steering max {np.abs(T[k][:,:,2]).max():.2f}, |ay| median {np.median(abs(ay)):.1f} p90 {np.percentile(abs(ay),90):.1f}")
