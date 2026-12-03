import sys,numpy as np,jax,jax.numpy as jnp
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.dynamics.ensemble import predictor_rollout
L0=.3302
c=load_config('results/dryrun/car-bike/config.yaml');_,st=build_vehicle_dynamics(c)
print('model steady yaw gain (r*L/(v*delta)):',end=' ')
for v in(2.,3.,4.,5.):
    for de in(.05,.15):
        s=jnp.array([0,0,de,v,0,v*de/L0,0],jnp.float32);x=np.asarray(predictor_rollout(st,s,jnp.zeros((8,2))))[-1];print(f"v{v:.0f} d{de}: {x[5]*L0/(x[3]*np.tan(de)):.2f}",end='  ')
print()
for a in sys.argv[1:]:
    d=Path(a);z=np.load(d/'car_log.npz',allow_pickle=True);q=z['log'];C=list(z['columns']);g=lambda n:q[:,C.index(n)]
    t,v,r,cmd,yaw=g('time'),g('speed'),g('imu_yaw_rate'),g('steering_command'),np.unwrap(g('yaw'))
    tt=np.arange(t[0],t[-1],.01);i=np.searchsorted(t,tt,side='right')-1;gap=(tt-t[i])<.1
    v,r,cmd=np.interp(tt,t,v),np.interp(tt,t,r),cmd[i]
    print(d.name,'log rate %.0f Hz'%(1/np.median(np.diff(t))))
    for lo,hi in((1.5,2.5),(2.5,3.5),(3.5,5.5)):
        k=gap&(v>lo)&(v<hi)&np.isfinite(r)&np.isfinite(cmd);best=[]
        for D in range(0,100,1):
            u=np.roll(cmd,D);m=k.copy();m[:110]=False;X=v[m]*np.tan(u[m])/L0;Y=r[m];gain=(X@Y)/(X@X);best.append((np.sqrt(np.mean((Y-gain*X)**2)),D*10,gain))
        e,D,gain=min(best);print(f"  {lo}-{hi} m/s n {k.sum()}: best delay command->yaw rate {D} ms, gain {gain:.2f}, leftover {e:.2f} rad/s of {np.std(r[k]):.2f}; at 200 ms leftover {best[20][0]:.2f}")
