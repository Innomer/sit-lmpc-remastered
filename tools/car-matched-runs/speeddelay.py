import numpy as np
from pathlib import Path
K=Path.home()/'sim_ws/keep/fix-runs'
def fit(name,t0,c0,tv,v0):
    t=np.arange(max(t0[0],tv[0])+1,min(t0[-1],tv[-1])-1,.01);v=np.interp(t,tv,v0);i=np.searchsorted(t0,t,side='right')-1;c=c0[i];fresh=(t-t0[i])<.25
    seg=[]
    n=100
    for s in range(60,len(t)-n-1,n):
        k=slice(s-60,s+n)
        if fresh[k].all() and v[k].min()>.6 and c[k].min()>.4:seg.append(s)
    out=[]
    for D in range(0,41,2):
        for Ku in (3,4,5,6,8,10,14,20):
            # free-running speed from each segment start: v' = K (c(t-D)-v), measured speed used only at the start
            E=[]
            x=v[np.array(seg)].copy();S=np.array(seg);e=np.zeros(len(seg))
            for j in range(n):
                g=c[S+j-D]-x;x=x+np.clip(Ku*g,-9.5,9.5)*.01;e+=(x-v[S+j+1])**2
            out.append((np.sqrt(np.median(e/n)),D*10,Ku))
    out.sort();byD={}
    for e,D,k in out:byD.setdefault(D,(e,k))
    base=np.sqrt(np.median([np.mean((v[s]-v[s+1:s+n+1])**2) for s in seg]))
    print(f"{name}: {len(seg)} windows of 1 s | best delay {out[0][1]} ms with gain {out[0][2]} (error {out[0][0]:.3f} m/s; constant speed {base:.3f}) | error at delay 0/60/100/160/200/260/300 ms: "+' '.join('%.3f'%byD[D][0] for D in(0,60,100,160,200,260,300)))
for n in('car-bike-limit','car-bike-clean'):
    z=np.load(f'results/dryrun/{n}/car_log.npz',allow_pickle=True);q=z['log'];C=list(z['columns']);w=1.03 if n.endswith('limit') else 1.
    f=K/f'{n}-sig.npz'
    fit('SIM '+n+' (true 200 ms)',q[:,0],q[:,C.index('speed_command')],q[:,0],q[:,C.index('speed')]/w)
for q in('011758','005457','002314'):
    Z=np.load(next(K.glob(f'real-*{q}.npz')));fit('REAL '+q,Z['drive'][:,0],Z['drive'][:,2],Z['odom'][:,0],Z['odom'][:,2])
Z=np.load(K/'mppi-sig.npz');fit('REAL mppi 2 Dec',Z['drive'][:,0],Z['drive'][:,2],Z['odom'][:,0],Z['odom'][:,2])
