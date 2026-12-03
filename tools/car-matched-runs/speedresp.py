import numpy as np
from pathlib import Path
K=Path.home()/'sim_ws/keep/fix-runs'
def run(name,f,wheel=1.0):
    Z=np.load(f);od,dr=Z['odom'],Z['drive'];t=np.arange(max(od[0,0],dr[0,0])+1,min(od[-1,0],dr[-1,0])-1,.02)
    v=np.interp(t,od[:,0],od[:,2]/wheel);i=np.searchsorted(dr[:,0],t,side='right')-1;c=dr[i,2];fresh=(t-dr[i,0])<.15
    S=2;a=np.zeros_like(v);a[S:-S]=(v[2*S:]-v[:-2*S])/(2*S*.02)
    print('==',name)
    for who,sg in(('speeding up',1),('braking',-1)):
        best=None
        for D in range(0,25):
            e=np.roll(c,D)-v;k=fresh&(v>.7)&(np.roll(c,D)>.5)&(sg*e>.08)&(sg*e<1.0);k[:60]=k[-60:]=False
            if k.sum()<150:continue
            r=np.corrcoef(e[k],a[k])[0,1];g=(e[k]@a[k])/(e[k]@e[k])
            if best is None or r>best[0]:best=(r,D,g,k.sum(),np.median(np.abs(e[k])),np.percentile(sg*a[k],95))
        if best:print(f"   {who}: acceleration = {best[2]:.1f} x (target - speed), delay {best[1]*20} ms, corr {best[0]:.2f}, n {best[3]}, typical gap {best[4]:.2f} m/s, strong {best[5]:.1f} m/s2")
for q in('011758','005457','002314'):run('REAL '+q,next(K.glob(f'real-*{q}.npz')))
run('REAL mppi 2 Dec',K/'mppi-sig.npz')
run('SIM clean rule: 4.8 speeding up, 19 braking',K/'car-bike-limit-sig.npz',1.03)
