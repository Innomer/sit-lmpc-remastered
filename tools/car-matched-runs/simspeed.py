import sys,numpy as np
from pathlib import Path
for a in sys.argv[1:]:
    d=Path(a);z=np.load(d/'car_log.npz',allow_pickle=True);q=z['log'];C=list(z['columns']);g=lambda n:q[:,C.index(n)]
    t,v,x,y,r,yaw=g('time'),g('speed')/1.03,g('x'),g('y'),g('imu_yaw_rate')/1.01,np.unwrap(g('yaw'))
    cs=np.r_[0,np.cumsum((v[1:]+v[:-1])/2*np.diff(t))];cr=np.r_[0,np.cumsum((r[1:]+r[:-1])/2*np.diff(t))]
    for lo,hi in((1.5,2.5),(2.5,3.5),(3.5,6)):
        R=[];Q=[]
        for s in np.arange(t[0],t[-1]-.5,.1):
            i,j=np.searchsorted(t,[s,s+.4])
            if j>=len(t) or j-i<10 or np.diff(t[i:j+1]).max()>.2 or not lo<v[i:j].min()<=v[i:j].max()<hi+1:continue
            dist=np.hypot(x[j]-x[i],y[j]-y[i]);dt=cs[j]-cs[i]
            if dist>4:continue
            R.append(dist/dt)
        if len(R)>20:print(f"{d.name} {lo}-{hi} m/s: n {len(R)} moved/reported median {np.median(R):.3f} p10 {np.percentile(R,10):.2f} p90 {np.percentile(R,90):.2f}")
