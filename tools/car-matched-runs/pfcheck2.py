import numpy as np
from pathlib import Path
K=Path.home()/'sim_ws/keep/fix-runs'
def run(name,f):
    Z=np.load(f);pf,od,dr=Z['pf'],Z['odom'],Z['drive']
    if np.median(np.diff(pf[:,0]))<.01:pf=pf[::5]
    t=pf[:,0];yaw=np.unwrap(pf[:,4]);v=np.interp(t,od[:,0],od[:,2]);x,y=pf[:,2],pf[:,3]
    n=len(t);m=4;R=[];H=[];tr=[]
    for i in range(m,n-m):
        s=slice(i-m,i+m+1);T=t[s]-t[i]
        if v[s].min()<.8 or np.ptp(T)>.25 or np.hypot(np.diff(x[s]),np.diff(y[s])).max()>.5:continue
        A=np.c_[np.ones(2*m+1),T,T**2,T**3];P=A@np.linalg.pinv(A);k=np.sqrt(1-P[m,m])
        ex,ey,eh=(q[i]-(P[m]@q[s]) for q in(x,y,yaw));c,sn=np.cos(yaw[i]),np.sin(yaw[i])
        R.append(((ex*c+ey*sn)/k,(-ex*sn+ey*c)/k));H.append(eh/k)
    R,H=np.array(R),np.array(H);r=lambda q:(np.percentile(q,84)-np.percentile(q,16))/2
    print(f"== {name}: driving samples {len(R)}, speed while driving median {np.median(v[v>.8]):.1f} top {v.max():.1f} m/s\n   step-to-step PF noise: along {r(R[:,0])*100:.2f} cm, sideways {r(R[:,1])*100:.2f} cm, heading {r(H):.4f} rad | 1 in 100 worse than: {np.percentile(np.hypot(*R.T),99)*100:.1f} cm")
    tt=np.arange(t[0]+1,t[-1]-1,.01);V=np.interp(tt,od[:,0],od[:,2]);cs=np.r_[0,np.cumsum(V[:-1]*.01)];X,Y,W=(np.interp(tt,t,q) for q in(x,y,yaw));B=[]
    for lo,hi in((.8,2),(2,3.5),(3.5,7)):
        B=[]
        for i in range(0,len(tt)-110,10):
            j=i+100
            if V[i:j].min()<lo or V[i:j].max()>hi or np.ptp(W[i:j])>.12 or abs(V[j]-V[i])>.3:continue
            if np.hypot(np.diff(X[i:j:5]),np.diff(Y[i:j:5])).max()>.8:continue
            B.append(np.hypot(X[j]-X[i],Y[j]-Y[i])/(cs[j]-cs[i]))
        if len(B)>15:print(f"   PF distance / wheel distance on straights, {lo}-{hi} m/s: median {np.median(B):.3f} (p10 {np.percentile(B,10):.3f}, p90 {np.percentile(B,90):.3f}, n {len(B)})")
    S=8;wp=np.zeros_like(tt);wp[S:-S]=(W[2*S:]-W[:-2*S])/(2*S*.01);i=np.clip(np.searchsorted(dr[:,0],tt,side='right')-1,0,None);cmd=V*np.tan(dr[i,3])/.33;cmd=np.convolve(cmd,np.ones(2*S)/(2*S),'same')
    k=(V>.8);k[:100]=k[-100:]=False;k&=(tt-dr[i,0])<.2;q=[np.corrcoef(np.roll(cmd,d)[k],wp[k])[0,1] for d in range(0,60)];d=int(np.argmax(q));print(f"   steering command to PF heading: {d*10} ms (corr {max(q):.2f}, n {k.sum()})")
run('NEW PF, mppi 2 Dec',K/'mppi-sig.npz')
for q in('011758','005457','002314'):run('OLD PF '+q,next(K.glob(f'real-*{q}.npz')))
run('SIM (2 cm, 0.01 rad, wheel 1.03)',K/'car-bike-limit-sig.npz')
