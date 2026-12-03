import sys,numpy as np
from pathlib import Path
K=Path.home()/'sim_ws/keep/fix-runs'
def run(name,f,trim=None):
    Z=np.load(f);im,pf,od=(Z[k].copy() for k in('imu','pf','odom'))
    if trim:
        a=max(im[0,0],pf[0,0]);im,pf,od=(q[(q[:,0]>a+trim[0])&(q[:,0]<a+trim[1])] for q in(im,pf,od))
    for q in (pf,od):pass
    per=np.median(np.diff(pf[:,0]));
    if per<.01:pf=pf[::5];per=np.median(np.diff(pf[:,0]))
    t0,t1=max(q[0,0] for q in(im,pf,od))+.5,min(q[-1,0] for q in(im,pf,od))-.5
    tt=np.arange(t0,t1,.005);v=np.interp(tt,od[:,0],od[:,2]);yaw=np.interp(tt,pf[:,0],np.unwrap(pf[:,4]));x=np.interp(tt,pf[:,0],pf[:,2]);y=np.interp(tt,pf[:,0],pf[:,3])
    S=20;wp=np.zeros_like(tt);wp[S:-S]=(yaw[2*S:]-yaw[:-2*S])/(2*S*.005)
    C={ax:np.corrcoef(np.interp(tt,im[:,0],im[:,ax])[v>.8],wp[v>.8])[0,1] for ax in(2,3,4)};C={a:(c if np.isfinite(c) else 0.0) for a,c in C.items()};ax=max(C,key=lambda a:abs(C[a]))
    g=np.interp(tt,im[:,0],im[:,ax])*np.sign(C[ax])
    k0=v>.8
    if np.std(g[k0])>10*np.std(wp[k0]):g=np.radians(g);u='deg/s'
    else:u='rad/s'
    print(f"== {name}: {t1-t0:.0f} s, driving (>0.8 m/s) {k0.mean():.0%}, top speed {v.max():.1f} m/s, rates imu {1/np.median(np.diff(im[:,0])):.0f} pf {1/per:.0f} odom {1/np.median(np.diff(od[:,0])):.0f} Hz | gyro axis {'xyz'[ax-2]} unit {u} corr {C[ax]:+.2f}")
    sm=np.convolve(g,np.ones(2*S)/(2*S),'same');L=np.arange(-20,60);res=[]
    for d in L:
        a=np.roll(sm,d);kk=k0.copy();kk[:100]=kk[-100:]=False;res.append(np.corrcoef(a[kk],wp[kk])[0,1])
    d=L[int(np.argmax(res))];print(f"   PF heading behind the gyro by {d*5} ms (corr {max(res):.3f})")
    still=abs(v)<.02
    if still.sum()>400:
        kp=abs(np.interp(pf[:,0],od[:,0],od[:,2]))<.02;ki=abs(np.interp(im[:,0],od[:,0],od[:,2]))<.02;s=np.sign(C[ax])*(np.pi/180 if u=='deg/s' else 1)
        print(f"   still {still.mean():.0%}: gyro mean {im[ki,ax].mean()*s:+.4f} std {im[ki,ax].std()*abs(s):.4f} rad/s | PF step-to-step/sqrt2: pos {np.median(np.hypot(np.diff(pf[kp,2]),np.diff(pf[kp,3])))*100/1.177/1.414:.2f} cm")
    A,B,W=[],[],[];cr=np.r_[0,np.cumsum(g[:-1]*.005)];cs=np.r_[0,np.cumsum(v[:-1]*.005)];lag=max(d,0)
    for i in range(0,len(tt)-600,50):
        j=i+400
        if v[i:j].min()<.8:continue
        q=cr[j]-cr[i];dy=yaw[j+lag]-yaw[i+lag]
        st=np.hypot(np.diff(x[i+lag:j+lag:20]),np.diff(y[i+lag:j+lag:20]))
        if st.max()>1.2:continue
        if abs(q)>1:A.append(dy/q)
        if abs(q)<.2:B.append(np.hypot(x[j+lag]-x[i+lag],y[j+lag]-y[i+lag])/(cs[j]-cs[i]))
    f=lambda q:'n %d median %.3f (p10 %.3f p90 %.3f)'%(len(q),*np.percentile(q,[50,10,90])) if len(q)>3 else 'too few (%d)'%len(q)
    print('   PF turn / gyro turn:',f(A));print('   PF distance / wheel distance, straights:',f(B));sc=np.median(B) if len(B)>3 else 1.
    P=pf[:,0];E=[];H=[]
    ii=np.searchsorted(tt,P-lag*.005);n=4
    for a in range(0,len(P)-n):
        b=a+n
        if ii[a]<1 or ii[b]>=len(tt) or v[ii[a]:ii[b]].min()<.8:continue
        yy=pf[a,4]+np.r_[0,np.cumsum(g[ii[a]:ii[b]-1]*.005)];dx=np.sum(np.cos(yy)*v[ii[a]:ii[b]])*.005*sc;dY=np.sum(np.sin(yy)*v[ii[a]:ii[b]])*.005*sc
        ex,ey=pf[b,2]-pf[a,2]-dx,pf[b,3]-pf[a,3]-dY
        if np.hypot(ex,ey)>1:continue
        E.append((ex*np.cos(yy[-1])+ey*np.sin(yy[-1]),-ex*np.sin(yy[-1])+ey*np.cos(yy[-1])));H.append((pf[b,4]-yy[-1]+np.pi)%(2*np.pi)-np.pi)
    if len(E)>50:
        E,H=np.array(E),np.array(H);r=lambda q:(np.percentile(q,84)-np.percentile(q,16))/2/1.414
        print(f"   PF noise while driving (jump against wheel+gyro over {n*per*1000:.0f} ms, /sqrt2): along {r(E[:,0])*100:.1f} cm, sideways {r(E[:,1])*100:.1f} cm, heading {r(H):.4f} rad (n {len(E)}); largest jump {np.hypot(*E.T).max()*100:.0f} cm")
run('REAL new PF, mppi 2 Dec',K/'mppi-sig.npz')
for q in('011758','005457'):run('REAL old PF '+q,next(K.glob(f'real-*{q}.npz')))
run('SIM (known: pose 2 cm, yaw 0.01, lag 50 ms, wheel 1.03)',K/'car-bike-limit-sig.npz')
