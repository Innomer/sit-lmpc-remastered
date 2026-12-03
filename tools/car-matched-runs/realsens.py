import sys,numpy as np
from pathlib import Path
K=Path.home()/'sim_ws/keep/fix-runs'
for f in sorted(K.glob('real-*.npz'))+[K/'car-bike-queue-timing-sig.npz',K/'car-bike-queue-sig.npz']:
    if not f.exists():continue
    Z=np.load(f);im,pf,od=Z['imu'],Z['pf'],Z['odom']
    real=f.name.startswith('real');g=im[:,3] if real else im[:,4]
    t0,t1=max(q[0,0] for q in(im,pf,od)),min(q[-1,0] for q in(im,pf,od))
    print(f.stem[:45],'rates Hz: imu %.0f pf %.0f odom %.0f, %.0f s'%(*(len(q)/(q[-1,0]-q[0,0]) for q in(im,pf,od)),t1-t0))
    tt=np.arange(t0,t1,.02);v=np.interp(tt,od[:,0],od[:,2]);py=np.interp(tt,pf[:,0],np.unwrap(pf[:,4]));x=np.interp(tt,pf[:,0],pf[:,2]);y=np.interp(tt,pf[:,0],pf[:,3])
    best=None
    for ax in((3,4,5) if not real else (2,3,4)):
        r=np.interp(tt,im[:,0],im[:,ax]);w=np.gradient(py,.02);k=(v>.8)&(abs(w)<6)
        if k.sum()<100:continue
        c=np.corrcoef(r[k],w[k])[0,1]
        if best is None or abs(c)>abs(best[0]):best=(c,ax)
    if best is None:print('   not driving');continue
    ax=best[1];still=(np.interp(im[:,0],od[:,0],abs(od[:,2]))<.02);gy=im[:,ax]*np.sign(best[0])
    print('   gyro axis',ax-2,'corr with PF turning %.2f | standing still: bias %.4f noise %.4f rad/s (n %d)'%(best[0],gy[still].mean() if still.any() else np.nan,gy[still].std() if still.any() else np.nan,still.sum()))
    r=np.interp(tt,im[:,0],gy);cr=np.r_[0,np.cumsum(r[:-1]*.02)];cs=np.r_[0,np.cumsum(v[:-1]*.02)]
    A=[];B=[]
    for i in range(0,len(tt)-100,25):
        j=i+100
        if v[i:j].min()<.8:continue
        d=py[j]-py[i];q=cr[j]-cr[i]
        if np.hypot(np.diff(x[i:j+1:5]),np.diff(y[i:j+1:5])).max()>1:continue
        if abs(q)>1:A.append(d/q)
        if abs(q)<.15:B.append(np.hypot(x[j]-x[i],y[j]-y[i])/(cs[j]-cs[i]))
    print('   PF turn / gyro turn: median %.3f (n %d) | PF distance / wheel distance on straights: median %.3f p10 %.3f p90 %.3f (n %d)'%(np.median(A) if A else np.nan,len(A),*(np.percentile(B,[50,10,90]) if B else [np.nan]*3),len(B)))
