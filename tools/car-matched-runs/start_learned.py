import sys,numpy as np
from pathlib import Path
LR=.17145
for a in sys.argv[1:]:
    d=Path(a);M=np.load(d/'measured_states.npz',allow_pickle=True)['log'];L=np.load(d/'car_log.npz',allow_pickle=True);col=list(L['columns']);r=L['log']
    pl=np.load(d/'control_timing.npz')['planning'];print(d.name,'steps',len(M),len(pl),end=' ')
    import json
    n=[len(np.load(d/'trajectories'/json.loads(l)['file'],allow_pickle=True)['controls']) for l in open(d/'trajectories/index.jsonl')]
    print('controls',sum(n),end=' ')
    gaps=np.r_[True,np.diff(M[:,0])>1.0];starts=np.flatnonzero(gaps);print('segments',len(starts),end=' ')
    keep=np.ones(len(M),bool);ends=np.r_[starts[1:],len(M)]-1
    if len(M)-len(pl)==len(starts):keep[ends]=False
    else:print('CANNOT ALIGN');continue
    M=M[keep]
    ck=r[:,0];yaw=np.unwrap(r[:,col.index('yaw')]);X=r[:,1]+LR*np.cos(yaw);Y=r[:,2]+LR*np.sin(yaw)
    for lag in (.05,.06,.09):
        t=M[:,0]+pl+.19+lag;k=(pl>.03)&(M[:,4]>1.5)&(t<ck[-1])
        tx,ty,th=(np.interp(t,ck,q) for q in (X,Y,yaw));jump=np.hypot(np.diff(tx,append=tx[-1]),np.diff(ty,append=ty[-1]))>.8;k&=~jump
        dx,dy=M[:,8]-tx,M[:,9]-ty;al=dx*np.cos(th)+dy*np.sin(th);la=-dx*np.sin(th)+dy*np.cos(th)
        hd=np.degrees((M[:,12]-th+np.pi)%(2*np.pi)-np.pi)
        print(f"\n  pose lag {lag}: n {k.sum()} planning {np.median(pl[k])*1e3:.0f} ms speed {np.median(M[k,4]):.1f} | along {np.median(al[k])*100:+.0f} cm | sideways abs median {np.median(abs(la[k]))*100:.1f} p90 {np.percentile(abs(la[k]),90)*100:.0f} cm | heading abs {np.median(abs(hd[k])):.1f} p90 {np.percentile(abs(hd[k]),90):.1f} deg",end='')
    print()
