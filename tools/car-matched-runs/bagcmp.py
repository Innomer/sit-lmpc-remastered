import sys,json,numpy as np
from pathlib import Path
K=Path.home()/'sim_ws/keep/fix-runs'
for n in sys.argv[1:]:
    d=Path('results/dryrun')/n;B=np.load(K/f'{n}-sig.npz');z=np.load(d/'car_log.npz',allow_pickle=True);q=z['log'];C=list(z['columns']);t=q[:,0];cmd=q[:,C.index('steering_command')]
    M=np.load(d/'measured_states.npz',allow_pickle=True)['log'];lm=[]
    for l in open(d/'trajectories/index.jsonl'):
        r=json.loads(l);lm+=list(np.asarray(np.load(d/'trajectories'/r['file'],allow_pickle=True)['controllers'])=='lmppi')
    lm=np.array(lm);ch=np.flatnonzero(np.diff(cmd)!=0)+1;T=t[ch];V=cmd[ch]
    b=B['drive'];bc=np.flatnonzero(np.diff(b[:,3])!=0)+1;BT,BV=b[bc,0],b[bc,3]
    # exact-value matching of commands between log and bag
    from collections import defaultdict
    idx=defaultdict(list)
    for tt,v in zip(BT,BV):idx[round(float(v),6)].append(tt)
    m=[(a,idx[round(float(v),6)][0]) for a,v in zip(T,V) if len(idx[round(float(v),6)])==1]
    if len(m)<50:print(n,'few matches',len(m));continue
    m=np.array(m);off=m[:,1]-m[:,0];near=np.interp(m[:,0],M[:,0],lm.astype(float))>.5
    o=np.median(off[~near]);k=np.abs(off-o)<.6
    print(f"{n}: matched {k.sum()} commands | relay arrival relative to warm-up median: warm-up p10/50/90 {np.percentile(off[k&~near]-o,[10,50,90])*1e3} ms, learned {np.percentile(off[k&near]-o,[10,50,90])*1e3} ms")
    o-=.2
    im=B['imu'];tb=im[:,0]-o;rate=im[:,4]
    print('   IMU rate in bag %.0f Hz, drive msgs %d'%(1/np.median(np.diff(tb)),len(b)))
    for who,s in(('warm-up',~lm),('learned',lm)):
        k=s&(M[:,4]>1.5);res=[]
        for a in np.arange(-.1,.4,.01):res.append((np.sqrt(np.mean((np.interp(M[k,0]-a,tb,rate)-M[k,6])**2)),a))
        e,a=min(res);print(f"   {who}: the planner's yaw rate is {a*1e3:.0f} ms old (leftover {e:.2f}, n {k.sum()})")
