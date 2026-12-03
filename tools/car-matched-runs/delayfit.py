import sys,numpy as np
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import vehicle_parameters_for
c=load_config('results/dryrun/car-bike/config.yaml');p=vehicle_parameters_for(c.simulation,1.0489,1.0)
p=dict(p) if not isinstance(p,dict) else p
mu,Cf,Cr,lf,lr,h,m,I=(float(p[k]) for k in('mu','C_Sf','C_Sr','lf','lr','h','m','I'));g=9.81;L=lf+lr;sv=float(p['sv_max'])
dt=.005
def sim(tt,v,cmd,good):
    de=0.;b=0.;r=0.;out=np.zeros(len(tt));D=np.zeros(len(tt))
    for i in range(len(tt)):
        if not good[i]:de=cmd[i];r=v[i]*de/L;b=lr*de/L
        de+=np.clip(cmd[i]-de,-sv*dt,sv*dt);V=max(v[i],1.)
        rd=mu*m/(I*L)*(lf*Cf*g*lr*de+(lr*Cr*g*lf-lf*Cf*g*lr)*b-(lf**2*Cf*g*lr+lr**2*Cr*g*lf)*r/V)
        bd=mu/(V*L)*(Cf*g*lr*de-(Cr*g*lf+Cf*g*lr)*b+(Cr*g*lf*lr-Cf*g*lr*lf)*r/V)-r
        r+=rd*dt;b+=bd*dt;out[i]=r
    return out
for a in sys.argv[1:]:
    d=Path(a);z=np.load(d/'car_log.npz',allow_pickle=True);q=z['log'];C=list(z['columns']);G=lambda n:q[:,C.index(n)]
    t=G('time');tt=np.arange(t[0],t[-1],dt);i=np.clip(np.searchsorted(t,tt,side='right')-1,0,None)
    v=np.interp(tt,t,G('speed')/1.03);r=np.interp(tt,t,G('imu_yaw_rate')/1.01);cmd=G('steering_command')[i];good=(tt-t[i])<.25
    import json
    M=np.load(d/'measured_states.npz',allow_pickle=True)['log'];W=.015 if 'timing' in a else .05
    lm=[]
    for l in open(d/'trajectories/index.jsonl'):
        r_=json.loads(l);z=np.load(d/'trajectories'/r_['file'],allow_pickle=True);lm+=list(np.asarray(z['controllers'])=='lmppi')
    lm=np.array(lm);print(d.name,'rows',len(M),'steps',len(lm))
    if len(lm)!=len(M):
        n=len(lm)-len(M);print('  skipped, off by',n);continue
    mt=M[:,0];mr=M[:,6]/1.01;mv=M[:,4]/1.03
    first=np.r_[True,np.diff(mt)>.5];age=mt-mt[np.maximum.accumulate(np.where(first,np.arange(len(mt)),0))]
    for who,sel in(('learned',lm),('warm-up',~lm)):
        Y={}
        for D in np.arange(0,.50,.02):Y[round(D,2)]=np.interp(mt-W,tt,sim(tt,v,np.interp(tt-D,tt,cmd),good))
        for lo,hi in((1.5,2.5),(2.5,3.5),(3.5,6)):
            k=sel&(mv>lo)&(mv<hi)&(age>1.0)
            if k.sum()<40:continue
            e={D:np.sqrt(np.mean((y[k]-mr[k])**2)) for D,y in Y.items()};b=min(e,key=e.get)
            print(f"{d.name} {who} {lo}-{hi} m/s n {k.sum()}: best command delay {b*1000:.0f} ms, leftover {e[b]:.2f} rad/s (spread {mr[k].std():.2f}); at 200 ms {e[.2]:.2f}",flush=True)
