import json, glob, numpy as np
V=[0,0.5,1,1.5,2,2.5,3,4,6,99]; D=[0,0.05,0.15,0.25,1]
def inv(files):
    H=np.zeros((len(V)-1,len(D)-1),int); G=np.zeros(len(V)-1,int); A=np.zeros((len(V)-1,3),int)
    for f in files:
        z=np.load(f); s=z['states'][:-1]; c=z['conditions'][:-1,0]; u=z['controls']
        vi=np.clip(np.digitize(s[:,3],V)-1,0,len(V)-2); di=np.clip(np.digitize(np.abs(s[:,2]),D)-1,0,len(D)-2)
        np.add.at(H,(vi,di),1); np.add.at(G,vi[c<0.95],1)
        ai=np.where(u[:,1]< -1,0,np.where(u[:,1]>1,2,1)); np.add.at(A,(vi,ai),1)
    return H,G,A
m=json.load(open('f1tenth-track/manifest.json'))['episodes']; old={e['file'] for e in json.load(open('f1tenth-track/manifest.before-slow.json'))['episodes']}
tr=[e for e in m if e['split']=='train']
sets={'v11 track data':['f1tenth-track/'+e['file'] for e in tr if e['file'] in old],'slow wall-wander (added for v13)':['f1tenth-track/'+e['file'] for e in tr if e['file'] not in old],
      'open-space coverage':sorted(glob.glob('f1tenth-coverage/train/*.npz'))}
lab=[f"{V[i]}-{V[i+1]}" for i in range(len(V)-1)]
for k,fs in sets.items():
    H,G,A=inv(fs); T=H.sum()
    print(f"\n== {k}: {len(fs)} episodes, {T} steps")
    print("speed m/s | steps | share | |steer| <0.05 / 0.05-0.15 / 0.15-0.25 / >0.25 | low grip | braking / steady / speeding up")
    for i in range(len(lab)):
        print(f"{lab[i]:>8s} | {H[i].sum():7d} | {100*H[i].sum()/T:5.1f}% | {' / '.join(str(x) for x in H[i])} | {G[i]} | {' / '.join(str(x) for x in A[i])}")
