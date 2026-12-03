import json, sys, numpy as np, yaml
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from sit_lmpc.track.track import Track
from sit_lmpc.track.resources import map_path
p = Path(map_path("tracks/levine_sim/levine_sim")); t = Track.from_track_path(p)
y = yaml.safe_load(open(str(p)+"_map.yaml")); im = np.array(Image.open(p.parent/y["image"]).convert("L"))[::-1]
D = distance_transform_edt(im > 128)*y["resolution"]; o = y["origin"]
def clear(x, yy): return map_coordinates(D, [(yy-o[1])/y["resolution"]-.5, (x-o[0])/y["resolution"]-.5], order=1, mode="nearest")
C = np.genfromtxt(str(p)+"_centerline.csv", delimiter=",", comments="#"); cs = np.r_[0, np.cumsum(np.hypot(*np.diff(C[:,:2],axis=0).T))]
ds = np.gradient(cs); th = np.unwrap(np.arctan2(np.gradient(C[:,1]),np.gradient(C[:,0]))); k = np.gradient(th)/ds
cx = np.linspace(-.2965,.2835,13); ex = np.r_[cx,cx,np.full(5,cx[0]),np.full(5,cx[-1])]; ey = np.r_[np.full(13,.155),np.full(13,-.155),np.linspace(-.155,.155,5),np.linspace(-.155,.155,5)]
def body(q): c,s = np.cos(q[4]),np.sin(q[4]); return clear(q[0]+c*ex-s*ey, q[1]+s*ex+c*ey)
import sys
sys.path.insert(0,"src")
def seg(q, c, e): return None
Z = {"8-10":(8,10), "39-41":(39,41), "47-49":(47,49)}
tot = {}
for n in sys.argv[1:]:
    d = Path("results/dryrun")/n; z = np.load(d/"plan_log.npz"); S, T, F = z["state"], z["trajectory"], z["frenet"]; P = np.load(d/"planner_steps.npy")
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l)
        if r["attempt_id"] < 4: continue
        q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, f = q["cartesian"], q["frenet"]
        for i in range(1, len(x)-1):
            j = np.flatnonzero(np.abs(S[:,0]-x[i,0])+np.abs(S[:,1]-x[i,1]) < 1e-3)
            if not len(j): continue
            j = j[0]
            for k in range(T.shape[1]):
                if i+k+1 >= len(x): break
                h = k+1
                if h not in (3,5): continue
                a = x[i+h]
                for name,(lo,hi) in Z.items():
                    if lo <= f[i+h,0] < hi:
                        ga, gp = body(a).min(), body(T[j,k]).min()
                        dx, dy = a[0]-T[j,k,0], a[1]-T[j,k,1]; c, s = np.cos(T[j,k,4]), np.sin(T[j,k,4])
                        tot.setdefault((n[4:8],name,h), []).append((gp, ga, abs(F[j,k,1]), P[j,3], -dx*s+dy*c, dx*c+dy*s, x[i,3]))
print("time ahead | planned body gap to wall: median, share under 5 cm, share touching | actual: same | of plans the planner called legal (under 0.47): share under 5 cm, touching | car left of plan (+): median, 10%, 90% cm | ahead of plan cm")
for k, v in sorted(tot.items()):
    v = np.array(v); ok = v[:,2] <= .471
    print(k, "n", len(v), f"| {100*np.median(v[:,0]):.0f} cm {np.mean(v[:,0]<.05):.2f} {np.mean(v[:,0]<.01):.2f} | {100*np.median(v[:,1]):.0f} cm {np.mean(v[:,1]<.05):.2f} {np.mean(v[:,1]<.01):.2f} | legal {ok.mean():.2f}: {np.mean(v[ok,0]<.05):.2f} {np.mean(v[ok,0]<.01):.2f} | "
          + " ".join(f"{100*p:+.0f}" for p in np.percentile(v[:,4],[50,10,90])) + f" | {100*np.median(v[:,5]):+.0f}")
