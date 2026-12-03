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
print("s | width right, left | curvature")
for s in list(np.arange(7,13,.5))+list(np.arange(37,52,.5)): i = np.argmin(abs(cs-s)); print(f"{s:5.1f} {C[i,2]:.2f} {C[i,3]:.2f} {k[max(0,i-2):i+3].mean():+.2f}")
cx = np.linspace(-.2965,.2835,13); ex = np.r_[cx,cx,np.full(5,cx[0]),np.full(5,cx[-1])]; ey = np.r_[np.full(13,.155),np.full(13,-.155),np.linspace(-.155,.155,5),np.linspace(-.155,.155,5)]
def body(q): c,s = np.cos(q[4]),np.sin(q[4]); return clear(q[0]+c*ex-s*ey, q[1]+s*ex+c*ey)
for n in sys.argv[1:]:
    d = Path("results/dryrun")/n; print("==", n)
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l); q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, f, u = q["cartesian"], q["frenet"], q["controls"]
        out = []
        for a, b in ((7,13),(38,44),(46,52)):
            m = np.flatnonzero((f[:,0]>=a)&(f[:,0]<b)); m = m[m>0]
            if not len(m): out.append("-"); continue
            g = np.array([body(x[i]) for i in m]); j = m[g.min(1).argmin()]; w = g.min(1).argmin(); v = f[m,3]; dv = np.diff(v); e = dv.argmin() if len(dv) else 0
            out.append(f"gap {100*g.min():4.0f} cm at {f[j,0]:4.1f} ({'left' if ey[g[w].argmin()]>0 else 'right'} {'front' if ex[g[w].argmin()]>0 else 'rear'}) vmin {v.min():.1f} biggest drop {dv.min() if len(dv) else 0:+.1f} cmd a {u[min(m[e],len(u)-1),1]:+.1f}")
        print(r["attempt_id"], "ok  " if r["outcome"]=="success" else "FAIL", " | ".join(out))
