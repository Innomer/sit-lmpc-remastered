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
for n in sys.argv[1:]:
    d = Path("results/dryrun")/n; T, G, C, W = [], [], [], []
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l)
        if r["attempt_id"] < 4: continue
        q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, f = q["cartesian"], q["frenet"]; dv = np.diff(x[:,3]); hit = np.flatnonzero(dv < -1.3)
        hit = [i for k, i in enumerate(hit) if k == 0 or i-hit[k-1] > 5]; sc = np.array([body(v).min() for v in x[1:]])
        ok = r["outcome"] == "success"; T.append(r["duration"] if ok else np.nan); G.append(100*sc.min()); C.append(len(hit)); W.append([round(float(f[i,0])) for i in hit])
    t = np.array(T); g = np.array(G); c = np.array(C); ok = np.isfinite(t)
    print(f"{n}: finished {ok.sum()}/{len(t)} | lap s {np.round(t,1).tolist()} median {np.nanmedian(t) if ok.any() else np.nan:.1f} best {np.nanmin(t) if ok.any() else np.nan:.1f} | sudden speed drops per lap {c.tolist()} | finished laps with no drop {int((c[ok]==0).sum())}, also never within 1 cm of a wall {int(((c==0)&(g>1)&ok).sum())}")
