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
import jax, jax.numpy as jnp
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.dynamics.ensemble import predictor_rollout
Z = {"8-10":(8,10), "39-41":(39,41), "47-49":(47,49)}; H = 5
def side(p, q): c, s = np.cos(p[:,4]), np.sin(p[:,4]); return -(q[:,0]-p[:,0])*s+(q[:,1]-p[:,1])*c
tot = {}
for n in sys.argv[1:]:
    d = Path("results/dryrun")/n; c = load_config(str(d/"config.yaml")); _, st = build_vehicle_dynamics(c); sc = np.asarray(st.action_scale)
    z = np.load(d/"plan_log.npz"); S, T, PA = z["state"], z["trajectory"], z["actions"]
    X, U, A, Y, PL, FS, GA = [], [], [], [], [], [], []
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l)
        if r["attempt_id"] < 4: continue
        q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, f, u = q["cartesian"], q["frenet"], q["controls"]
        g = np.array([body(v).min() for v in x]); dv = np.r_[0, np.diff(x[:,3])]
        for i in range(1, len(u)-H):
            if (g[max(0,i-10):i+H] < .01).any() or (dv[max(0,i-10):i+H+1] < -.6).any(): continue
            j = np.flatnonzero(np.abs(S[:,0]-x[i,0])+np.abs(S[:,1]-x[i,1]) < 1e-3)
            if not len(j): continue
            X.append(x[i]); U.append(u[i:i+H]/sc); A.append(PA[j[0],:H]); Y.append(x[i+1:i+H+1]); PL.append(T[j[0],:H]); FS.append(f[i+1:i+H+1,0])
    X, U, A, Y, PL, FS = map(np.asarray, (X, U, A, Y, PL, FS))
    roll = jax.jit(jax.vmap(lambda s, v: predictor_rollout(st, s, v)))
    def run(v):
        p = np.asarray(roll(jnp.asarray(X, jnp.float32), jnp.asarray(v, jnp.float32))); return p[:,1:] if p.shape[1] == H+1 else p
    M, MP = run(U), run(A)
    w = lambda a: (a+np.pi) % (2*np.pi)-np.pi
    e = Y-M; e[:,:,4] = w(e[:,:,4]); sd = np.array([side(M[:,h],Y[:,h]) for h in range(H)]).T
    tot.setdefault(n[4:8], []).append((e, sd, FS[:,0], X, Y, U))
for k, L in tot.items():
    e, sd, s, X, Y, U = (np.concatenate([q[i] for q in L]) for i in range(6))
    G = {"corner 8-10 m": (s>=7.5)&(s<10), "corner 39-41 m": (s>=38.5)&(s<41), "corner 47-49 m": (s>=46.5)&(s<49)}
    cor = np.zeros(len(s), bool)
    for a, b in ((7,13),(38,43),(46,52),(19,30)): cor |= (s>=a)&(s<b)
    yr = Y[:,:3,5].mean(1)
    G["straight, turning left > 0.4"] = ~cor & (yr > .4); G["straight, turning right < -0.4"] = ~cor & (yr < -.4); G["straight, |yaw rate| < 0.2"] = ~cor & (abs(yr) < .2)
    print("==", k, "real minus bicycle model with the real commands, medians at 0.1 0.2 0.3 0.4 0.5 s")
    for g, m in G.items():
        f = lambda a: " ".join(f"{v:+.2f}" for v in np.median(a, axis=0))
        print(f"  {g} n {m.sum()} speed {np.median(X[m,3]):.1f} yaw rate {np.median(yr[m]):+.1f}\n     side cm {f(100*sd[m])}\n     heading {f(e[m][:,:,4])} | yaw rate {f(e[m][:,:,5])} | steer angle {f(e[m][:,:,2])} | speed {f(e[m][:,:,3])} | slip {f(e[m][:,:,6])}")
