import sys, json, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from scipy.ndimage import uniform_filter1d
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.dynamics.ensemble import predictor_rollout
from sit_lmpc.dynamics.st import PARAMETER_FIELDS
w = lambda a: (a+np.pi)%(2*np.pi)-np.pi
K = sys.argv[1]
for n in sys.argv[2:]:
    d = Path("results/dryrun")/n; c = load_config(str(d/"config.yaml")); _, st = build_vehicle_dynamics(c); sc = np.asarray(st.action_scale)
    p = dict(zip(PARAMETER_FIELDS, np.asarray(st.params, float))); LR = p["lr"]; mu = p["mu"]; CR = p["C_Sr"]
    z = np.load(f"{K}/{n}-sig.npz"); L = np.load(d/"measured_states.npz", allow_pickle=True)["log"]
    b = z["pf"]; Tt = b[:,1]-.08; yaw = np.unwrap(b[:,4]); X, Y, H = (uniform_filter1d(v, 9) for v in (b[:,2], b[:,3], yaw)); cx, cy = X+LR*np.cos(H), Y+LR*np.sin(H)
    mv = L[:,4] > 2; best = None
    for step, span in ((.2,60),(.02,.4),(.002,.04),(.0005,.004)):
        c0 = best if best is not None else b[0,1]-L[0,0]+20; O = np.arange(c0-span, c0+span, step)
        best = O[int(np.argmin([np.median(np.hypot(L[mv,1]-np.interp(L[mv,0]+o,Tt,cx), L[mv,2]-np.interp(L[mv,0]+o,Tt,cy))) for o in O]))]
    ROW, U0, U1 = [], [], []
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l); q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, u = q["cartesian"], q["controls"]; lm = np.asarray(q["controllers"]) == "lmppi"
        j0 = None
        for i in range(3, len(u)-5):
            if not lm[i-3] or x[i-3:i+6,3].min() < 2 or (np.diff(x[i-3:i+6,3]) < -.6).any(): continue
            j = np.flatnonzero(np.abs(L[:,8]-x[i,0])+np.abs(L[:,9]-x[i,1]) < 1e-3)
            if len(j): ROW.append(j[0]); U0.append(np.stack([u[i-2],u[i-1],u[i-1]])); U1.append(u[i:i+5]/sc)
    L = L[ROW]; U0, U1 = np.asarray(U0)/sc, np.asarray(U1)
    roll = jax.jit(jax.vmap(lambda s, v: predictor_rollout(st, s, v)))
    def run(s, v): P = np.asarray(roll(jnp.asarray(s, jnp.float32), jnp.asarray(v, jnp.float32))); return P[:,-v.shape[1]:]
    old = L[:,1:8].copy(); new = old.copy(); v, r = old[:,3], old[:,5]; ar = v*r/(mu*CR*9.81)
    new[:,6] = LR*r/v-ar
    pos = new.copy(); pos[:,0] += v*.1*ar*np.sin(old[:,4]); pos[:,1] -= v*.1*ar*np.cos(old[:,4])
    start = L[:,8:15]; P0 = run(old, U0)[:,1:]; hl = lambda P: P[:,0]*.3+P[:,1]*.7
    S = {"as it ran": start, "new slip": start+hl(run(new,U0)[:,1:])-hl(P0), "new slip + position": start+hl(run(pos,U0)[:,1:])-hl(P0)}
    T0 = L[:,0]+best+.275; rr = np.interp(T0, z["imu"][:,1], uniform_filter1d(z["imu"][:,4],5))
    print("==", n, "rows", len(L), f"mu {mu:.3f} C_Sr {CR:.2f}")
    for g, m in (("straight", abs(rr) < .2), ("left turns > 1.0", rr > 1.0), ("right turns < -0.4", rr < -.4)):
        print(f"  {g} n {m.sum()}")
        for k, s in S.items():
            e = w(s[:,4]-np.interp(T0,Tt,H)); P = run(s, U1); o = []
            for h in (3, 5):
                q = T0+.1*h; hh = np.interp(q,Tt,H); dx, dy = np.interp(q,Tt,cx)-P[:,h-1,0], np.interp(q,Tt,cy)-P[:,h-1,1]; a = 100*(-dx*np.sin(hh)+dy*np.cos(hh))[m]
                o.append(f"{.1*h:.1f} s: true car left of prediction {np.median(a):+.1f} cm (10..90%: {np.percentile(a,10):+.0f}..{np.percentile(a,90):+.0f}), size median {np.median(abs(a)):.1f} worst10% {np.percentile(abs(a),90):.0f}")
            print(f"     {k:20s} start heading error {np.median(e[m]):+.3f} | " + " | ".join(o))
