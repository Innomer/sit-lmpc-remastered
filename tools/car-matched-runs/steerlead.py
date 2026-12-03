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
    gt, gz = z["imu"][:,1], uniform_filter1d(z["imu"][:,4], 5)
    print("==", n)
    G = np.arange(-.12,.0801,.005)
    m = np.ones(len(L), bool)
    sc = [np.sqrt(np.mean((L[m,13]-np.interp(T0[m]+g,gt,gz))**2)) for g in G]; k = int(np.argmin(sc)); print(f"  planner start yaw rate fits the real yaw rate best {1000*G[k]:+.0f} ms from its time (error {sc[k]:.3f}, at 0 ms {np.interp(0,G,sc):.3f} rad/s); + = the real car is later, - = earlier")
    D = z["drive"]; t, sa = D[:,0], D[:,3]
    half = st.replace(timestep=.05) if hasattr(st,"replace") and hasattr(st,"timestep") else None
    if half is None: print("no timestep"); continue
    r2 = jax.jit(jax.vmap(lambda s, v: predictor_rollout(half, s, v)))
    def run2(s, v): P = np.asarray(r2(jnp.asarray(s, jnp.float32), jnp.asarray(v, jnp.float32))); return P[:,-v.shape[1]:]
    allu = np.concatenate([U0[:,:2], U1], 1)
    def shifted(s, seq, lead):
        v = np.repeat(seq, 2, axis=1).copy()
        s = s.copy()
        if lead:
            s[:,2] = np.clip(s[:,2]+v[:,0,0]*sc_rate*.05, -.4189, .4189); v[:,:-1,0] = v[:,1:,0]; v[:,-1,0] = 0
        return s, v
    sc_rate = np.asarray(st.action_scale)[0]
    for name, s0 in (("as it ran", old), ("steering 50 ms early", old), ("new slip + position", pos), ("all three", pos)):
        lead = name in ("steering 50 ms early", "all three")
        a, v0 = shifted(s0, np.concatenate([U0, U1[:,:1]], 1), lead)
        P0n = run2(a, v0); b0, v00 = shifted(old, np.concatenate([U0, U1[:,:1]], 1), False); P0o = run2(b0, v00)
        hl2 = lambda P: P[:,4]*.6+P[:,5]*.4
        s = start+hl2(P0n)-hl2(P0o)
        if lead: s[:,2] = start[:,2]; 
        a, v1 = shifted(s, U1, lead); P = run2(a, v1)
        o = []
        for g, mm in (("straight", abs(rr)<.2), ("left >1", rr>1.0), ("right <-0.4", rr<-.4)):
            e = w(s[:,4]-np.interp(T0,Tt,H)); q = T0+.5; hh = np.interp(q,Tt,H); dx, dy = np.interp(q,Tt,cx)-P[:,9,0], np.interp(q,Tt,cy)-P[:,9,1]; x = 100*(-dx*np.sin(hh)+dy*np.cos(hh))[mm]
            o.append(f"{g}: heading {np.median(e[mm]):+.3f}, side {np.median(x):+.1f}, size {np.median(abs(x)):.1f}/{np.percentile(abs(x),90):.0f}")
        print(f"  {name:22s} 0.5 s ahead (cm, median / worst 10%) | "+" | ".join(o))
