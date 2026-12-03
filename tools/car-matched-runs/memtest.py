"""Where v11 stores the grip: predict 0.5 and 1.0 s from the true state with the commands that acted, against the true motion.
python memtest.py <K> <run>   (grip-drop v11 run with <run>-sig.npz from extract_sim.py)"""
import sys, json, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm_runtime import RSSMFilter
from sit_lmpc.world.rssm import latent_rollout, bicycle, clamp
from sit_lmpc.dynamics.st import PARAMETER_FIELDS
w = lambda a: (a+np.pi)%(2*np.pi)-np.pi
K, n = sys.argv[1:3]; LAG = 3; H = 10
d = Path("results/dryrun")/n; c = load_config(str(d/"config.yaml")); _, st = build_vehicle_dynamics(c)
LR = float(dict(zip(PARAMETER_FIELDS, np.asarray(st.params, float)))["lr"]); MU = PARAMETER_FIELDS.index("mu")
P105 = jnp.asarray(st.params, jnp.float32); P07 = P105.at[MU].set(.7)
O, LI, TS = np.load(d/"encoder_observations.npy"), np.load(d/"rssm_lidar.npy"), np.load(d/"encoder_true_states.npy")
L = np.load(d/"measured_states.npz", allow_pickle=True)["log"]; z = np.load(f"{K}/{n}-sig.npz"); b = z["pf"]; T = b[:,1]-.08
yaw = savgol_filter(np.unwrap(b[:,4]), 25, 2); dt = np.median(np.diff(T))
X, Y = uniform_filter1d(b[:,2]+LR*np.cos(yaw), 9), uniform_filter1d(b[:,3]+LR*np.sin(yaw), 9)
vx, vy = savgol_filter(X, 31, 2, deriv=1)/dt, savgol_filter(Y, 31, 2, deriv=1)/dt
gt, g = z["imu"][:,1], uniform_filter1d(z["imu"][:,4], 5)
mv = L[:,4] > 2; best = None
for step, span in ((.2,60),(.02,.4),(.002,.04),(.0005,.004)):
    c0 = best if best is not None else b[0,1]-L[0,0]+20; G = np.arange(c0-span, c0+span, step)
    best = G[int(np.argmin([np.median(np.hypot(L[mv,1]-np.interp(L[mv,0]+o,T,X), L[mv,2]-np.interp(L[mv,0]+o,T,Y))) for o in G]))]
f = RSSMFilter(c.planner.dynamics.rssm, st.params, st.action_scale, low_speed=(3.0, 4.0))
rows = []; cur = cm = 0
for lap, l in enumerate(open(d/"trajectories/index.jsonl"), 1):
    r = json.loads(l); q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, u, fr = q["cartesian"], q["controls"], q["frenet"]
    k = next(i for i in range(cur, len(TS)) if np.allclose(TS[i,:2], x[0,:2], atol=1e-3)); cur = k+len(u)
    m = next(i for i in range(cm, len(L)) if np.allclose(L[i,8:10], x[1,:2], atol=1e-3)); cm = m+len(u)-1; m -= 1
    f.reset()
    for i in range(len(u)):
        j = i-1-LAG; ct = u[j] if j >= 0 else np.zeros(2); o = O[k+i].copy(); o[7:9] = ct
        f.step_features(o, LI[k+i], np.array([0, 0, x[i,4]]), ct)
        if i >= 15 and i+H < len(u) and lap >= 4:
            t = L[m+i,0]+best; ts = t+.1*np.arange(H+1); I = lambda v, tt: np.interp(tt, T, v)
            slip = w(np.arctan2(I(vy,t), I(vx,t))-I(yaw,t))
            x0 = np.array([I(X,t), I(Y,t), L[m+i,3], np.hypot(I(vx,t), I(vy,t)), I(yaw,t), np.interp(t,gt,g), slip])
            rows.append((lap, float(fr[i,0]), x0, u[i-LAG:i-LAG+H]/np.asarray(st.action_scale), np.asarray(f.h), np.asarray(f.s),
                         np.stack([I(X,ts), I(Y,ts), I(yaw,ts), np.interp(ts,gt,g)], 1)))
lap, s, x0, A, h, z_, tr = (np.array([r[k] for r in rows]) for k in range(7))
key = jax.random.key(0); AS = jnp.asarray(st.action_scale, jnp.float32)
@jax.jit
def wm(h, s, x, a): return jax.vmap(lambda h, s, x, a: latent_rollout(f.model, f.network, P105, AS, .1, .02, h, s, x, a, key, sample=False, low_speed=(3.,4.))[0])(h, s, x, a)
@jax.jit
def bike(p, x, a):
    def one(x, a): return jax.lax.scan(lambda y, q: (lambda v: (v, v))(clamp(bicycle(p, y, q*AS, .1, .02))), x, a)[1]
    return jax.vmap(one)(x, a)
F = lambda v: jnp.asarray(v, jnp.float32); post = lap >= 9; rng = np.random.default_rng(0)
def donor(want_post):
    out = np.full(len(lap), -1)
    for i in range(len(lap)):
        ok = (post == want_post) & (lap != lap[i]) & (np.abs(s-s[i]) < .5) & (np.abs(x0[:,3]-x0[i,3]) < .4)
        j = np.flatnonzero(ok)
        if len(j): out[i] = j[np.argmin(np.abs(x0[j,3]-x0[i,3])/.4+np.abs(x0[j,5]-x0[i,5])/.5+np.abs(x0[j,6]-x0[i,6])/.05)]
    return out
D = {False: donor(False), True: donor(True)}; ok = (D[False] >= 0) & (D[True] >= 0)
E = {"bicycle, grip 1.05": bike(P105, F(x0), F(A)), "bicycle, told grip 0.7": bike(P07, F(x0), F(A)), "v11, own memory": wm(F(h), F(z_), F(x0), F(A)),
     "v11, memory of another lap BEFORE the drop": wm(F(h[D[False]]), F(z_[D[False]]), F(x0), F(A)),
     "v11, memory of another lap AFTER the drop": wm(F(h[D[True]]), F(z_[D[True]]), F(x0), F(A))}
turn = np.max(np.abs(tr[:,:,3]), 1) > .8; fast = x0[:,3] > 3.0
for nm, m0 in (("BEFORE the drop (true grip 1.05)", ~post), ("AFTER the drop (true grip 0.7)", post)):
    for tn, tm in (("turns", turn), ("all", np.ones_like(turn))):
        m = m0 & tm & fast & ok; print(f"{nm}, {tn}, above 3 m/s, n {m.sum()}")
        for k, v in E.items():
            v = np.asarray(v); o = []
            for hz in (5, 10):
                e = np.hypot(v[m,hz-1,0]-tr[m,hz,0], v[m,hz-1,1]-tr[m,hz,1]); ey = np.abs(w(v[m,hz-1,4]-tr[m,hz,2]))
                o.append(f"{hz/10} s: position median {100*np.median(e):5.1f} mean {100*np.mean(e):5.1f} worst 10% {100*np.percentile(e,90):5.1f} cm, heading mean {np.mean(ey):.3f} rad")
            print(f"   {k:44s} {' | '.join(o)}")
L10 = np.hypot(np.asarray(E["v11, own memory"])[:,9,0]-tr[:,10,0], np.asarray(E["v11, own memory"])[:,9,1]-tr[:,10,1]); B10 = np.hypot(np.asarray(E["bicycle, grip 1.05"])[:,9,0]-tr[:,10,0], np.asarray(E["bicycle, grip 1.05"])[:,9,1]-tr[:,10,1])
print("per lap, turns, 1.0 s mean error cm: lap v11 bicycle"); m = turn & fast
for q in range(4, 31): print("  ", q, np.round(100*np.mean(L10[m&(lap==q)]),1), np.round(100*np.mean(B10[m&(lap==q)]),1))
np.savez(f"{K}/{n}-memtest.npz", lap=lap, s=s, x0=x0, h=h, z=z_, tr=tr, A=A, ok=ok, **{f"p{i}": np.asarray(v) for i, v in enumerate(E.values())})
