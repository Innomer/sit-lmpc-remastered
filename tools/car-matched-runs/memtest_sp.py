"""Memory test (D11) on a lockstep Spielberg run with a patch: the simulator's own states are the truth.
python memtest_sp.py <K> <run> <s_start> <s_end>"""
import sys, json, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm_runtime import RSSMFilter
from sit_lmpc.world.rssm import latent_rollout, bicycle, clamp
from sit_lmpc.dynamics.st import PARAMETER_FIELDS
w = lambda a: (a+np.pi)%(2*np.pi)-np.pi
K, n, s0, s1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); H = 10
d = Path("results/Spielberg")/n; c = load_config(str(d/"config.yaml")); _, st = build_vehicle_dynamics(c)
MU = PARAMETER_FIELDS.index("mu"); P1 = jnp.asarray(st.params, jnp.float32); P06 = P1.at[MU].set(.6)
O, LI, TS, FR = np.load(d/"encoder_observations.npy"), np.load(d/"rssm_lidar.npy"), np.load(d/"encoder_true_states.npy"), np.load(d/"encoder_friction.npy")
f = RSSMFilter(c.planner.dynamics.rssm, st.params, st.action_scale, low_speed=tuple(c.planner.dynamics.rssm_low_speed))
rows = []; cur = 0
for l in open(d/"trajectories/index.jsonl"):
    r = json.loads(l); q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, u, fr = q["cartesian"], q["controls"], q["frenet"]
    k = next(i for i in range(cur, len(TS)) if np.allclose(TS[i,:2], x[0,:2], atol=1e-3)); cur = k+len(u)
    f.reset(); lap = r["attempt_id"]
    for i in range(len(u)):
        ct = u[i-1] if i >= 1 else np.zeros(2); o = O[k+i].copy(); o[7:9] = ct
        f.step_features(o, LI[k+i], np.array([0, 0, x[i,4]]), ct)
        if i >= 15 and i+H < len(x) and lap >= 6:
            rows.append((lap, float(fr[i,0]), x[i].copy(), u[i:i+H]/np.asarray(st.action_scale), np.asarray(f.h), np.asarray(f.s), x[i+1:i+H+1,[0,1,4]], float(FR[k+i])))
lap, s, x0, A, h, z_, tr, mu = (np.array([r[k] for r in rows]) for k in range(8))
key = jax.random.key(0); AS = jnp.asarray(st.action_scale, jnp.float32)
@jax.jit
def wm(h, s, x, a): return jax.vmap(lambda h, s, x, a: latent_rollout(f.model, f.network, P1, AS, .1, .02, h, s, x, a, key, sample=False, low_speed=tuple(c.planner.dynamics.rssm_low_speed))[0])(h, s, x, a)
@jax.jit
def bike(p, x, a):
    def one(x, a): return jax.lax.scan(lambda y, q: (lambda v: (v, v))(clamp(bicycle(p, y, q*AS, .1, .02))), x, a)[1]
    return jax.vmap(one)(x, a)
F = lambda v: jnp.asarray(v, jnp.float32); post = lap >= 9
def donor(want_post):
    out = np.full(len(lap), -1)
    for i in range(len(lap)):
        j = np.flatnonzero((post == want_post) & (lap != lap[i]) & (np.abs(s-s[i]) < 1.0) & (np.abs(x0[:,3]-x0[i,3]) < .5))
        if len(j): out[i] = j[np.argmin(np.abs(x0[j,3]-x0[i,3])/.5+np.abs(s[j]-s[i]))]
    return out
D = {False: donor(False), True: donor(True)}; ok = (D[False] >= 0) & (D[True] >= 0)
E = {"bicycle, grip 1.05": bike(P1, F(x0), F(A)), "bicycle, told grip 0.6": bike(P06, F(x0), F(A)), "v11, own memory": wm(F(h), F(z_), F(x0), F(A)),
     "v11, memory of a lap BEFORE the patch": wm(F(h[D[False]]), F(z_[D[False]]), F(x0), F(A)),
     "v11, memory of another lap WITH the patch": wm(F(h[D[True]]), F(z_[D[True]]), F(x0), F(A))}
err = lambda v, hz: np.hypot(np.asarray(v)[:,hz-1,0]-tr[:,hz-1,0], np.asarray(v)[:,hz-1,1]-tr[:,hz-1,1])
on = (s > s0) & (s < s1)
for nm, m0 in (("laps 6-8, before the patch", ~post), ("laps 9+, with the patch", post)):
    for where, wm_ in (("on the patch stretch", on), ("rest of the track", ~on)):
        m = m0 & wm_ & ok; print(f"{nm}, {where}, n {m.sum()}")
        for k, v in E.items(): print(f"   {k:44s} 1.0 s position error mean {100*err(v,10)[m].mean():5.1f} cm, median {100*np.median(err(v,10)[m]):5.1f} cm")
m = post & on & ok; per = [(q, 100*(err(E['v11, memory of a lap BEFORE the patch'],10)-err(E['v11, memory of another lap WITH the patch'],10))[m & (lap==q)].mean()) for q in np.unique(lap[m])]
print("laps where the before-patch memory predicts worse on the patch:", sum(v > 0 for _, v in per), "of", len(per), [round(v,1) for _, v in per])
m = post & ~on & ok; per2 = [100*(err(E['v11, memory of a lap BEFORE the patch'],10)-err(E['v11, memory of another lap WITH the patch'],10))[m & (lap==q)].mean() for q in np.unique(lap[m])]
print("same, rest of the track:", sum(v > 0 for v in per2), "of", len(per2))
np.savez(f"{K}/{n}-memtest.npz", lap=lap, s=s, x0=x0, h=h, z=z_, tr=tr, A=A, ok=ok, mu=mu, **{f"p{i}": np.asarray(v) for i, v in enumerate(E.values())})
