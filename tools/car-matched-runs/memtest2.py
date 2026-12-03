import sys, json, numpy as np, jax, jax.numpy as jnp, yaml
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm_runtime import RSSMFilter
from sit_lmpc.world.rssm import latent_rollout
d = Path(sys.argv[1]); LEAD = .28; H = 5
c = load_config(str(d/'config.yaml')); _, st = build_vehicle_dynamics(c); scale = np.asarray(st.action_scale)
O, L, TS = np.load(d/'encoder_observations.npy'), np.load(d/'rssm_lidar.npy'), np.load(d/'encoder_true_states.npy')
M = np.load(d/'measured_states.npz', allow_pickle=True)['log']
print("rows: observations", len(O), "lidar", len(L), "states", len(TS), "measured", len(M))
att = []
for l in open(d/'trajectories/index.jsonl'):
    r = json.loads(l); z = np.load(d/'trajectories'/r['file'], allow_pickle=True)
    att.append((r['attempt_id'], z['cartesian'], z['controls'], bool(np.any(np.asarray(z['controllers']) == 'lmppi'))))
starts = []; cur = 0
for a, x, u, lm in att:
    k = next(i for i in range(cur, len(TS)) if np.allclose(TS[i,:2], x[0,:2], atol=1e-3)); starts.append(k); cur = k+len(u)
print("attempt rows line up:", all(np.allclose(TS[k:k+len(u),:2], x[:len(u),:2], atol=1e-3) for k, (a, x, u, lm) in zip(starts, att)))
mt = M[:,0]; mcur = 0
def filt_run(shift):
    f = RSSMFilter(c.planner.dynamics.rssm, st.params, st.action_scale, low_speed=None); out = []
    for k, (a, x, u, lm) in zip(starts, att):
        f.reset(); hs = []
        for i in range(len(u)):
            j = i-1-shift; ctrl = u[j] if j >= 0 else np.zeros(2)
            o = O[k+i].copy(); o[7:9] = ctrl
            f.step_features(o, L[k+i], np.zeros(3) + [0, 0, x[i,4]], ctrl); hs.append((np.asarray(f.h), np.asarray(f.s)))
        out.append(hs)
    return f, out
def truth(a_idx):
    global mcur
    return None
midx = []; cur = 0
for a, x, u, lm in att:
    P = M[:,8:10]; k = next(i for i in range(cur, len(M)) if np.allclose(P[i], x[1,:2], atol=1e-3)); midx.append(k-1); cur = k+len(u)-1
print('measured rows line up:', all(np.allclose(M[k+1:k+len(u)+1,8:10], x[1:len(u)+1,:2], atol=1e-3) for k, (a, x, u, lm) in zip(midx, att)))
rows0, U, X0, Y, V, PEND = [], [], [], [], [], []
for n, (a, x, u, lm) in enumerate(att):
    if not lm: continue
    m = M[midx[n]:midx[n]+len(u)+1]; t = m[:,0]; yaw = np.unwrap(m[:,5])
    for i in range(4, len(u)-H-4):
        if x[i,3] < 1.5: continue
        q = lambda tt: np.array([np.interp(tt, t, m[:,1]), np.interp(tt, t, m[:,2]), 0, np.interp(tt, t, m[:,4]), np.interp(tt, t, yaw), np.interp(tt, t, m[:,6]), 0])
        s0 = q(t[i]+LEAD); s0[2] = x[i,2]; s0[6] = x[i,6]
        rows0.append((n, i)); X0.append(s0); U.append(u[i:i+H]/scale); Y.append([q(t[i]+LEAD+.1*(h+1)) for h in range(H)]); V.append(x[i,3]); PEND.append(u[i-3:i])
X0, U, Y, V, PEND = map(np.asarray, (X0, U, Y, V, PEND)); print("starts", len(X0))
def report(name, P):
    th = Y[:,:,4]; dx, dy = P[:,:,0]-Y[:,:,0], P[:,:,1]-Y[:,:,1]; la = np.abs(-dx*np.sin(th)+dy*np.cos(th)); yr = P[:,:,5]-Y[:,:,5]; s = f"{name:44s}"
    for lo, hi in ((1.5, 3.5), (3.5, 8)):
        k = (V >= lo) & (V < hi); s += f" | {lo}-{hi} m/s: 0.5 s sideways med {np.median(la[k,4])*100:4.1f} p90 {np.percentile(la[k,4],90)*100:4.0f} cm, yaw rate err {np.median(np.abs(yr[k,4])):.2f}"
    print(s, flush=True)

def live(delay, parallel):
    f = RSSMFilter(c.planner.dynamics.rssm, st.params, st.action_scale, low_speed=None, device="cpu", delay_steps=delay, parallel=parallel)
    f.lidar_features_host = lambda v: v; out = []
    for n, (k, (a, x, u, lm)) in enumerate(zip(starts, att)):
        f.reset(); hs = []
        for i in range(len(u)):
            ctrl = u[i-1] if i else np.zeros(2); meas = M[midx[n]+i,1:8] if midx[n]+i >= 0 else x[0]; pose = np.array([0., 0., x[i,4]])
            if parallel:
                f.wait(); p = f.planning_predictor(ctrl); hs.append((np.asarray(p.h), np.asarray(p.s))); f.step_async(O[k+i], L[k+i], pose, ctrl, meas)
            else:
                f.step(O[k+i], L[k+i], pose, ctrl, meas); p = f.planning_predictor(); hs.append((np.asarray(p.h), np.asarray(p.s)))
        out.append(hs)
    f.wait(); return f, out
X, A = jnp.asarray(X0, jnp.float32), jnp.asarray(U, jnp.float32)
for delay, par in ((0, True), (3, True), (3, False), (2, True), (4, True)):
    f, mem = live(delay, par); base = f.predictor()
    h = jnp.asarray(np.stack([mem[n][i][0] for n, i in rows0])); s = jnp.asarray(np.stack([mem[n][i][1] for n, i in rows0]))
    roll = jax.jit(jax.vmap(lambda h, s, x, u: base.replace(h=h, s=s).rollout_members(x, u)[0]))
    report(f"real code, rssm_delay_steps {delay}, {'parallel' if par else 'in step'}", np.asarray(roll(h, s, X, A)))
