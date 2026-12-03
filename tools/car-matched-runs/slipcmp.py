import sys, json, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm_runtime import RSSMFilter
from sit_lmpc.dynamics.st import PARAMETER_FIELDS
w = lambda a: (a+np.pi)%(2*np.pi)-np.pi
K = sys.argv[1]
for n in sys.argv[2:]:
    d = Path("results/dryrun")/n; c = load_config(str(d/"config.yaml")); _, st = build_vehicle_dynamics(c)
    p = dict(zip(PARAMETER_FIELDS, np.asarray(st.params, float))); LR = p["lr"]
    O, LI, TS = np.load(d/"encoder_observations.npy"), np.load(d/"rssm_lidar.npy"), np.load(d/"encoder_true_states.npy")
    L = np.load(d/"measured_states.npz", allow_pickle=True)["log"]; z = np.load(f"{K}/{n}-sig.npz"); b = z["pf"]; Tt = b[:,1]-.08
    H = savgol_filter(np.unwrap(b[:,4]), 25, 2); X, Y = b[:,2], b[:,3]; dt = np.median(np.diff(Tt))
    Xs, Ys = uniform_filter1d(X,9), uniform_filter1d(Y,9); cx, cy = Xs+LR*np.cos(H), Ys+LR*np.sin(H)
    vx, vy = savgol_filter(X, 31, 2, deriv=1)/dt, savgol_filter(Y, 31, 2, deriv=1)/dt; g = uniform_filter1d(z["imu"][:,4], 5); gt = z["imu"][:,1]
    mv = L[:,4] > 2; best = None
    for step, span in ((.2,60),(.02,.4),(.002,.04),(.0005,.004)):
        c0 = best if best is not None else b[0,1]-L[0,0]+20; G = np.arange(c0-span, c0+span, step)
        best = G[int(np.argmin([np.median(np.hypot(L[mv,1]-np.interp(L[mv,0]+o,Tt,cx), L[mv,2]-np.interp(L[mv,0]+o,Tt,cy))) for o in G]))]
    att = []; cur = cm = 0
    for l in open(d/"trajectories/index.jsonl"):
        r = json.loads(l); q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, u = q["cartesian"], q["controls"]
        k = next(i for i in range(cur, len(TS)) if np.allclose(TS[i,:2], x[0,:2], atol=1e-3)); cur = k+len(u)
        m = next(i for i in range(cm, len(L)) if np.allclose(L[i,8:10], x[1,:2], atol=1e-3)); cm = m+len(u)-1
        att.append((k, m-1, x, u))
    def replay(shift):
        f = RSSMFilter(c.planner.dynamics.rssm, st.params, st.action_scale, low_speed=None); out = []
        for k, m, x, u in att:
            f.reset()
            for i in range(len(u)):
                j = i-1-shift; ct = u[j] if j >= 0 else np.zeros(2); o = O[k+i].copy(); o[7:9] = ct
                a = f.step_features(o, LI[k+i], np.array([0,0,x[i,4]]), ct)
                if i > 10 and m+i >= 0: out.append((m+i, *a))
        return np.array(out, float)
    R = {s: replay(s) for s in (3, 0)}; idx = R[3][:,0].astype(int); M = L[idx]; q = M[:,0]+best
    rate = np.interp(q, gt, g); v = M[:,4]; hh = np.interp(q, Tt, H)
    rear = w(np.arctan2(np.interp(q,Tt,vy), np.interp(q,Tt,vx))-hh); speed = np.hypot(np.interp(q,Tt,vx), np.interp(q,Tt,vy)); true = np.arctan(np.tan(rear)+LR*rate/np.maximum(speed,.5))
    new = LR*M[:,6]/np.maximum(v,.5)-v*M[:,6]/(p["mu"]*p["C_Sr"]*9.81)
    E = {"now: steering only": M[:,7], "new formula": new, "v11 (delay matched)": R[3][:,4], "v11 (as trained, newest command)": R[0][:,4]}
    print("==", n, "rows", len(M))
    for name, mm in (("straight, v > 3", (abs(rate)<.2)&(v>3)), ("left > 1.0, v > 3", (rate>1)&(v>3)), ("right < -0.4, v > 3", (rate<-.4)&(v>3)), ("v 1.5-3", (v>1.5)&(v<=3))):
        print(f"  {name} n {mm.sum()} | true slip median {np.median(true[mm]):+.3f}")
        for k, e in E.items(): print(f"      {k:34s} median {np.median(e[mm]):+.3f} | average miss {np.mean(abs(e-true)[mm]):.3f} rad, worst 10% {np.percentile(abs(e-true)[mm],90):.3f}")
    print("  v11 yaw rate miss (delay matched)", np.round(np.mean(abs(R[3][:,3]-rate)),3), "measured", np.round(np.mean(abs(M[:,6]-rate)),3), "| speed miss", np.round(np.mean(abs(R[3][:,2]-speed)[speed>2]),3), "measured", np.round(np.mean(abs(v-speed)[speed>2]),3))
