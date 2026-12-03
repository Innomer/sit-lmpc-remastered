import sys, json, numpy as np
from scipy.signal import savgol_filter
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.dynamics.st import PARAMETER_FIELDS
w = lambda a: (a+np.pi)%(2*np.pi)-np.pi
K = sys.argv[1]
for n in sys.argv[2:]:
    c = load_config(f"results/dryrun/{n}/config.yaml"); _, st = build_vehicle_dynamics(c); p = dict(zip(PARAMETER_FIELDS, np.asarray(st.params, float)))
    z = np.load(f"{K}/{n}-sig.npz"); b = z["pf"]; t = b[:,1]-.08; H = savgol_filter(np.unwrap(b[:,4]), 51, 2)
    dt = np.median(np.diff(t)); vx, vy = savgol_filter(b[:,2],51,2,deriv=1)/dt, savgol_filter(b[:,3],51,2,deriv=1)/dt
    r = np.interp(t, z["imu"][:,1], savgol_filter(z["imu"][:,4], 25, 2)); v = np.hypot(vx, vy); slide = w(np.arctan2(vy, vx)-H)
    drop = json.loads(open(f"results/dryrun/{n}.conditions.jsonl").readline())["time"]
    print("==", n, "mu in the planner", round(p["mu"],3), "C_Sr", round(p["C_Sr"],2), "max lateral acceleration is mu*9.81 =", round(9.81*1.0489,1), "/", round(9.81*.7,1))
    for name, m in (("before drop", t < drop), ("after drop", t > drop+5)):
        k = m & (v > 2.5) & (v < 6) & (np.abs(r) > .8) & (np.abs(slide) < .5); x = v[k]*r[k]/(p["C_Sr"]*9.81); y = -slide[k]
        mu = np.sum(x*x)/np.sum(x*y); f = lambda mu: np.mean(np.abs(-slide[k]-x/mu))
        ay = np.abs(v*r)[k]
        print(f"  {name}: n {k.sum()}, grip that fits the rear slide {mu:.2f}, mean |slide| {np.mean(np.abs(slide[k])):.3f} rad, slip formula error with grip 1.05: {f(1.0489):.3f}, with 0.7: {f(.7):.3f} rad, lateral acceleration median {np.median(ay):.1f} p95 {np.percentile(ay,95):.1f} max {np.percentile(ay,99.8):.1f}")
