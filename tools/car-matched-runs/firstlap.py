import sys, json, numpy as np
from pathlib import Path
d = Path("results/dryrun")/sys.argv[1]; want = [int(v) for v in sys.argv[2].split(",")]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
z = np.load(d/"plan_log.npz"); S, A, F, LM = z["state"], z["actions"], z["frenet"], z["lambdas"]; P = np.load(d/"planner_steps.npy")
for l in open(d/"trajectories/index.jsonl"):
    r = json.loads(l)
    if r["attempt_id"] not in want: continue
    q = np.load(d/"trajectories"/r["file"], allow_pickle=True); x, f, u = q["cartesian"], q["frenet"], q["controls"]
    print(d.name, "attempt", r["attempt_id"], r["outcome"], r.get("termination_reason"))
    print(" step   s     v    ey  head  steer yawrate | steer cmd  accel | legal near | planned ey at 0.3 0.6 0.9 1.2 1.5 s | end v | lambdas")
    for i in range(min(N, len(u))):
        j = np.flatnonzero(np.abs(S[:,0]-x[i,0])+np.abs(S[:,1]-x[i,1]) < 1e-3)
        row = f"{i:4d} {f[i,0]:5.1f} {f[i,3]:5.2f} {f[i,1]:+.2f} {f[i,4]:+.2f} {x[i,2]:+.2f} {x[i,5]:+6.2f}  | {u[i,0]:+6.2f} {u[i,1]:+6.2f}  |"
        if len(j): j = j[0]; row += f" {int(P[j,3]):4d} {int(P[j,2]):4d} | " + " ".join(f"{v:+.2f}" for v in F[j,2::3,1]) + f" | {F[j,-1,3]:.1f} | {LM[j,0]:.1f} {LM[j,1]:.1f}"
        print(row)
