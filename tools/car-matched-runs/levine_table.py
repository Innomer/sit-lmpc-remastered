import json, sys, numpy as np
from pathlib import Path
from sit_lmpc.planners.lmppi import footprint_corners
from sit_lmpc.track.walls import MapContact
m=MapContact('tracks/levine_sim/levine_sim_map.yaml',footprint_corners(.58,.31,-.0065),0.)
for a in sys.argv[1:]:
    d=Path(a); P=np.load(d/'planner_steps.npy'); warm=[];laps=[];clean=0;F=[];gap=[]
    for l in open(d/'trajectories/index.jsonl'):
        r=json.loads(l); z=np.load(d/'trajectories'/r['file'],allow_pickle=True); n=len(z['controls'])*.1
        if not np.any(np.asarray(z['controllers'])=='lmppi'): warm.append(n); continue
        c=min(m.clearance(x[0],x[1],x[4]) for x in z['cartesian'])
        if r['outcome']=='success': laps.append(round(n,1)); clean+=c>0; gap.append(c)
        else: F.append(f"{r['termination_reason']} at s {z['frenet'][-1,0]:.0f} v {z['frenet'][-1,3]:.1f}")
    print(f"{d.name}: warm-up {np.mean(warm):.1f} s | learned laps {len(laps)} of {len(laps)+len(F)}, clean {clean}, {laps} | nearest wall on laps {min(gap) if gap else -1:.2f} m | failures {F} | no legal plan {np.mean(P[:,3]==0):.1%}, none near stored laps {np.mean(P[:,2]==0):.0%} | top speed {P[:,1].max():.1f}")
