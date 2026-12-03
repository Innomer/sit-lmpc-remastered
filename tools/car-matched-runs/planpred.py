import sys, json, numpy as np
from pathlib import Path
wrap = lambda a: (a + np.pi) % (2*np.pi) - np.pi
for a in sys.argv[1:]:
    d = Path(a); z = np.load(d/'plan_log.npz', allow_pickle=True); S, A, TR = z['state'], z['actions'], z['trajectory']
    rows = []; cur = 0
    for l in open(d/'trajectories/index.jsonl'):
        r = json.loads(l); q = np.load(d/'trajectories'/r['file'], allow_pickle=True); lm = np.asarray(q['controllers']) == 'lmppi'
        x = q['cartesian'][:-1][lm]; n = len(x)
        if not n: continue
        assert np.allclose(S[cur:cur+n,:2], x[:,:2], atol=1e-3), (r['attempt_id'], cur)
        for h in (1, 3, 5):
            for i in range(n-h):
                p, y = TR[cur+i, h-1], x[i+h]
                if x[i,3] < 1.5: continue
                dx, dy = p[0]-y[0], p[1]-y[1]
                rows.append((h, i, x[i,3], -dx*np.sin(y[4])+dy*np.cos(y[4]), wrap(p[4]-y[4]), wrap(y[4]-x[i,4])*0+p[5]-y[5], r['outcome']=='success'))
        cur += n
    R = np.array(rows, float); print(d.name, "(plan compared with the driven path; later steps replanned)")
    for h in (1, 3, 5):
        for nm, q in (("first 4 s", (R[:,0]==h)&(R[:,1]<40)), ("later", (R[:,0]==h)&(R[:,1]>=40))):
            if q.sum() < 20: continue
            print(f"   {h*.1:.1f} s ahead, {nm:9s} n {q.sum():4d} | sideways mean {R[q,3].mean()*100:+.1f} median {np.median(np.abs(R[q,3]))*100:.1f} p90 {np.percentile(np.abs(R[q,3]),90)*100:.0f} cm | heading median {np.degrees(np.median(np.abs(R[q,4]))):.1f} deg | yaw rate median {np.median(np.abs(R[q,5])):.2f} rad/s")
