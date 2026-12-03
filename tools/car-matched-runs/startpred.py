import sys, json, numpy as np
from pathlib import Path
wrap = lambda a: (a + np.pi) % (2*np.pi) - np.pi
for a in sys.argv[1:]:
    d = Path(a); M = np.load(d/'measured_states.npz', allow_pickle=True)['log']
    t, m, p = M[:,0], M[:,1:8], M[:,8:15]
    ids, learned, k = [], [], []
    for l in open(d/'trajectories/index.jsonl'):
        r = json.loads(l); z = np.load(d/'trajectories'/r['file'], allow_pickle=True); n = len(z['controls'])
        ids += [r['attempt_id']]*n; learned += (np.asarray(z['controllers']) == 'lmppi').tolist(); k += list(range(n))
    n = min(len(ids), len(t)); ids, learned, k = map(np.array, (ids[:n], learned[:n], k[:n]))
    best = []
    for T in np.arange(.1, .45, .02):
        al, la, he, sp, sel = [], [], [], [], []
        for i in range(n-5):
            if ids[i] != ids[i+5] or m[i,3] < 1.5: continue
            w = slice(i, i+6); tt = t[i]+T
            x, y = np.interp(tt, t[w], m[w,0]), np.interp(tt, t[w], m[w,1]); yaw = np.interp(tt, t[w], np.unwrap(m[w,4])); v = np.interp(tt, t[w], m[w,3])
            dx, dy = p[i,0]-x, p[i,1]-y
            al.append(dx*np.cos(yaw)+dy*np.sin(yaw)); la.append(-dx*np.sin(yaw)+dy*np.cos(yaw)); he.append(wrap(p[i,4]-yaw)); sp.append(p[i,3]-v); sel.append(i)
        best.append((np.median(np.abs(al)), T, *map(np.array, (al, la, he, sp, sel))))
    e, T, al, la, he, sp, sel = min(best, key=lambda b: b[0])
    print(f"{d.name}: start state fits the measured state {T*1000:.0f} ms later")
    for who, q in (("warm-up", ~learned[sel]), ("learned, first 4 s", learned[sel] & (k[sel] < 40)), ("learned, later", learned[sel] & (k[sel] >= 40))):
        if q.sum() < 20: continue
        print(f"   {who:20s} n {q.sum():4d} | sideways median {np.median(np.abs(la[q]))*100:.1f} p90 {np.percentile(np.abs(la[q]),90)*100:.0f} cm | along {np.median(al[q])*100:+.1f} cm | heading median {np.degrees(np.median(np.abs(he[q]))):.1f} p90 {np.degrees(np.percentile(np.abs(he[q]),90)):.1f} deg")
