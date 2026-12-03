import sys, numpy as np
from scipy.ndimage import uniform_filter1d
w = lambda a: (a+np.pi)%(2*np.pi)-np.pi
K = sys.argv[1]; LR = .17145
for n in sys.argv[2:]:
    z = np.load(f"{K}/{n}-sig.npz"); L = np.load(f"results/dryrun/{n}/measured_states.npz", allow_pickle=True)["log"]
    p = z["pf"]; t = p[:,1]; yaw = np.unwrap(p[:,4])
    win = 9
    X, Y, H = (uniform_filter1d(v, win) for v in (p[:,2], p[:,3], yaw)); Tt = t-.08
    g = z["imu"]; gt, gz = g[:,1], uniform_filter1d(g[:,4], 5)
    cx, cy = X+LR*np.cos(H), Y+LR*np.sin(H)
    best = None
    def err(off, tau, c, sel):
        q = L[sel,0]+off+tau
        ex, ey = L[sel,c]-np.interp(q,Tt,cx), L[sel,c+1]-np.interp(q,Tt,cy); return q, ex, ey
    mv = L[:,4] > 2.0
    base = t[0]-L[0,0]
    for step, span in ((.2, 60), (.02, .4), (.002, .04), (.0005, .004)):
        c0 = best if best is not None else base+20
        O = np.arange(c0-span, c0+span, step); sc = []
        for o in O: _, ex, ey = err(o, 0, 1, mv); sc.append(np.median(np.hypot(ex, ey)))
        best = O[int(np.argmin(sc))]
    print("==", n, "clock offset fitted, median position error", round(100*min(sc),1), "cm (offset absorbs any pure along-track lag)")
    h = np.interp(L[:,0]+best, Tt, H)
    vx = np.gradient(uniform_filter1d(cx, 15), Tt); vy = np.gradient(uniform_filter1d(cy, 15), Tt)
    for nm, c, tau in (("measured now", 1, 0.0),):
        for name, lo, hi in (("turn right <-0.5",-9,-.5),("straight",-.15,.15),("0.5..1.2",.5,1.2),("1.2..2.2",1.2,2.2)):
            r = np.interp(L[:,0]+best, gt, gz); m = mv & (r>=lo)&(r<hi); q = L[m,0]+best
            ex, ey = L[m,1]-np.interp(q,Tt,cx), L[m,2]-np.interp(q,Tt,cy); hh = np.interp(q,Tt,H)
            ct = np.arctan2(np.interp(q,Tt,vy), np.interp(q,Tt,vx))
            if m.sum() > 10: print(f"  {nm:13s} {name:17s} n {m.sum():4d}: estimated minus true: left {100*np.median(-ex*np.sin(hh)+ey*np.cos(hh)):+.1f} cm, ahead {100*np.median(ex*np.cos(hh)+ey*np.sin(hh)):+.1f} cm, heading {np.median(w(L[m,5]-hh)):+.3f} rad, yaw rate {np.median(L[m,6]-r[m]):+.2f} | true slip {np.median(w(ct-hh)):+.3f}, slip given to the model {np.median(L[m,7]):+.3f}")
    for name, lo, hi in (("turn right <-0.5",-9,-.5),("straight",-.15,.15),("0.5..1.2",.5,1.2),("1.2..2.2",1.2,2.2)):
        out = []
        for tau in (.26,.27,.28,.29,.30):
            q = L[:,0]+best+tau; r = np.interp(q, gt, gz); m = mv&(r>=lo)&(r<hi); q = q[m]; hh = np.interp(q,Tt,H)
            ex, ey = L[m,8]-np.interp(q,Tt,cx), L[m,9]-np.interp(q,Tt,cy)
            out.append((np.median(ex*np.cos(hh)+ey*np.sin(hh)), tau, np.median(-ex*np.sin(hh)+ey*np.cos(hh)), np.median(w(L[m,12]-hh)), np.median(L[m,13]-r[m]), np.median(L[m,14]), np.median(w(np.arctan2(np.interp(q,Tt,vy),np.interp(q,Tt,vx))-hh)), m.sum()))
        b = min(out, key=lambda v: abs(v[0]))
        print(f"  planner start {name:17s} n {b[7]:4d}: (matches {1000*b[1]:.0f} ms ahead) left {100*b[2]:+.1f} cm, ahead {100*b[0]:+.1f}, heading {b[3]:+.3f}, yaw rate {b[4]:+.2f} | slip {b[5]:+.3f} true {b[6]:+.3f}")
