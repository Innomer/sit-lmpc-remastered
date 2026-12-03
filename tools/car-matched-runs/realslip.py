"""Rear-axle slide and wheel speed on the real car from the particle-filter pose: python realslip.py <signals.npz> ..."""
import sys, numpy as np
from scipy.signal import savgol_filter
w = lambda a: (a+np.pi)%(2*np.pi)-np.pi; G = 5.4562*9.81; X=[]; Y=[]; V=[]; LAB=[]
for f in sys.argv[1:]:
    z = np.load(f); p = z["pf"]; o = z["odom"]; p = p[np.r_[True, np.diff(p[:,1]) > 1e-4]]; t = p[:,1]; dt = np.median(np.diff(t)); T = np.arange(t[0], t[-1], .02)
    gap = np.interp(T, t[1:], np.diff(t)); x, y, h = np.interp(T,t,p[:,2]), np.interp(T,t,p[:,3]), np.interp(T,t,np.unwrap(p[:,4])); n = 21
    vx, vy, r, hs = savgol_filter(x,n,2,deriv=1)/.02, savgol_filter(y,n,2,deriv=1)/.02, savgol_filter(h,n,2,deriv=1)/.02, savgol_filter(h,n,2)
    v = np.hypot(vx, vy); slide = w(np.arctan2(vy,vx)-hs); ws = np.interp(T, o[:,1], o[:,2])
    k = (v > 1.2)&(v < 6)&(np.abs(slide) < .3)&(gap < .06); X += list(v[k]*r[k]); Y += list(slide[k]); V += list(v[k]); LAB += [f]*k.sum()
    s = k&(np.abs(r) < .15)&(v > 1.5); print(f.split("/")[-1], f"pose rate {1/dt:.0f} Hz, n {k.sum()}, top speed {np.percentile(v[k],99):.1f} m/s, v*r p95 {np.percentile(np.abs(v[k]*r[k]),95):.1f} m/s2, wheel speed / pose speed on straights {np.median(ws[s]/v[s]):.3f}")
X, Y, V = map(np.array, (X, Y, V)); LAB = np.array(LAB)
for nm, m in [("all", np.ones(len(X), bool))]+[(f.split("/")[-1], LAB == f) for f in sys.argv[1:]]:
    A = np.c_[X[m], np.ones(m.sum())]; c, *_ = np.linalg.lstsq(A, Y[m], rcond=None); print(f"{nm}: slide = {c[0]:+.4f} * v*r {c[1]:+.4f} rad | simulator tyres at grip 1.05: {-1/(1.0489*G):+.4f} | grip that would fit {-1/(c[0]*G):.2f}")
for lo, hi in ((-6,-2.5),(-2.5,-1),(-.3,.3),(1,2.5),(2.5,4),(4,7)):
    m = (X > lo)&(X < hi)
    if m.sum() > 50: print(f"  v*r {lo:+.1f}..{hi:+.1f}: n {m.sum():5d} real slide median {np.median(Y[m]):+.3f} rad, formula {-np.median(X[m])/(1.0489*G):+.3f}, no slide 0")
