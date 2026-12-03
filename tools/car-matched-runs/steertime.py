import sys, numpy as np
from scipy.ndimage import uniform_filter1d
K = sys.argv[1]; LR = .17145
for n in sys.argv[2:]:
    z = np.load(f"{K}/{n}-sig.npz"); L = np.load(f"results/dryrun/{n}/measured_states.npz", allow_pickle=True)["log"]
    b = z["pf"]; Tt = b[:,1]-.08; H = uniform_filter1d(np.unwrap(b[:,4]),9); cx, cy = uniform_filter1d(b[:,2],9)+LR*np.cos(H), uniform_filter1d(b[:,3],9)+LR*np.sin(H)
    mv = L[:,4] > 2; best = None
    for step, span in ((.2,60),(.02,.4),(.002,.04),(.0005,.004)):
        c0 = best if best is not None else b[0,1]-L[0,0]+20; G = np.arange(c0-span, c0+span, step)
        best = G[int(np.argmin([np.median(np.hypot(L[mv,1]-np.interp(L[mv,0]+o,Tt,cx), L[mv,2]-np.interp(L[mv,0]+o,Tt,cy))) for o in G]))]
    D = z["drive"]; keep = np.r_[True, np.diff(D[:,0]) > 0]; D = D[keep]
    def acting(t): return D[np.clip(np.searchsorted(D[:,0], t, side="right")-1, 0, len(D)-1), 3]
    m = mv & (np.abs(np.r_[0, np.diff(L[:,0])]-.1) < .02); G = np.arange(-.15, .15, .005)
    print("==", n, "steps", m.sum())
    for nm, c, tau in (("now (measured state)", 3, 0.), ("plan start", 10, .275)):
        e = [np.sqrt(np.mean((L[m,c]-acting(L[m,0]+best+tau+g))**2)) for g in G]; k = int(np.argmin(e))
        print(f"  {nm}: assumed steering equals the steering that really acts {1000*G[k]:+.0f} ms from its time (error {e[k]:.4f}, at 0 ms {np.interp(0,G,e):.4f} rad)")
    r = uniform_filter1d(z["imu"][:,4],5); gt = z["imu"][:,1]
    print("  steps between new steering values in /drive (ms):", np.round(1000*np.percentile(np.diff(D[np.r_[True, np.abs(np.diff(D[:,3]))>1e-4],0]),[10,50,90])))
