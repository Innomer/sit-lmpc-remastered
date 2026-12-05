"""Does v11's memory see a local patch, and can it tag stored laps per place?
python patchmem.py <K> <run> [<run> ...]   (Levine car-matched runs in results/dryrun; truth = the simulator's true states)"""
import sys
import json
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path
from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm_runtime import RSSMFilter
from sit_lmpc.world.rssm import latent_rollout, bicycle, clamp

K = sys.argv[1]
H = 10
PATCH = (15.5, 21.5)


def replay(n):
    d = Path("results/dryrun") / n
    c = load_config(str(d / "config.yaml"))
    _, st = build_vehicle_dynamics(c)
    dyn = c.planner.dynamics
    lag = dyn.rssm_delay_steps
    low = tuple(dyn.rssm_low_speed) if dyn.rssm_low_speed is not None else None
    TS = np.load(d / "encoder_true_states.npy")
    MEM = np.load(d / "rssm_memory.npy")
    EZ = np.load(d / "encoder_z.npy")
    f = RSSMFilter(dyn.rssm, st.params, st.action_scale, low_speed=low)
    rows = []
    check = [0.0]
    cur = 0
    for l in open(d / "trajectories/index.jsonl"):
        r = json.loads(l)
        att = r["attempt_id"]
        q = np.load(d / "trajectories" / r["file"], allow_pickle=True)
        x = q["cartesian"]
        u = q["controls"]
        fr = q["frenet"]
        k = cur
        while not np.allclose(TS[k, :2], x[0, :2], atol=1e-3):
            k += 1
        cur = k + len(u)
        for i in range(len(u)):
            if i >= 15 and i - lag + H <= len(u) and att >= 4:
                a = u[i - lag:i - lag + H] / np.asarray(st.action_scale)
                rows.append(dict(att=att, s=float(fr[i, 0]), x0=TS[k + i].copy(), A=a, h=MEM[k + i].copy(),
                                 z=EZ[k + i].copy(), truth=None, ok=r["outcome"] == "success"))
    return rows, f, st, low, check


def first_changed(n):
    p = Path("results/dryrun") / (n + ".conditions.jsonl")
    if not p.exists():
        return 9
    done = 0
    for l in open(Path("results/dryrun") / n / "trajectories/index.jsonl"):
        r = json.loads(l)
        if r["outcome"] == "success":
            done += 1
            if done == 8:
                return r["attempt_id"] + 1
    return 99


for n in sys.argv[2:]:
    rows, f, st, low, check = replay(n)
    first = first_changed(n)
    att = np.array([r["att"] for r in rows])
    s = np.array([r["s"] for r in rows])
    x0 = np.stack([r["x0"] for r in rows])
    A = np.stack([r["A"] for r in rows])
    h = np.stack([r["h"] for r in rows])
    z = np.stack([r["z"] for r in rows])
    post = att >= first
    AS = jnp.asarray(st.action_scale, jnp.float32)
    P = jnp.asarray(st.params, jnp.float32)
    key = jax.random.key(0)

    @jax.jit
    def wm(h, z, x, a):
        return jax.vmap(lambda h, z, x, a: latent_rollout(f.model, f.network, P, AS, .1, .02, h, z, x, a, key,
                                                           sample=False, low_speed=low)[0])(h, z, x, a)

    def donor(i, want_post):
        ok = (post == want_post) & (att != att[i]) & (np.abs(s - s[i]) < .5) & (np.abs(x0[:, 3] - x0[i, 3]) < .4)
        j = np.flatnonzero(ok)
        if len(j) == 0:
            return -1
        return j[np.argmin(np.abs(x0[j, 3] - x0[i, 3]) / .4 + np.abs(x0[j, 5] - x0[i, 5]) / .5 + np.abs(x0[j, 6] - x0[i, 6]) / .05)]

    dpre = np.array([donor(i, False) for i in range(len(att))])
    has = dpre >= 0
    F = lambda v: jnp.asarray(v, jnp.float32)
    own = np.asarray(wm(F(h), F(z), F(x0), F(A)))
    sw = np.full_like(own, np.nan)
    sw[has] = np.asarray(wm(F(h[dpre[has]]), F(z[dpre[has]]), F(x0[has]), F(A[has])))
    dist = np.hypot(own[:, H - 1, 0] - sw[:, H - 1, 0], own[:, H - 1, 1] - sw[:, H - 1, 1])
    dist5 = np.hypot(own[:, 4, 0] - sw[:, 4, 0], own[:, 4, 1] - sw[:, 4, 1])
    hd = np.full(len(att), np.nan)
    hd[has] = np.linalg.norm(h[has] - h[dpre[has]], axis=1)
    tv = np.array([r["truth"] is not None for r in rows])
    err_own = np.full(len(att), np.nan)
    err_sw = np.full(len(att), np.nan)
    for i in np.flatnonzero(tv & has):
        t = rows[i]["truth"]
        err_own[i] = np.hypot(own[i, H - 1, 0] - t[H, 0], own[i, H - 1, 1] - t[H, 1])
        err_sw[i] = np.hypot(sw[i, H - 1, 0] - t[H, 0], sw[i, H - 1, 1] - t[H, 1])
    fast = x0[:, 3] > 1.5
    onp = (s >= PATCH[0]) & (s <= PATCH[1])
    after = (s > PATCH[1]) & (s <= PATCH[1] + 6)
    away = ~((s >= PATCH[0] - 3) & (s <= PATCH[1] + 8))
    print(f"== {n}: live memory from the run; first changed attempt {first}; samples {len(att)}, with a donor {has.sum()}")
    print("   behaviour distance = where v11 puts the car 0.5 / 1.0 s ahead with its own memory vs the memory of a lap from before attempt",
          first, "at the same place and speed [cm]; memory distance = |h - h_donor|")
    for name, m in (("on the patch stretch 15.5-21.5 m", onp), ("just after it, 21.5-27.5 m", after), ("rest of the lap", away)):
        for side, ms in (("before", ~post), ("after ", post)):
            mm = m & ms & has & fast
            if mm.sum() == 0:
                continue
            e = tv & mm & np.isfinite(err_own)
            print(f"   {name:34s} {side} n {mm.sum():4d} | behaviour 0.5 s median {100*np.median(dist5[mm]):5.1f} p90 {100*np.percentile(dist5[mm],90):5.1f}"
                  f" | 1.0 s median {100*np.median(dist[mm]):5.1f} p90 {100*np.percentile(dist[mm],90):5.1f} | memory median {np.median(hd[mm]):5.2f}"
                  f" | error 1 s own {100*np.nanmean(err_own[e]) if e.any() else np.nan:5.1f} vs donor {100*np.nanmean(err_sw[e]) if e.any() else np.nan:5.1f} (n {e.sum()})")
    print("   by time on the patch (after the change), behaviour distance 1.0 s median [cm], memory median:")
    t_on = np.zeros(len(att), int)
    for i in range(1, len(att)):
        if att[i] == att[i - 1] and onp[i - 1]:
            t_on[i] = t_on[i - 1] + 1
    for lo in range(0, 7):
        mm = post & has & fast & onp & (t_on == lo)
        if mm.sum():
            print(f"     step {lo} ({lo/10:.1f} s): n {mm.sum():3d} behaviour {100*np.median(dist[mm]):5.1f} memory {np.median(hd[mm]):5.2f}")
    per = []
    for q in sorted(set(att)):
        m = (att == q) & has & fast
        per.append((q, 100 * np.median(dist[m & onp]) if (m & onp).any() else np.nan, 100 * np.median(dist[m & away]) if (m & away).any() else np.nan))
    print("   per attempt, behaviour 1.0 s median on patch stretch / rest of lap [cm]:", " ".join(f"{q}:{a:.0f}/{b:.0f}" for q, a, b in per))
    np.savez(f"{K}/{n}-patchmem.npz", att=att, s=s, x0=x0, dist=dist, dist5=dist5, hd=hd, err_own=err_own, err_sw=err_sw, first=first)
