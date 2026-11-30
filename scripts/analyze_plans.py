"""Did the planner see the wall coming? For a run with plan_log.npz (the chosen plan of every learned step), compare
each chosen plan with what really happened.

    python scripts/analyze_plans.py results/dryrun/diag-v11-75ms

Per wall touch (car body against the occupancy map, on the driven path): the plans made 0.2-1.5 s before it, with
the clearance each one predicted at the moment of the touch (body to wall, from the map) and the nearest LiDAR range
v11 guessed there. A touch is "planned" when the plans 0.3-1.0 s before it already put the body on the wall,
"seen" when they put it within 0.15 m, otherwise "not seen". Over all steps: how far the chosen plan was from the
real path, and whether its predicted wall clearance was too optimistic (predicted minus real, positive = the plan
thought it had more room than it had).
"""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.planners.lmppi import footprint_corners
from sit_lmpc.track.walls import MapContact
from sit_lmpc.world.rssm import RSSM, latent_rollout
from sit_lmpc.world.rssm_runtime import RSSMFilter

LEADS = (0.5, 1.0, 1.5)


def learned_attempts(run):
    out = []
    for line in open(run / "trajectories" / "index.jsonl"):
        row = json.loads(line)
        data = np.load(run / "trajectories" / row["file"], allow_pickle=True)
        if np.any(np.asarray(data["controllers"]) == "lmppi"):
            out.append((row, np.asarray(data["cartesian"]), np.asarray(data["frenet"])))
    return out


def align(log_states, attempts):
    """Driven (attempt, index) for each plan row: the nearest driven point to the plan's start state, moving forward
    through the attempts in order."""
    places = []
    a, cursor = 0, 0
    for state in log_states:
        best = None
        for k in range(a, min(a + 2, len(attempts))):
            path = attempts[k][1]
            low = cursor if k == a else 0
            high = min(len(path), low + 12)
            if low >= high:
                continue
            d = np.hypot(path[low:high, 0] - state[0], path[low:high, 1] - state[1])
            j = int(np.argmin(d))
            if best is None or d[j] < best[2]:
                best = (k, low + j, float(d[j]))
        if best is None or best[2] > 0.6:
            places.append(None)
            continue
        a, cursor = best[0], best[1]
        places.append((best[0], best[1]))
    return places


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run = Path(args.run)
    raw = yaml.safe_load((run / "config.yaml").read_text())
    config = load_config(str(run / "config.yaml"))
    half_width = float(config.planner.half_width)
    folder = run / "map" if (run / "map").is_dir() else sorted((run / "checkpoints").glob("trial-*"))[-1] / "map"
    contact = MapContact(sorted(folder.glob("*_map.yaml"))[0], footprint_corners(0.58, 0.31, -0.0065), 0.0)
    log = np.load(run / "plan_log.npz")
    attempts = learned_attempts(run)
    places = align(log["state"], attempts)
    matched = sum(p is not None for p in places)
    print(f"{run.name}: {len(places)} plans, {matched} matched to the driven path, {len(attempts)} learned attempts")

    lidar = None
    if "h" in log.files:
        dynamics = raw["planner"]["dynamics"]
        _, st = build_vehicle_dynamics(config)
        filt = RSSMFilter(dynamics["rssm"], st.params, st.action_scale,
                          low_speed=tuple(dynamics["rssm_low_speed"]) if dynamics.get("rssm_low_speed") else None)
        base = filt.predictor()
        horizon = log["trajectory"].shape[1]

        @jax.jit
        def nearest(h, s, x, a):
            def one(h1, s1, x1, a1):
                _, hs, ss = latent_rollout(base.model, base.network, base.st_params, base.action_scale,
                                           base.timestep, base.integrator_timestep, h1, s1, x1, a1,
                                           jax.random.key(0), sample=False, low_speed=base.low_speed)
                mean, _ = base.model.apply(base.network, hs, ss, method=RSSM.decode_lidar)
                return jnp.exp(mean).min(axis=-1)
            return jax.vmap(one)(h, s, x, a)

        parts = []
        for start in range(0, len(places), 512):
            sl = slice(start, start + 512)
            parts.append(np.asarray(nearest(jnp.asarray(log["h"][sl]), jnp.asarray(log["s"][sl]),
                                            jnp.asarray(log["state"][sl], jnp.float32),
                                            jnp.asarray(log["actions"][sl, :horizon], jnp.float32))))
        lidar = np.concatenate(parts)

    def predicted_clearance(row, step):
        pose = log["trajectory"][row, step]
        return contact.clearance(pose[0], pose[1], pose[4])

    errors = {lead: [] for lead in LEADS}
    optimism = {lead: [] for lead in LEADS}
    for row, place in enumerate(places):
        if place is None:
            continue
        k, i = place
        path = attempts[k][1]
        for lead in LEADS:
            step = int(round(lead / 0.1))
            if i + step < len(path):
                pred = log["trajectory"][row, step - 1]
                real = path[i + step]
                errors[lead].append(np.hypot(pred[0] - real[0], pred[1] - real[1]))
                optimism[lead].append(predicted_clearance(row, step - 1) - contact.clearance(real[0], real[1], real[4]))
    print("\nChosen plan vs the real path (the car re-plans every step, so this includes plans it later changed)")
    print("ahead | position error median / p90 | predicted minus real wall clearance, median (+ = plan too optimistic) | share optimistic by > 0.1 m")
    for lead in LEADS:
        e, o = np.asarray(errors[lead]), np.asarray(optimism[lead])
        if len(e):
            print(f"{lead:4.1f} s | {np.median(e):5.2f} / {np.percentile(e, 90):4.2f} m"
                  f"                | {np.median(o):+5.2f} m                                                     | {np.mean(o > 0.1):4.0%}")

    print("\nWall touches on the driven path")
    print("attempt  outcome  touch step  s [m] | plans 0.3-1.0 s before: predicted body clearance at the touch, min / median"
          " | plan's corner |ey| max | v11 nearest LiDAR guess | verdict")
    verdicts = {"planned": 0, "seen": 0, "not seen": 0, "no plans": 0}
    rows_by_place = {}
    for row, place in enumerate(places):
        if place is not None:
            rows_by_place.setdefault(place[0], []).append((place[1], row))
    report = []
    for k, (meta, path, frenet) in enumerate(attempts):
        touch = next((i for i in range(len(path)) if contact.contact(path[i, 0], path[i, 1], path[i, 4])), None)
        if touch is None:
            continue
        before = []
        for i, row in rows_by_place.get(k, []):
            lead = touch - i
            if 3 <= lead <= 10 and lead - 1 < log["trajectory"].shape[1]:
                before.append((lead, row, predicted_clearance(row, lead - 1),
                               float(np.abs(log["frenet"][row, :, 1]).max()),
                               float(lidar[row, lead - 1]) if lidar is not None else np.nan))
        if not before:
            verdict = "no plans"
            text = "-"
        else:
            clear = np.asarray([b[2] for b in before])
            verdict = "planned" if clear.min() <= 0.02 else "seen" if clear.min() <= 0.15 else "not seen"
            text = (f"{clear.min():5.2f} / {np.median(clear):5.2f} m | {max(b[3] for b in before):5.2f} (line {half_width:.2f})"
                    f" | {min(b[4] for b in before):5.2f} m")
        verdicts[verdict] += 1
        report.append({"attempt": meta["attempt_id"], "outcome": meta["outcome"], "touch": touch,
                       "s": float(frenet[touch, 0]), "verdict": verdict,
                       "plans": [{"lead_s": b[0] * 0.1, "predicted_clearance": b[2], "corner_ey": b[3],
                                  "lidar_guess": b[4]} for b in before]})
        print(f"{meta['attempt_id']:7d}  {meta['outcome']:8s} {touch:10d} {frenet[touch, 0]:6.1f} | {text} | {verdict}")
    print("\n" + ", ".join(f"{name}: {count}" for name, count in verdicts.items()))
    if lidar is not None:
        print(f"v11 nearest-LiDAR guess over all chosen plans: median {np.median(lidar):.2f} m, "
              f"below the 0.35 m clearance margin in {np.mean(lidar.min(axis=1) < 0.35):.0%} of plans")
    out = Path(args.out) if args.out else run / "plan_analysis.json"
    out.write_text(json.dumps({"verdicts": verdicts, "touches": report,
                               "errors": {str(l): [float(np.median(errors[l])), float(np.percentile(errors[l], 90))]
                                          for l in LEADS if errors[l]},
                               "optimism": {str(l): float(np.median(optimism[l])) for l in LEADS if optimism[l]}},
                              indent=1) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
