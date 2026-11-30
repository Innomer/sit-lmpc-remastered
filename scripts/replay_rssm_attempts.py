"""Every learned attempt of an RSSM car-path run (ROS sim or car): at each step, predict --horizon steps ahead with the
commands that were actually applied (shifted by the run's actuation delay) and compare with what was measured.

    python scripts/replay_rssm_attempts.py results/dryrun/dry-v11-centre-fast

Needs rssm_memory.npy, encoder_z.npy and encoder_true_states.npy (saved by RSSM runs from their resume point). Per
attempt: median position error at the horizon for v11 and the bicycle model, both from the measured state, over the
whole attempt and over the last --tail starts before it ended, and where it ended.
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
from sit_lmpc.world.rssm import bicycle
from sit_lmpc.world.rssm_runtime import RSSMFilter


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--tail", type=int, default=15)
    parser.add_argument("--low-speed", type=float, nargs=2, default=None, help="blend v11 to the bicycle model between these speeds")
    parser.add_argument("--by-speed", action="store_true", help="also print the errors grouped by the measured start speed")
    parser.add_argument("--by-steering", action="store_true",
                        help="also print the errors grouped by how often the steering-speed command reverses in the window")
    args = parser.parse_args()
    run = Path(args.run)
    raw = yaml.safe_load((run / "config.yaml").read_text())
    config = load_config(str(run / "config.yaml"))
    _, st = build_vehicle_dynamics(config)
    delay = int(round(config.simulation.ros.actuation_delay / config.simulation.timestep))
    filt = RSSMFilter(raw["planner"]["dynamics"]["rssm"], st.params, st.action_scale, low_speed=args.low_speed)
    memory = np.load(run / "rssm_memory.npy")
    latent = np.load(run / "encoder_z.npy")
    true = np.load(run / "encoder_true_states.npy")
    rows = [json.loads(line) for line in open(run / "trajectories" / "index.jsonl")]
    learned = []
    for r in rows:
        attempt = np.load(run / "trajectories" / r["file"], allow_pickle=True)
        if np.any(np.asarray(attempt["controllers"]) == "lmppi"):
            learned.append((r, attempt))
    scale = np.asarray(st.action_scale)
    params = jnp.asarray(st.params, jnp.float32)
    base = filt.predictor()

    @jax.jit
    def v11_batch(h, s, x, u):
        def one(h1, s1, x1, u1):
            return base.replace(h=h1, s=s1).rollout_members(x1, u1)[0][-1]
        return jax.vmap(one)(h, s, x, u)

    @jax.jit
    def bicycle_batch(x, u):
        def one(x1, u1):
            def advance(state, control):
                return bicycle(params, state, control, 0.1, 0.02), None
            return jax.lax.scan(advance, x1, u1)[0]
        return jax.vmap(one)(x, u)
    print(f"{run.name}: trace {len(true)} steps, delay {delay} steps, horizon {args.horizon * 0.1:.1f} s")
    print("attempt outcome   steps  end s   end v | position error at horizon, median: v11  bicycle | last starts: v11  bicycle")
    by_speed = []
    offset = len(true) - sum(len(a["controls"]) for _, a in learned) - (len(learned) - 1)
    cursor = max(offset, 0)
    for r, attempt in learned:
        controls = np.asarray(attempt["controls"])
        frenet = np.asarray(attempt["frenet"])
        n = len(controls)
        segment = true[cursor:cursor + n + 1]
        starts = [t for t in range(delay, n - args.horizon) if cursor + t + args.horizon < len(true)]
        if starts:
            index = np.asarray([cursor + t for t in starts])
            u = np.stack([controls[t - delay:t - delay + args.horizon] for t in starts])
            future = np.stack([true[i + args.horizon] for i in index])
            v11 = np.asarray(v11_batch(jnp.asarray(memory[index]), jnp.asarray(latent[index]),
                                       jnp.asarray(true[index], jnp.float32), jnp.asarray(u / scale, jnp.float32)))
            bike = np.asarray(bicycle_batch(jnp.asarray(true[index], jnp.float32), jnp.asarray(u, jnp.float32)))
            errors = np.stack((np.hypot(*(v11[:, :2] - future[:, :2]).T), np.hypot(*(bike[:, :2] - future[:, :2]).T)), axis=1)
            strong = np.where(np.abs(u[:, :, 0] / scale[0]) > 0.3, np.sign(u[:, :, 0]), 0.0)
            flips = np.asarray([np.sum(np.diff(row[row != 0]) != 0) for row in strong])
            by_speed.append(np.column_stack((true[index, 3], errors, flips)))
        else:
            errors = np.full((1, 2), np.nan)
        tail = errors[-args.tail:]
        print(f"{r['attempt_id']:7d} {r['outcome']:8s} {n:6d} {frenet[-1, 0]:6.1f} {frenet[-1, 3]:6.2f} |"
              f"                          {np.median(errors[:, 0]):5.2f}  {np.median(errors[:, 1]):5.2f}   |"
              f"            {np.median(tail[:, 0]):5.2f}  {np.median(tail[:, 1]):5.2f}")
        if len(segment) and np.hypot(*(segment[0, :2] - np.asarray(attempt["cartesian"])[0, :2])) > 1.0:
            print("        (trace and attempt start more than 1 m apart: alignment suspect)")
        cursor += n + 1
    if args.by_speed and by_speed:
        table = np.concatenate(by_speed)
        print("start speed [m/s] | starts | position error at horizon, median: v11  bicycle")
        for low, high in ((0.0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.0), (2.0, 3.0)):
            rows_in = table[(table[:, 0] >= low) & (table[:, 0] < high)]
            if len(rows_in):
                print(f"{low:4.1f}-{high:3.1f}          | {len(rows_in):6d} | {np.nanmedian(rows_in[:, 1]):5.2f}  {np.nanmedian(rows_in[:, 2]):5.2f}")
    if args.by_steering and by_speed:
        print_by_steering(np.concatenate(by_speed))


def print_by_steering(table):
    print("steering-speed reversals in the window | starts | position error at horizon, median / p90: v11  bicycle")
    for low, high, name in ((0, 1, "0-1 (smooth)"), (2, 4, "2-4"), (5, 99, "5+ (lock to lock)")):
        rows_in = table[(table[:, 3] >= low) & (table[:, 3] <= high)]
        if len(rows_in):
            print(f"{name:39s}| {len(rows_in):6d} | {np.nanmedian(rows_in[:, 1]):5.2f} / {np.nanpercentile(rows_in[:, 1], 90):4.2f}"
                  f"  {np.nanmedian(rows_in[:, 2]):5.2f} / {np.nanpercentile(rows_in[:, 2], 90):4.2f}")


if __name__ == "__main__":
    main()
