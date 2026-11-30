"""How well do world models guess the nearest wall ahead in a recorded RSSM run? Each model re-filters the run's
recorded readings (encoder_observations.npy, rssm_lidar.npy; the true pose stands in for the PF pose), then from every
step predicts 1.5 s ahead with the commands that were really sent and decodes the LiDAR.

    python scripts/check_lidar_guess.py results/dryrun/diag-v11-75ms models/rssm-v11 models/rssm-v12

Per model and look-ahead: for moments when the real nearest wall was under --near (0.35 m), the median guessed
nearest range and how often the guess was also under --near (flagged); how often it flags a wall that is really more
than 0.6 m away (false alarm); correlation of guess and real. Also the 1.0 s position error and the same split for
speed under 1.2 m/s.
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm import RSSM, latent_rollout
from sit_lmpc.world.rssm_runtime import LR, RSSMFilter

HORIZON = 15


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--near", type=float, default=0.35)
    parser.add_argument("--low-speed", type=float, nargs=2, default=(0.8, 1.2))
    args = parser.parse_args()
    run = Path(args.run)
    config = load_config(str(run / "config.yaml"))
    _, st = build_vehicle_dynamics(config)
    observations = np.load(run / "encoder_observations.npy")
    lidar = np.load(run / "rssm_lidar.npy")
    true = np.load(run / "encoder_true_states.npy")
    real = np.exp(lidar).min(axis=1)
    scale = np.asarray(st.action_scale)
    jump = np.r_[True, np.hypot(*np.diff(true[:, :2], axis=0).T) > 1.0]
    starts = np.asarray([t for t in range(len(observations) - HORIZON) if not jump[t + 1:t + HORIZON + 1].any()])
    actions = np.stack([observations[t + 1:t + HORIZON + 1, 7:9] for t in starts]) / scale
    slow = true[starts, 3] < 1.2
    print(f"{run.name}: {len(starts)} starts, {np.mean(slow):.0%} below 1.2 m/s")
    for name in args.models:
        f = RSSMFilter(name, st.params, st.action_scale, low_speed=tuple(args.low_speed))
        hs, ss = [], []
        for t in range(len(observations)):
            if jump[t]:
                f.reset()
            x, y, yaw = true[t, 0], true[t, 1], true[t, 4]
            f.step_features(observations[t], lidar[t], (x - LR * np.cos(yaw), y - LR * np.sin(yaw), yaw),
                            observations[t, 7:9])
            hs.append(np.asarray(f.h))
            ss.append(np.asarray(f.s))
        hs, ss = np.asarray(hs), np.asarray(ss)
        base = f.predictor()

        @jax.jit
        def roll(h, s, x, a):
            def one(h1, s1, x1, a1):
                xs, hh, sh = latent_rollout(base.model, base.network, base.st_params, base.action_scale,
                                            base.timestep, base.integrator_timestep, h1, s1, x1, a1,
                                            jax.random.key(0), sample=False, low_speed=base.low_speed)
                mean, _ = base.model.apply(base.network, hh, sh, method=RSSM.decode_lidar)
                return jnp.exp(mean).min(axis=-1), xs[:, :2]
            return jax.vmap(one)(h, s, x, a)

        guesses, paths = [], []
        for i in range(0, len(starts), 512):
            index = starts[i:i + 512]
            g, p = roll(jnp.asarray(hs[index]), jnp.asarray(ss[index]), jnp.asarray(true[index], jnp.float32),
                        jnp.asarray(actions[i:i + 512], jnp.float32))
            guesses.append(np.asarray(g))
            paths.append(np.asarray(p))
        guess, path = np.concatenate(guesses), np.concatenate(paths)
        error = np.hypot(*(path[:, 9] - true[starts + 10, :2]).T)
        print(f"{name}: 1.0 s position error median {np.median(error):.2f} m (below 1.2 m/s {np.median(error[slow]):.2f} m)")
        for j in (0, 4, 9, 14):
            r, g = real[starts + j + 1], guess[:, j]
            close = r < args.near
            close_slow = close & slow
            print(f"  {(j + 1) * 0.1:.1f} s ahead | walls < {args.near} m (n={close.sum()}): guess {np.median(g[close]):.2f} m, "
                  f"flagged {np.mean(g[close] < args.near):.0%} (slow: {np.mean(g[close_slow] < args.near):.0%}, n={close_slow.sum()})"
                  f" | false alarms (real > 0.6 m) {np.mean(g[r > 0.6] < args.near):.0%} | corr {np.corrcoef(g, r)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
