"""Does feeding the world model's own guessed scan back in, as if it were the next reading, help it see walls ahead?
Same check as check_lidar_guess.py, with two ways of predicting 1.5 s ahead from each step of a recorded run:

- prior (as the planner does now): each step, the memory advances and the latent comes from the prior;
- feedback: each step, the guessed scan and sensors are passed through the encoder and the posterior, as if they had
  been read: LiDAR = decoded scan; IMU acceleration x / y, gyro, wheel speed = decoded sensors; PF pose change =
  from the predicted motion; previous command = the command.

    python scripts/check_lidar_feedback.py results/dryrun/diag-v11-75ms models/rssm-v11 models/rssm-v14
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm import RSSM, bicycle, clamp, latent_rollout, residual_weight
from sit_lmpc.world.rssm_runtime import LR, RSSMFilter

HORIZON = 15


def feedback_rollout(f, h, s, x, actions):
    model, network, st = f.model, f.network, f.st_params
    mean, std = f.obs_mean, f.obs_std
    scale, low = f.action_scale, f.low_speed

    def step(carry, a):
        h, s, x = carry
        u = a * scale
        x_next = clamp(bicycle(st, x, u, f.dt, f.integrator)
                       + residual_weight(x, low) * model.apply(network, x, u, h, s, method=RSSM.residual))
        h_next = model.apply(network, h, s, u, x_next, method=RSSM.advance)
        p_mean, _ = model.apply(network, h_next, method=RSSM.prior)
        s_prior = jnp.concatenate([s[:model.config.condition], p_mean])
        lidar, _ = model.apply(network, h_next, s_prior, method=RSSM.decode_lidar)
        decoded, _ = model.apply(network, h_next, s_prior, u, method=RSSM.decode_sensors)
        rear0 = x[:2] - LR * jnp.stack([jnp.cos(x[4]), jnp.sin(x[4])])
        rear1 = x_next[:2] - LR * jnp.stack([jnp.cos(x_next[4]), jnp.sin(x_next[4])])
        d = rear1 - rear0
        c, si = jnp.cos(x[4]), jnp.sin(x[4])
        motion = jnp.stack([c * d[0] + si * d[1], -si * d[0] + c * d[1], x_next[4] - x[4]]) / f.dt
        sensors = jnp.concatenate([decoded * std[:4] + mean[:4], motion, u])
        embedding = model.apply(network, lidar, (sensors - mean) / std, method=RSSM.embed)
        s_next, _ = model.apply(network, h_next, embedding, method=RSSM.posterior)
        out, _ = model.apply(network, h_next, s_next, method=RSSM.decode_lidar)
        return (h_next, s_next, x_next), jnp.exp(out).min()

    return jax.lax.scan(step, (h, s, x), actions)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--near", type=float, default=0.35)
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
    actions = (np.stack([observations[t + 1:t + HORIZON + 1, 7:9] for t in starts]) / scale).astype(np.float32)
    for name in args.models:
        f = RSSMFilter(name, st.params, st.action_scale, low_speed=(0.8, 1.2))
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

        def prior_one(h, s, x, a):
            _, hh, sh = latent_rollout(base.model, base.network, base.st_params, base.action_scale, base.timestep,
                                       base.integrator_timestep, h, s, x, a, jax.random.key(0), sample=False,
                                       low_speed=base.low_speed)
            mean, _ = base.model.apply(base.network, hh, sh, method=RSSM.decode_lidar)
            return jnp.exp(mean).min(axis=-1)

        modes = {"prior (now)": jax.jit(jax.vmap(prior_one)),
                 "feedback": jax.jit(jax.vmap(lambda h, s, x, a: feedback_rollout(f, h, s, x, a)))}
        print(f"{name}")
        for mode, fn in modes.items():
            guess = np.concatenate([np.asarray(fn(jnp.asarray(hs[starts[i:i + 512]]), jnp.asarray(ss[starts[i:i + 512]]),
                                                  jnp.asarray(true[starts[i:i + 512]], jnp.float32),
                                                  jnp.asarray(actions[i:i + 512])))
                                    for i in range(0, len(starts), 512)])
            parts = []
            for j in (0, 4, 9, 14):
                r, g = real[starts + j + 1], guess[:, j]
                close = r < args.near
                parts.append(f"{(j + 1) * 0.1:.1f}s {np.mean(g[close] < args.near):3.0%} ({np.median(g[close]):.2f} m, "
                             f"corr {np.corrcoef(g, r)[0, 1]:.2f}, false {np.mean(g[r > 0.6] < args.near):.0%})")
            print(f"  {mode:12s} close walls flagged: " + " | ".join(parts))


if __name__ == "__main__":
    main()
