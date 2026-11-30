"""What the world models output at a few moments of a recorded RSSM run, side by side: predicted path and guessed LiDAR
on the map, the LiDAR beams now (reconstruction) and 1.0 s ahead, and the estimated speed / yaw rate / slip.

    python scripts/plot_world_model_outputs.py results/dryrun/diag-v11-75ms models/rssm-v11 models/rssm-v12 \
        models/rssm-v13 --labels v11 v12 v13

Each model re-filters the run's recorded readings and predicts 1.5 s ahead with the commands that were really sent.
In car-path runs the saved state is the planner's (the measurement predicted through the actuation delay), so the
pose input and the "real" path are that state, not the simulator's truth (car log section 17). Moments are picked
automatically, skipping hard stops (speed falling by more than 0.8 m/s in the window): a fast approach to a wall,
slow next to a wall, a corner, and a clear straight.
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sit_lmpc.config import load_config
from sit_lmpc.experiments.runner import build_vehicle_dynamics
from sit_lmpc.world.rssm import RSSM, latent_rollout
from sit_lmpc.world.rssm_runtime import LR, RSSMFilter

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2")
REAL = "#1f1f1f"
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
HORIZON = 15
AHEAD = 10
LIDAR_OFFSET = 0.275


def beam_angles(beams=64, fov=np.deg2rad(270.0), full=1080):
    groups = np.array_split(np.arange(full), beams)
    angles = np.linspace(-fov / 2, fov / 2, full)
    return np.asarray([angles[g].mean() for g in groups])


def points(pose_cog, ranges, angles):
    x, y, yaw = pose_cog
    lx = x - LR * np.cos(yaw) + LIDAR_OFFSET * np.cos(yaw)
    ly = y - LR * np.sin(yaw) + LIDAR_OFFSET * np.sin(yaw)
    keep = ranges < 9.5
    return lx + ranges[keep] * np.cos(yaw + angles[keep]), ly + ranges[keep] * np.sin(yaw + angles[keep])


def pick_moments(true, real_near, jump, valid):
    speed, yaw_rate = true[:, 3], np.abs(true[:, 5])
    picks = []
    rules = (
        ("fast approach (wall < 0.35 m 1.0 s later)",
         lambda t: speed[t] > 1.5 and real_near[t] > 0.5 and real_near[t + AHEAD] < 0.35),
        ("slow next to a wall", lambda t: speed[t] < 1.2 and real_near[t] < 0.35),
        ("corner", lambda t: yaw_rate[t] > 1.2 and real_near[t] > 0.45 and speed[t] > 1.5),
        ("clear straight", lambda t: yaw_rate[t] < 0.1 and real_near[t] > 0.6 and speed[t] > 2.0),
    )
    for name, rule in rules:
        found = [t for t in valid if rule(t) and speed[t:t + HORIZON + 1].min() > speed[t] - 0.8]
        if found:
            picks.append((name, found[len(found) // 2]))
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("models", nargs="+")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--low-speed", type=float, nargs=2, default=(0.8, 1.2))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    labels = args.labels or [Path(m).name for m in args.models]
    run = Path(args.run)
    config = load_config(str(run / "config.yaml"))
    _, st = build_vehicle_dynamics(config)
    observations = np.load(run / "encoder_observations.npy")
    lidar = np.load(run / "rssm_lidar.npy")
    true = np.load(run / "encoder_true_states.npy")
    real = np.exp(lidar)
    real_near = real.min(axis=1)
    scale = np.asarray(st.action_scale)
    jump = np.r_[True, np.hypot(*np.diff(true[:, :2], axis=0).T) > 1.0]
    valid = [t for t in range(5, len(observations) - HORIZON) if not jump[t - 4:t + HORIZON + 1].any()]
    moments = pick_moments(true, real_near, jump, valid)
    angles = beam_angles()

    outputs = []
    for name in args.models:
        f = RSSMFilter(name, st.params, st.action_scale, low_speed=tuple(args.low_speed))
        hs, ss, anchors = [], [], []
        for t in range(len(observations)):
            if jump[t]:
                f.reset()
            x, y, yaw = true[t, 0], true[t, 1], true[t, 4]
            anchors.append(f.step_features(observations[t], lidar[t], (x - LR * np.cos(yaw), y - LR * np.sin(yaw), yaw),
                                           observations[t, 7:9]))
            hs.append(np.asarray(f.h))
            ss.append(np.asarray(f.s))
        hs, ss, anchors = np.asarray(hs), np.asarray(ss), np.asarray(anchors)
        base = f.predictor()
        per = {}
        for _, t in moments:
            a = observations[t + 1:t + HORIZON + 1, 7:9] / scale
            xs, hh, sh = latent_rollout(base.model, base.network, base.st_params, base.action_scale, base.timestep,
                                        base.integrator_timestep, jnp.asarray(hs[t]), jnp.asarray(ss[t]),
                                        jnp.asarray(true[t], jnp.float32), jnp.asarray(a, jnp.float32),
                                        jax.random.key(0), sample=False, low_speed=base.low_speed)
            ahead, _ = base.model.apply(base.network, hh, sh, method=RSSM.decode_lidar)
            now, _ = base.model.apply(base.network, jnp.asarray(hs[t]), jnp.asarray(ss[t]), method=RSSM.decode_lidar)
            per[t] = {"path": np.asarray(xs), "ahead": np.exp(np.asarray(ahead)), "now": np.exp(np.asarray(now)),
                      "anchor": anchors[t]}
        outputs.append(per)

    rows = len(moments)
    fig = plt.figure(figsize=(21, 4.6 * rows + 0.8))
    grid = fig.add_gridspec(rows, 4, width_ratios=[1.25, 1.1, 1.1, 0.8], hspace=0.42, wspace=0.28)
    folder = run / "map" if (run / "map").is_dir() else sorted((run / "checkpoints").glob("trial-*"))[-1] / "map"
    spec = yaml.safe_load(sorted(folder.glob("*_map.yaml"))[0].read_text())
    image = plt.imread(folder / spec["image"])
    res, origin = spec["resolution"], spec["origin"]
    extent = [origin[0], origin[0] + image.shape[1] * res, origin[1], origin[1] + image.shape[0] * res]
    for row, (title, t) in enumerate(moments):
        ax = fig.add_subplot(grid[row, 0])
        ax.imshow(image, cmap="gray", extent=extent, origin="upper", alpha=0.55)
        later = t + AHEAD
        px, py = points((true[later, 0], true[later, 1], true[later, 4]), real[later], angles)
        ax.scatter(px, py, s=9, color=REAL, zorder=3, label="real LiDAR 1.0 s later")
        ax.plot(true[t:t + HORIZON + 1, 0], true[t:t + HORIZON + 1, 1], color=REAL, lw=2.4, label="real path 1.5 s",
                zorder=4)
        ax.plot(true[t, 0], true[t, 1], "o", color=REAL, ms=7, zorder=5)
        for k, (label, per) in enumerate(zip(labels, outputs)):
            o = per[t]
            color = COLORS[k % len(COLORS)]
            ax.plot(o["path"][:, 0], o["path"][:, 1], color=color, lw=1.8, label=f"{label} path", zorder=4)
            pose = o["path"][AHEAD - 1]
            gx, gy = points((pose[0], pose[1], pose[4]), o["ahead"][AHEAD - 1], angles)
            ax.scatter(gx, gy, s=10, marker="x", color=color, lw=1.2, zorder=3)
        ax.set_xlim(true[t, 0] - 3.5, true[t, 0] + 3.5)
        ax.set_ylim(true[t, 1] - 3.5, true[t, 1] + 3.5)
        ax.set_aspect("equal")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.scatter([], [], s=10, marker="x", color=MUTED, label="guessed LiDAR 1.0 s ahead (at guessed pose)")
        ax.set_title(f"{title}\nstep {t}, {true[t, 3]:.1f} m/s", fontsize=10, color=INK, loc="left")
        if row == 0:
            ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)

        for col, (which, step, name) in enumerate((("now", t, "LiDAR now (reconstruction of the scan just seen)"),
                                                   ("ahead", later, "LiDAR 1.0 s ahead (guess vs real)"))):
            bx = fig.add_subplot(grid[row, 1 + col])
            bx.plot(np.rad2deg(angles), real[step], color=REAL, lw=2.2, label="real")
            for k, (label, per) in enumerate(zip(labels, outputs)):
                guess = per[t]["now"] if which == "now" else per[t]["ahead"][AHEAD - 1]
                bx.plot(np.rad2deg(angles), guess, color=COLORS[k % len(COLORS)], lw=1.5, label=label)
            bx.axhline(0.35, color="#ec4647", ls="--", lw=1)
            bx.set_ylim(0, 3.0)
            bx.set_xlim(-135, 135)
            bx.set_xlabel("beam angle [deg], 0 = straight ahead, + = left", color=INK, fontsize=8.5)
            bx.set_ylabel("range [m]", color=INK, fontsize=8.5)
            bx.set_title(f"{name}\nnearest: real {real[step].min():.2f} m, " +
                         ", ".join(f"{lab} {(per[t]['now'] if which == 'now' else per[t]['ahead'][AHEAD - 1]).min():.2f}"
                                   for lab, per in zip(labels, outputs)), fontsize=9.5, color=INK, loc="left")
            bx.grid(True, color=GRID, lw=0.8)
            for side in ("top", "right"):
                bx.spines[side].set_visible(False)
            bx.tick_params(colors=MUTED, labelsize=8)
            if row == 0 and col == 0:
                bx.legend(fontsize=7.5, loc="upper right", ncol=2)

        cx = fig.add_subplot(grid[row, 3])
        names = ("speed\n[m/s]", "yaw rate\n[rad/s]", "slip x10\n[rad]", "pos. error\n1.0 s [m]")
        truth = [true[t, 3], true[t, 5], 10 * true[t, 6], 0.0]
        width = 0.8 / (len(outputs) + 1)
        y = np.arange(len(names))
        cx.bar(y - 0.4 + width / 2, truth, width, color=REAL, label="real")
        for k, (label, per) in enumerate(zip(labels, outputs)):
            o = per[t]
            anchor = o["anchor"]
            error = float(np.hypot(*(o["path"][AHEAD - 1, :2] - true[later, :2])))
            cx.bar(y - 0.4 + width * (k + 1.5), [anchor[1], anchor[2], 10 * anchor[3], error], width,
                   color=COLORS[k % len(COLORS)], label=label)
        cx.set_xticks(y, names, fontsize=8)
        cx.axhline(0, color=MUTED, lw=0.8)
        cx.grid(True, axis="y", color=GRID, lw=0.8)
        for side in ("top", "right"):
            cx.spines[side].set_visible(False)
        cx.tick_params(colors=MUTED, labelsize=8)
        cx.set_title("Estimated now (filter) and\nposition error 1.0 s ahead", fontsize=9.5, color=INK, loc="left")
        if row == 0:
            cx.legend(fontsize=7.5, loc="upper right")
    fig.subplots_adjust(top=1 - 1.1 / (4.6 * rows + 0.8))
    fig.suptitle(f"{run.name}: world-model outputs at {rows} moments ({', '.join(labels)}; black = real)",
                 fontsize=13, color=INK, x=0.06, ha="left", y=1 - 0.2 / (4.6 * rows + 0.8))
    out = Path(args.out) if args.out else run / "world_model_outputs.png"
    fig.savefig(out, dpi=105, bbox_inches="tight", facecolor="white")
    print("saved", out, "moments", [(n, t) for n, t in moments])


if __name__ == "__main__":
    main()
