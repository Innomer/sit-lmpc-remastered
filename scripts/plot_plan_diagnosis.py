"""Why does v11 pick plans that end at a wall? One figure from a run with plan_log.npz (planner.plan_log: true), plus
the planner_steps.npy of other runs for comparison.

    python scripts/plot_plan_diagnosis.py results/dryrun/diag-v11-75ms \
        --compare results/dryrun/long-bike-65ms results/dryrun/long-v11-75ms results/dryrun/cap10-bike-65ms \
                  results/dryrun/cap10-v11-75ms-resumed3 \
        --labels "bicycle 2.5" "v11 2.5" "bicycle 10" "v11 10"

Panels: two wall touches on the map with the plans chosen before them; how each touch was classified (see
analyze_plans.py, run it first); v11's guessed nearest LiDAR range against the real one; how often no candidate stayed
inside the out-of-bounds line; predicted against real turning; prediction error on smooth against reversing steering.
"""

import argparse
import json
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
from sit_lmpc.world.rssm import RSSM, bicycle, latent_rollout
from sit_lmpc.world.rssm_runtime import RSSMFilter

V11 = "#f47230"
BIKE = "#257de0"
REAL = "#1f1f1f"
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
LINE = "#d03b3b"


def learned(run):
    out = []
    for line in open(run / "trajectories" / "index.jsonl"):
        row = json.loads(line)
        data = np.load(run / "trajectories" / row["file"], allow_pickle=True)
        if np.any(np.asarray(data["controllers"]) == "lmppi"):
            out.append((row, np.asarray(data["cartesian"]), np.asarray(data["controls"])))
    return out


def style(ax, title):
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def replay(run, base, st, horizon=10):
    """v11 and bicycle on the commands actually sent (shifted by the delay), from the measured states."""
    config = load_config(str(run / "config.yaml"))
    delay = int(round(config.simulation.ros.actuation_delay / config.simulation.timestep))
    memory, latent, true = (np.load(run / name) for name in ("rssm_memory.npy", "encoder_z.npy", "encoder_true_states.npy"))
    attempts = learned(run)
    scale = np.asarray(st.action_scale)
    params = jnp.asarray(st.params, jnp.float32)
    v11 = jax.jit(jax.vmap(lambda h, s, x, u: base.replace(h=h, s=s).rollout_members(x, u)[0]))
    bike = jax.jit(jax.vmap(lambda x, u: jax.lax.scan(lambda y, c: (bicycle(params, y, c, 0.1, 0.02),) * 2, x, u)[1]))
    cursor = max(len(true) - sum(len(a[2]) for a in attempts) - (len(attempts) - 1), 0)
    rows = []
    for _, _, controls in attempts:
        n = len(controls)
        starts = [t for t in range(delay, n - horizon) if cursor + t + horizon < len(true)]
        if starts:
            index = np.asarray([cursor + t for t in starts])
            u = np.stack([controls[t - delay:t - delay + horizon] for t in starts])
            pv = np.asarray(v11(jnp.asarray(memory[index]), jnp.asarray(latent[index]),
                                jnp.asarray(true[index], jnp.float32), jnp.asarray(u / scale, jnp.float32)))
            pb = np.asarray(bike(jnp.asarray(true[index], jnp.float32), jnp.asarray(u, jnp.float32)))
            real = np.stack([true[i + 1:i + horizon + 1] for i in index])
            strong = np.where(np.abs(u[:, :, 0] / scale[0]) > 0.3, np.sign(u[:, :, 0]), 0.0)
            flips = np.asarray([np.sum(np.diff(r[r != 0]) != 0) for r in strong])

            def turn(path, k):
                return np.unwrap(np.column_stack((true[index, 4], path[:, k, 4])), axis=1)[:, 1] - true[index, 4]

            for k in (4, 9):
                rows.append(np.column_stack((np.full(len(index), k), turn(pv, k), turn(pb, k), turn(real, k),
                                             np.hypot(*(pv[:, k, :2] - real[:, k, :2]).T),
                                             np.hypot(*(pb[:, k, :2] - real[:, k, :2]).T), flips)))
        cursor += n + 1
    return np.concatenate(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--compare", nargs="*", default=[])
    parser.add_argument("--labels", nargs="*", default=[])
    parser.add_argument("--touches", nargs=2, type=int, default=None, help="two attempt ids to draw on the map")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run = Path(args.run)
    raw = yaml.safe_load((run / "config.yaml").read_text())
    config = load_config(str(run / "config.yaml"))
    _, st = build_vehicle_dynamics(config)
    dynamics = raw["planner"]["dynamics"]
    low = tuple(dynamics["rssm_low_speed"]) if dynamics.get("rssm_low_speed") else None
    base = RSSMFilter(dynamics["rssm"], st.params, st.action_scale, low_speed=low).predictor()
    log = np.load(run / "plan_log.npz")
    analysis = json.loads((run / "plan_analysis.json").read_text())
    half_width = float(config.planner.half_width)

    real_lidar = np.exp(np.load(run / "rssm_lidar.npy")).min(axis=1)
    memory = np.load(run / "rssm_memory.npy")
    trace_index = np.asarray([int(np.abs(memory - h).sum(axis=1).argmin()) for h in log["h"]])

    @jax.jit
    def guessed(h, s, x, a):
        def one(h1, s1, x1, a1):
            _, hs, ss = latent_rollout(base.model, base.network, base.st_params, base.action_scale, base.timestep,
                                       base.integrator_timestep, h1, s1, x1, a1, jax.random.key(0), sample=False,
                                       low_speed=base.low_speed)
            mean, _ = base.model.apply(base.network, hs, ss, method=RSSM.decode_lidar)
            return jnp.exp(mean).min(axis=-1)
        return jax.vmap(one)(h, s, x, a)

    guess = np.concatenate([np.asarray(guessed(jnp.asarray(log["h"][i:i + 512]), jnp.asarray(log["s"][i:i + 512]),
                                                jnp.asarray(log["state"][i:i + 512], jnp.float32),
                                                jnp.asarray(log["actions"][i:i + 512], jnp.float32)))
                            for i in range(0, len(log["h"]), 512)])

    fig = plt.figure(figsize=(17, 10.5))
    grid = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.42)

    folder = run / "map" if (run / "map").is_dir() else sorted((run / "checkpoints").glob("trial-*"))[-1] / "map"
    spec = yaml.safe_load(sorted(folder.glob("*_map.yaml"))[0].read_text())
    image = plt.imread(folder / spec["image"])
    resolution, origin = spec["resolution"], spec["origin"]
    extent = [origin[0], origin[0] + image.shape[1] * resolution, origin[1], origin[1] + image.shape[0] * resolution]
    centre = np.loadtxt(sorted(folder.glob("*_centerline.csv"))[0], delimiter=",", comments="#")
    tangent = np.gradient(centre[:, :2], axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / np.linalg.norm(tangent, axis=1)[:, None]
    attempts = {row["attempt_id"]: path for row, path, _ in learned(run)}
    touches = analysis["touches"]
    chosen = args.touches or [t["attempt"] for t in touches if t["verdict"] == "seen"][:1] + \
        [t["attempt"] for t in touches if t["verdict"] == "planned"][:1]
    places = {}
    cursor_rows = 0
    for attempt_id, path in attempts.items():
        places[attempt_id] = cursor_rows
        cursor_rows += len(path)
    for slot, attempt_id in enumerate(chosen[:2]):
        touch = next(t for t in touches if t["attempt"] == attempt_id)
        path = attempts[attempt_id]
        ax = fig.add_subplot(grid[0, slot])
        ax.imshow(image, cmap="gray", extent=extent, origin="upper", alpha=0.85)
        for side in (1, -1):
            edge = centre[:, :2] + side * half_width * normal
            ax.plot(edge[:, 0], edge[:, 1], "--", color=LINE, lw=1, label="out-of-bounds line" if side == 1 else None)
        i = touch["touch"]
        point = path[i]
        rows = [r for r in range(len(log["state"]))
                if np.hypot(*(log["state"][r, :2] - path[max(i - 10, 0), :2])) < 2.5]
        near = [r for r in rows if 0.2 <= np.hypot(*(log["state"][r, :2] - point[:2])) / max(log["state"][r, 3], 0.3) <= 1.2]
        for n, r in enumerate(near[::2]):
            plan = log["trajectory"][r]
            ax.plot(plan[:, 0], plan[:, 1], color=V11, lw=1.1, alpha=0.6,
                    label="chosen plans (1.5 s), before the touch" if n == 0 else None)
        ax.plot(path[:i + 1, 0], path[:i + 1, 1], color=REAL, lw=2, label="real path")
        ax.plot(point[0], point[1], "x", color=LINE, ms=12, mew=3, label="body touches wall")
        ax.set_xlim(point[0] - 2.2, point[0] + 2.2)
        ax.set_ylim(point[1] - 2.2, point[1] + 2.2)
        ax.set_aspect("equal")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_title(f"Attempt {attempt_id}: touch at s = {touch['s']:.1f} m ({touch['verdict']})",
                     fontsize=10.5, color=INK, loc="left")
        if slot == 0:
            ax.legend(fontsize=7.5, loc="lower left", framealpha=0.9)

    ax = fig.add_subplot(grid[0, 2])
    names = ["planned", "seen", "not seen"]
    counts = [analysis["verdicts"].get(n, 0) for n in names]
    ax.bar(names, counts, color=[V11, "#f9a87a", "#d9d9d9"], width=0.6)
    for k, c in enumerate(counts):
        ax.text(k, c + 0.05, str(c), ha="center", color=INK, fontsize=10)
    style(ax, "Wall touches: did the plans see them?")
    ax.set_ylabel("wall touches", color=INK)
    ax.set_ylim(0, max(counts) + 1.6)
    ax.text(0.98, 0.98, "planned: plan had the body on the wall\nseen: plan within 0.15 m of it\n"
            "not seen: plan more than 0.15 m away", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top",
            ha="right")

    ax = fig.add_subplot(grid[0, 3])
    leads = np.arange(1, 16)
    flagged, close_guess = [], []
    for j in leads - 1:
        ok = trace_index + j + 1 < len(real_lidar)
        real = real_lidar[trace_index[ok] + j + 1]
        g = guess[ok, j]
        close = real < 0.35
        flagged.append(np.mean(g[close] < 0.35) if close.any() else np.nan)
        close_guess.append(np.median(g[close]) if close.any() else np.nan)
    ax.plot(leads * 0.1, close_guess, "-o", color=V11, ms=4, lw=2, label="v11's guess when the real nearest wall is < 0.35 m")
    ax.axhline(0.35, color=LINE, ls="--", lw=1, label="clearance-cost margin 0.35 m")
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("guessed nearest LiDAR range [m], median", color=INK)
    ax.set_xlabel("how far ahead in the plan [s]", color=INK)
    for x, f in zip(leads[::3] * 0.1, np.asarray(flagged)[::3]):
        ax.annotate(f"{f:.0%}", (x, 0.04), ha="center", fontsize=7.5, color=MUTED)
    ax.text(0.1, 0.12, "share of those moments the guess fell below the margin:", fontsize=7.5, color=MUTED)
    style(ax, "v11's LiDAR guess misses close walls")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = fig.add_subplot(grid[1, 0])
    labels, shares = [], []
    for label, other in zip(args.labels, args.compare):
        steps = np.load(Path(other) / "planner_steps.npy")
        labels.append(label)
        shares.append(np.mean(steps[:, 3] == 0))
    steps = np.load(run / "planner_steps.npy")
    labels.append("v11 2.5 (this run)")
    shares.append(np.mean(steps[:, 3] == 0))
    colors = [V11 if "v11" in l else BIKE for l in labels]
    ax.barh(labels[::-1], np.asarray(shares[::-1]) * 100, color=colors[::-1], height=0.6)
    for k, v in enumerate(shares[::-1]):
        ax.text(v * 100 + 0.5, k, f"{v:.1%}", va="center", fontsize=9, color=INK)
    style(ax, "Steps with no candidate inside the line")
    ax.set_xlabel("share of learned steps [%]", color=INK)

    table = replay(run, base, st)
    ax = fig.add_subplot(grid[1, 1])
    for n, k in enumerate((4, 9)):
        q = table[(table[:, 0] == k) & (np.abs(table[:, 3]) > 0.2)]
        v = np.median(q[:, 1] / q[:, 3])
        b = np.median(q[:, 2] / q[:, 3])
        ax.bar(n - 0.18, v, 0.34, color=V11, label="v11" if n == 0 else None)
        ax.bar(n + 0.18, b, 0.34, color=BIKE, label="bicycle" if n == 0 else None)
        ax.text(n - 0.18, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        ax.text(n + 0.18, b + 0.02, f"{b:.2f}", ha="center", fontsize=9)
    ax.axhline(1.0, color=REAL, lw=1.2, ls="--", label="real")
    ax.set_xticks([0, 1], ["0.5 s ahead", "1.0 s ahead"])
    ax.set_ylim(0, 1.6)
    ax.set_ylabel("predicted turn / real turn, median", color=INK)
    style(ax, "Predicted turning vs real")
    ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(grid[1, 2])
    groups = (("smooth steering", 0, 1), ("2-4 reversals", 2, 4))
    names = []
    for n, (name, lo, hi) in enumerate(groups):
        q = table[(table[:, 0] == 9) & (table[:, 6] >= lo) & (table[:, 6] <= hi)]
        v, b = np.median(q[:, 4]), np.median(q[:, 5])
        ax.bar(n - 0.18, v, 0.34, color=V11, label="v11" if n == 0 else None)
        ax.bar(n + 0.18, b, 0.34, color=BIKE, label="bicycle" if n == 0 else None)
        ax.text(n - 0.18, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
        ax.text(n + 0.18, b + 0.01, f"{b:.2f}", ha="center", fontsize=9)
        names.append(f"{name}\nn = {len(q)}")
    ax.set_xticks([0, 1], names)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("position error, median [m]", color=INK)
    style(ax, "Error on the commands really sent, 1.0 s")
    ax.legend(fontsize=8, loc="upper left")

    ax = fig.add_subplot(grid[1, 3])
    leads_s = [float(k) for k in analysis["errors"]]
    ax.plot(leads_s, [analysis["errors"][k][0] for k in analysis["errors"]], "-o", color=V11, lw=2, label="median")
    ax.plot(leads_s, [analysis["errors"][k][1] for k in analysis["errors"]], "--o", color=V11, lw=1.5, alpha=0.6,
            label="1 in 10 worse than")
    ax.axhline(0.8 - 0.155, color=MUTED, ls=":", lw=1)
    ax.text(0.5, 0.8 - 0.155 + 0.02, "room from centre to wall, about", fontsize=7.5, color=MUTED)
    ax.set_xlabel("how far ahead [s]", color=INK)
    ax.set_ylabel("chosen plan vs real path [m]", color=INK)
    ax.set_ylim(0, 1.1)
    style(ax, "Chosen plan against what happened")
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"{run.name}: why v11 picks plans that end at a wall", fontsize=13, color=INK, x=0.07, ha="left",
                 y=0.97)
    out = Path(args.out) if args.out else run / "plan_diagnosis.png"
    fig.savefig(out, dpi=115, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
