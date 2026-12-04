"""Render a video of one Levine run on the real map walls, with the lap times filling in as the laps finish.

    python scripts/render_setup_video.py results/dryrun/car-bike-matched --title "Matched to the real car" --out out.mp4
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator
from PIL import Image

from sit_lmpc.planners.lmppi import footprint_corners

TIMESTEP = 0.1
OURS, INK, MUTED, SURFACE, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
FAILED = "#d03b3b"
GRIP = "#eb6834"
NORMAL_GRIP = 1.05


def load_attempts(run):
    attempts = []
    for outcome in ("success", "failure", "incomplete"):
        for path in sorted((run / "trajectories" / outcome).glob("attempt-*.npz")):
            with np.load(path, allow_pickle=True) as data:
                controllers = [str(c) for c in data["controllers"]]
                attempts.append({"id": int(path.stem.split("-")[1]), "outcome": outcome, "states": data["cartesian"],
                                 "seconds": len(data["controls"]) * TIMESTEP, "learned": "lmppi" in controllers})
    return sorted(attempts, key=lambda a: a["id"])


def grip_changes(run, attempts):
    """(first attempt driven with the new grip, grip) for every change the condition scheduler logged."""
    path = Path(str(run) + ".conditions.jsonl")
    changes = []
    for line in path.read_text().splitlines() if path.exists() else []:
        event = json.loads(line)["event"]
        done = [a["id"] for a in attempts if a["outcome"] == "success"]
        if "mu" in event.get("condition", {}) and len(done) >= event["lap"]:
            changes.append((done[event["lap"] - 1] + 1, event["condition"]["mu"]))
        if event.get("patches") and len(done) >= event["lap"]:
            changes.append((done[event["lap"] - 1] + 1, event["patches"][0]["mu"]))
    return changes


def is_patch(run):
    path = Path(str(run) + ".conditions.jsonl")
    return path.exists() and any(json.loads(line)["event"].get("patches") for line in path.read_text().splitlines())


def believed_grip(run, attempts):
    """Average grip that v11 believes in each attempt, or None for a run without v11."""
    if not (run / "encoder_grip.npy").exists():
        return None
    grip = np.load(run / "encoder_grip.npy")
    states = np.load(run / "encoder_true_states.npy")
    averages = []
    row = 0
    for attempt in attempts:
        while not np.allclose(states[row, :2], attempt["states"][0, :2], atol=1e-3):
            row += 1
        steps = len(attempt["states"]) - 1
        averages.append(float(np.mean(grip[row:row + steps])))
        row += steps
    return averages


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--subtitle", default="")
    parser.add_argument("--warmup", type=float, default=None, help="warm-up lap time (s) when the run has no warm-up laps")
    parser.add_argument("--map", type=Path, default=Path("tracks/levine_sim/levine_sim_map.yaml"))
    parser.add_argument("--speedup", type=float, default=2.0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--max-speed", type=float, default=6.0)
    parser.add_argument("--time-range", type=float, nargs=2, default=(11.0, 21.0))
    parser.add_argument("--still", type=int, default=None, help="save only this frame, as a png")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    attempts = load_attempts(args.run)
    changes = grip_changes(args.run, attempts)
    patch = is_patch(args.run)
    warm = [a["seconds"] for a in attempts if not a["learned"] and a["outcome"] == "success"]
    warmup = float(np.mean(warm)) if warm else args.warmup
    meta = yaml.safe_load(args.map.read_text())
    image = np.asarray(Image.open(args.map.parent / meta["image"]).convert("L"))
    resolution, (x0, y0) = meta["resolution"], meta["origin"][:2]
    extent = (x0, x0 + image.shape[1] * resolution, y0, y0 + image.shape[0] * resolution)
    points = np.concatenate([a["states"][:, :2] for a in attempts])
    low, high = points.min(0) - 1.5, points.max(0) + 1.5

    left, right = (max(0, int((v - x0) / resolution) + d) for v, d in ((low[0], -2), (high[0], 3)))
    top, bottom = (max(0, image.shape[0] - int((v - y0) / resolution) + d) for v, d in ((high[1], -3), (low[1], 2)))
    extent = (x0 + left * resolution, x0 + min(right, image.shape[1]) * resolution,
              y0 + (image.shape[0] - min(bottom, image.shape[0])) * resolution, y0 + (image.shape[0] - top) * resolution)
    image = image[top:bottom, left:right]

    fig = plt.figure(figsize=(12, 6.75), facecolor=SURFACE)
    ax = fig.add_axes([0.02, 0.12, 0.6, 0.76])
    ax.imshow(np.where(image < 90, 60, np.where(image > 220, 252, 226)), cmap="gray", vmin=0, vmax=255, extent=extent,
              origin="upper", interpolation="nearest", zorder=1)
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_aspect("equal")
    ax.axis("off")
    trail = LineCollection([], cmap="viridis", linewidths=2.5, zorder=3)
    trail.set_clim(0, args.max_speed)
    ax.add_collection(trail)
    corners = np.asarray(footprint_corners(0.58, 0.31, -0.0065))
    corners = corners[np.argsort(np.arctan2(corners[:, 1], corners[:, 0]))]
    car = Polygon(corners, closed=True, facecolor=OURS, edgecolor=INK, linewidth=0.6, zorder=5)
    ax.add_patch(car)
    bar = fig.colorbar(trail, cax=fig.add_axes([0.2, 0.08, 0.24, 0.02]), orientation="horizontal")
    bar.set_label("speed [m/s]", fontsize=9, color=MUTED)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    fig.text(0.03, 0.95, args.title, fontsize=16, color=INK, va="top", weight="bold")
    fig.text(0.03, 0.895, args.subtitle, fontsize=10.5, color=MUTED, va="top")
    info = fig.text(0.68, 0.93 if changes else 0.87, "", fontsize=12, color=INK, va="top", family="monospace", linespacing=1.4)

    side = fig.add_axes([0.69, 0.4, 0.28, 0.18] if changes else [0.69, 0.14, 0.28, 0.4])
    side.set_title("Lap time, by attempt", fontsize=11, loc="left", color=INK)
    side.set_xlabel("attempt", fontsize=9, color=MUTED)
    side.set_ylabel("lap time [s]", fontsize=9, color=MUTED)
    side.tick_params(labelsize=8, colors=MUTED)
    side.grid(color=GRID)
    side.set_axisbelow(True)
    for spine in ("top", "right"):
        side.spines[spine].set_visible(False)
    side.set_xlim(0.3, max(a["id"] for a in attempts) + 0.7)
    side.set_ylim(*args.time_range)
    if warmup is not None:
        side.axhline(warmup, color=MUTED, linewidth=1.2, linestyle="--", label=f"warm-up average {warmup:.1f} s")
    for first, mu in changes:
        side.axvline(first - 0.5, color=INK, linewidth=1.2)
        side.text(first - 0.35, args.time_range[1] - 0.2, f"{'patch' if patch else 'grip'} {mu:g}", fontsize=8, color=INK, va="top")
    warm_dots, = side.plot([], [], "o", color="#9a9994", markersize=7, label="warm-up lap")
    laps, = side.plot([], [], "o-", color=OURS, linewidth=2, markersize=7, label="learned lap")
    failed, = side.plot([], [], "x", color=FAILED, markersize=8, markeredgewidth=2, label="did not finish")
    side.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.36 if changes else -0.16), ncol=2)
    if changes:
        believed = believed_grip(args.run, attempts)
        ids = [a["id"] for a in attempts]
        actual = [([NORMAL_GRIP] + [mu for first, mu in changes if i >= first])[-1] for i in ids]
        lower = fig.add_axes([0.69, 0.1, 0.28, 0.13])
        lower.set_title("Grip, by attempt", fontsize=11, loc="left", color=INK)
        lower.tick_params(labelsize=8, colors=MUTED)
        lower.grid(color=GRID)
        lower.set_axisbelow(True)
        for spine in ("top", "right"):
            lower.spines[spine].set_visible(False)
        lower.set_xlim(side.get_xlim())
        lower.set_ylim(0.3, 1.2)
        side.xaxis.set_major_locator(MaxNLocator(integer=True))
        lower.xaxis.set_major_locator(MaxNLocator(integer=True))
        actual_line, = lower.plot([], [], color=INK, linewidth=2, drawstyle="steps-mid", label="actual grip on the patch" if patch else "actual grip")
        model_line, = lower.plot([], [], "o-", color=GRIP, linewidth=2, markersize=5,
                                 label="grip used by the model" if believed is None else "grip readout (one small output of v11)")
        model_grip = [NORMAL_GRIP] * len(ids) if believed is None else believed
        lower.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

    frames = []
    stride = args.speedup / (args.fps * TIMESTEP)
    for number, attempt in enumerate(attempts):
        steps = np.arange(0, len(attempt["states"]) - 1, stride)
        frames += [(number, float(step), False) for step in steps]
        frames += [(number, float(len(attempt["states"]) - 1), True)] * (args.fps // 2)

    def draw(number, step, ended):
        attempt = attempts[number]
        states = attempt["states"]
        index = int(step)
        following = min(index + 1, len(states) - 1)
        part = step - index
        position = states[index, :2] * (1 - part) + states[following, :2] * part
        turn = (states[following, 4] - states[index, 4] + np.pi) % (2 * np.pi) - np.pi
        yaw = states[index, 4] + part * turn
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        car.set_xy(corners @ rotation.T + position)
        start = max(0, index - 40)
        path = np.vstack((states[start:index + 1, :2], position))
        trail.set_segments(np.stack((path[:-1], path[1:]), axis=1))
        trail.set_array(states[start:index + 1, 3])
        done = attempts[:number + 1] if ended else attempts[:number]
        warm_done = [a for a in done if a["outcome"] == "success" and not a["learned"]]
        learned = [a for a in done if a["learned"]]
        finished = [a for a in learned if a["outcome"] == "success"]
        missed = [a for a in done if a["outcome"] != "success"]
        warm_dots.set_data([a["id"] for a in warm_done], [a["seconds"] for a in warm_done])
        laps.set_data([a["id"] for a in learned],
                      [a["seconds"] if a["outcome"] == "success" else np.nan for a in learned])
        failed.set_data([a["id"] for a in missed], [args.time_range[0] + 0.4] * len(missed))
        if changes:
            actual_line.set_data(ids[:number + 1], actual[:number + 1])
            model_line.set_data(ids[:len(done)], model_grip[:len(done)])
        status = ""
        grip = [mu for first, mu in changes if attempt["id"] >= first]
        grip_text = f"{'patch grip ' if patch else 'grip       '} {grip[-1] if grip else NORMAL_GRIP:.2f}\n" if changes else ""
        if ended:
            status = f"finished in {attempt['seconds']:.1f} s" if attempt["outcome"] == "success" else "did not finish"
        info.set_text(f"attempt     {attempt['id']} of {attempts[-1]['id']}\n"
                      f"driven by   {'learned planner' if attempt['learned'] else 'warm-up planner'}\n"
                      f"time        {step * TIMESTEP:5.1f} s\nspeed       {states[index, 3]:5.2f} m/s\n"
                      f"learned     {len(finished)} of {len(learned)} finished\n{grip_text}\n{status}")

    if args.still is not None:
        draw(*frames[min(args.still, len(frames) - 1)])
        fig.savefig(args.out, dpi=110)
        return
    writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-crf", "24", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(args.out), dpi=160):
        for frame in frames:
            draw(*frame)
            writer.grab_frame()
    print(f"saved {args.out} ({len(frames) / args.fps:.0f} s)")


if __name__ == "__main__":
    main()
