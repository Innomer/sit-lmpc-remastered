"""Picture of a run's learned attempts: on the map, sideways offset along the lap, and steering along the lap, with
the warm-up laps in grey for reference.

    python scripts/plot_learned_attempts.py results/dryrun/long-bike-65ms --title "bicycle, 65 ms" --steering-limit 0.24
    python scripts/plot_learned_attempts.py results/car/<run> --first 23 --out results/car/<run>/learned_attempts.png

Finished laps are drawn in blue, failed attempts in orange with an x where they ended. The map, centre line and walls
come from the run's map/ folder (or its newest checkpoint's).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAP = "#257de0"
FAIL = "#f47230"
WARM = "#9a9a9a"
INK = "#1f1f1f"
MUTED = "#6b6b6b"


def broken(frenet, column):
    s = frenet[:, 0].astype(float).copy()
    y = frenet[:, column].astype(float).copy()
    jumps = np.flatnonzero(np.abs(np.diff(s)) > 5.0) + 1
    return np.insert(s, jumps, np.nan), np.insert(y, jumps, np.nan)


def map_folder(run):
    if (run / "map").is_dir() and list((run / "map").glob("*_map.yaml")):
        return run / "map"
    checkpoints = sorted((run / "checkpoints").glob("trial-*"))
    for checkpoint in reversed(checkpoints):
        if list((checkpoint / "map").glob("*_map.yaml")):
            return checkpoint / "map"
    raise SystemExit(f"no map folder in {run}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--first", type=int, default=None, help="first attempt id to draw (default: first learned one)")
    parser.add_argument("--last", type=int, default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--steering-limit", type=float, default=None)
    parser.add_argument("--half-width", type=float, default=None, help="out-of-bounds line (default: from the run's config)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run = Path(args.run)
    config = yaml.safe_load((run / "config.yaml").read_text())
    half_width = args.half_width or float(config["planner"]["half_width"])
    steering_limit = args.steering_limit or config["simulation"].get("steering_limit")
    folder = map_folder(run)
    spec_path = sorted(folder.glob("*_map.yaml"))[0]
    spec = yaml.safe_load(spec_path.read_text())
    image = plt.imread(folder / spec["image"])
    resolution, origin = spec["resolution"], spec["origin"]
    extent = [origin[0], origin[0] + image.shape[1] * resolution, origin[1], origin[1] + image.shape[0] * resolution]
    centre = np.loadtxt(sorted(folder.glob("*_centerline.csv"))[0], delimiter=",", comments="#")
    s_centre = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(centre[:, 0]), np.diff(centre[:, 1])))))
    length = s_centre[-1]

    rows = [json.loads(line) for line in open(run / "trajectories" / "index.jsonl")]
    warm, learned = [], []
    for row in rows:
        data = np.load(run / "trajectories" / row["file"], allow_pickle=True)
        attempt = {"id": row["attempt_id"], "outcome": row["outcome"], "cartesian": np.asarray(data["cartesian"]),
                   "frenet": np.asarray(data["frenet"])}
        is_learned = np.any(np.asarray(data["controllers"]) == "lmppi")
        if not is_learned and row["outcome"] == "success":
            warm.append(attempt)
        elif is_learned:
            learned.append(attempt)
    if args.first is not None:
        learned = [a for a in learned if a["id"] >= args.first]
    if args.last is not None:
        learned = [a for a in learned if a["id"] <= args.last]
    laps = sum(a["outcome"] == "success" for a in learned)

    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.3, wspace=0.25)
    ax = fig.add_subplot(grid[:, 0])
    ax.imshow(image, cmap="gray", extent=extent, origin="upper")
    ax.plot(centre[:, 0], centre[:, 1], "--", color=MUTED, lw=0.8, label="centre line")
    for k, attempt in enumerate(warm):
        c = attempt["cartesian"]
        ax.plot(c[:, 0], c[:, 1], color=WARM, lw=1, alpha=0.8, label="warm-up laps" if k == 0 else None)
    shown = {"success": False, "fail": False}
    for attempt in learned:
        c = attempt["cartesian"]
        if attempt["outcome"] == "success":
            ax.plot(c[:, 0], c[:, 1], color=LAP, lw=0.9, alpha=0.55, label=None if shown["success"] else "finished learned laps")
            shown["success"] = True
        else:
            ax.plot(c[:, 0], c[:, 1], color=FAIL, lw=1.2, alpha=0.8, label=None if shown["fail"] else "failed attempts")
            ax.plot(c[-1, 0], c[-1, 1], "x", color=FAIL, ms=10, mew=2.5)
            shown["fail"] = True
    ax.plot(centre[0, 0], centre[0, 1], "o", color="#008a17", ms=10, label="start line")
    pad = 1.5
    ax.set_xlim(centre[:, 0].min() - pad, centre[:, 0].max() + pad)
    ax.set_ylim(centre[:, 1].min() - pad, centre[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    title = args.title or run.name
    fig.suptitle(f"{title}: {len(learned)} learned attempts, {laps} finished (x = where a failed attempt ended)",
                 fontsize=13, color=INK, x=0.07, ha="left", y=0.95)

    bx = fig.add_subplot(grid[0, 1])
    cx = fig.add_subplot(grid[1, 1], sharex=bx)
    for attempt in warm:
        f = attempt["frenet"]
        bx.plot(*broken(f, 1), color=WARM, lw=0.8, alpha=0.8)
        cx.plot(*broken(f, 2), color=WARM, lw=0.8, alpha=0.8)
    for attempt in learned:
        f = attempt["frenet"]
        color = LAP if attempt["outcome"] == "success" else FAIL
        bx.plot(*broken(f, 1), color=color, lw=0.8, alpha=0.5 if color == LAP else 0.8)
        cx.plot(*broken(f, 2), color=color, lw=0.8, alpha=0.5 if color == LAP else 0.8)
        if color == FAIL:
            bx.plot(f[-1, 0], f[-1, 1], "x", color=FAIL, ms=8, mew=2)
    right = np.where(centre[:, 2] > 0, centre[:, 2], np.nan)
    left = np.where(centre[:, 3] > 0, centre[:, 3], np.nan)
    bx.plot(s_centre, -right, color=INK, lw=1.2, label="walls (track file)")
    bx.plot(s_centre, left, color=INK, lw=1.2)
    bx.axhline(half_width, color="#d03b3b", ls="--", lw=1, label=f"out-of-bounds line ({half_width:.2f} m)")
    bx.axhline(-half_width, color="#d03b3b", ls="--", lw=1)
    bx.set_ylim(-1.1, 1.1)
    bx.set_ylabel("sideways offset ey [m], negative = right", color=INK)
    bx.legend(loc="upper right", fontsize=8)
    bx.set_title("Sideways position along the lap", fontsize=11, color=INK, loc="left")
    if steering_limit:
        cx.axhline(steering_limit, color="#d03b3b", ls="--", lw=1, label=f"steering limit {steering_limit:.2f} rad")
        cx.axhline(-steering_limit, color="#d03b3b", ls="--", lw=1)
        cx.legend(loc="upper right", fontsize=8)
    cx.set_ylabel("steering angle [rad], + = left", color=INK)
    cx.set_xlabel("distance along the lap s [m]", color=INK)
    cx.set_title("Steering along the lap", fontsize=11, color=INK, loc="left")
    cx.set_xlim(0, length)
    for axis in (bx, cx):
        axis.grid(True, color="#e6e6e6", lw=0.8)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        axis.tick_params(colors=MUTED, labelsize=9)
    out = Path(args.out) if args.out else run / "learned_attempts.png"
    fig.savefig(out, dpi=110, bbox_inches="tight", facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
