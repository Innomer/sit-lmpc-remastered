"""Compare the learned attempts of several runs (e.g. bicycle vs v11) in one figure and print a summary table.

    python scripts/compare_learned_runs.py results/dryrun/long-bike-65ms results/dryrun/long-v11-75ms \
        --labels "bicycle, 65 ms" "v11, 75 ms" --attempts 30 --out results/dryrun/long-comparison.png

Per run, the first --attempts learned attempts (those driven by LMPPI): lap time of each finished lap (failures on a strip
below), finished laps so far, and the median steering-speed command per attempt.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ("#257de0", "#f47230")
MARKERS = ("o", "s")
INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
TIMESTEP = 0.1


def learned_attempts(run, limit):
    rows = [json.loads(line) for line in open(run / "trajectories" / "index.jsonl")]
    out = []
    for row in rows:
        data = np.load(run / "trajectories" / row["file"], allow_pickle=True)
        if not np.any(np.asarray(data["controllers"]) == "lmppi"):
            continue
        controls = np.asarray(data["controls"])
        frenet = np.asarray(data["frenet"])
        out.append({"id": row["attempt_id"], "outcome": row["outcome"],
                    "reason": row.get("termination_reason", ""), "steps": len(controls),
                    "lap_time": len(controls) * TIMESTEP if row["outcome"] == "success" else None,
                    "steer_rate": float(np.median(np.abs(controls[:, 0]))) if len(controls) else np.nan,
                    "near_lock": float(np.mean(np.abs(frenet[:, 2]) > 0.22)) if len(frenet) else np.nan,
                    "speed": float(np.mean(frenet[:, 3])) if len(frenet) else np.nan})
        if len(out) == limit:
            break
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--attempts", type=int, default=30)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = args.labels or [Path(run).name for run in args.runs]
    data = [learned_attempts(Path(run), args.attempts) for run in args.runs]

    print(f"{'run':24s} {'attempts':>8s} {'laps':>5s} {'rate':>6s} {'lap time median / best':>24s} "
          f"{'last 10: laps':>14s} {'steer-rate cmd':>15s} {'near lock':>10s}  failures")
    for label, attempts in zip(labels, data):
        laps = [a["lap_time"] for a in attempts if a["lap_time"] is not None]
        last = attempts[-10:]
        reasons = {}
        for a in attempts:
            if a["outcome"] != "success":
                reasons[a["reason"]] = reasons.get(a["reason"], 0) + 1
        print(f"{label:24s} {len(attempts):8d} {len(laps):5d} {len(laps) / max(len(attempts), 1):6.0%} "
              f"{(np.median(laps) if laps else np.nan):11.1f} / {(min(laps) if laps else np.nan):5.1f} s "
              f"{sum(a['outcome'] == 'success' for a in last):9d} of {len(last):2d} "
              f"{np.nanmedian([a['steer_rate'] for a in attempts]):15.2f} "
              f"{np.nanmean([a['near_lock'] for a in attempts]):10.0%}  {reasons}")

    fig, axes = plt.subplots(3, 1, figsize=(10, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 2], "hspace": 0.28})
    for k, (label, attempts) in enumerate(zip(labels, data)):
        color, marker = SERIES[k % 2], MARKERS[k % 2]
        x = np.arange(1, len(attempts) + 1)
        lap_x = [i for i, a in zip(x, attempts) if a["lap_time"] is not None]
        lap_y = [a["lap_time"] for a in attempts if a["lap_time"] is not None]
        fail_x = [i for i, a in zip(x, attempts) if a["lap_time"] is None]
        ax = axes[0]
        ax.plot(lap_x, lap_y, marker, color=color, ms=8, mec="white", mew=1.5, ls="none", label=label)
        if lap_x:
            ax.annotate(label, (lap_x[-1], lap_y[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=9, color=INK)
        strip = 0.04 + 0.05 * k
        ax.scatter(fail_x, [strip] * len(fail_x), marker="x", color=color, s=55, linewidths=2,
                   transform=ax.get_xaxis_transform(), clip_on=False)
        axes[1].step(x, np.cumsum([a["outcome"] == "success" for a in attempts]), where="mid", color=color, lw=2)
        axes[1].plot(x, np.cumsum([a["outcome"] == "success" for a in attempts]), marker, color=color, ms=5,
                     mec="white", mew=1, ls="none")
        axes[2].plot(x, [a["steer_rate"] for a in attempts], "-", color=color, lw=2)
        axes[2].plot(x, [a["steer_rate"] for a in attempts], marker, color=color, ms=6, mec="white", mew=1,
                     ls="none")
    axes[0].set_ylabel("lap time [s]", color=INK)
    axes[0].set_title("Finished learned laps (x along the bottom: failed attempts)", fontsize=11, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_ylabel("finished laps so far", color=INK)
    axes[1].plot([0, args.attempts], [0, args.attempts], ":", color=MUTED, lw=1)
    axes[1].annotate("every attempt a lap", (args.attempts * 0.3, args.attempts * 0.3), xytext=(-12, 8),
                     textcoords="offset points", fontsize=8, color=MUTED, ha="right")
    axes[2].set_ylabel("steering-speed command\n(median |u|, normalised)", color=INK)
    axes[2].set_xlabel("learned attempt", color=INK)
    for ax in axes:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
    axes[2].set_xlim(0.5, args.attempts + 0.5)
    fig.savefig(args.out, dpi=130, bbox_inches="tight", facecolor="white")
    print("saved", args.out)


if __name__ == "__main__":
    main()
