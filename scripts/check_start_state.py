"""How far was the planner's start state from where the car really was when its first command acted? For car-path
runs (ROS sim dry runs or the car) with measured_states.npz and car_log.npz (same clock).

    python scripts/check_start_state.py results/dryrun/lag-off-bike-65ms results/dryrun/lag-on-bike-65ms --pose-lag 0.09

The true pose at time t is taken as the logged PF pose at t + --pose-lag (sim: the bridge's pose_lag plus about half a
PF period; car: about 0.075 s from scripts/check_car_lags.py), so PF noise remains in it. The command chosen from a
state observed at t acts at t + planning time (median of the run) + --actuation (0.19 s on the car).
"""

import argparse
from pathlib import Path

import numpy as np

LR = 0.17145


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--pose-lag", type=float, default=0.09)
    parser.add_argument("--actuation", type=float, default=0.19)
    parser.add_argument("--min-speed", type=float, default=0.8)
    args = parser.parse_args()
    for run in map(Path, args.runs):
        measured = np.load(run / "measured_states.npz", allow_pickle=True)["log"]
        log = np.load(run / "car_log.npz", allow_pickle=True)
        columns = list(log["columns"])
        rows = log["log"]
        planning = float(np.median(np.load(run / "control_timing.npz")["planning"]))
        clock = rows[:, 0]
        yaw = np.unwrap(rows[:, columns.index("yaw")])
        cog_x = rows[:, 1] + LR * np.cos(yaw)
        cog_y = rows[:, 2] + LR * np.sin(yaw)

        def truth(moment):
            later = moment + args.pose_lag
            return np.interp(later, clock, cog_x), np.interp(later, clock, cog_y), np.interp(later, clock, yaw)

        t, now_state, plan_state = measured[:, 0], measured[:, 1:8], measured[:, 8:15]
        acts = t + planning + args.actuation
        x_now, y_now, _ = truth(t)
        x_act, y_act, yaw_act = truth(acts)
        jumps = np.r_[False, np.hypot(np.diff(x_act), np.diff(y_act)) > 0.5]
        keep = (acts + args.pose_lag < clock[-1]) & (now_state[:, 3] > args.min_speed) & ~jumps
        now_error = np.hypot(now_state[:, 0] - x_now, now_state[:, 1] - y_now)[keep]
        start_error = np.hypot(plan_state[:, 0] - x_act, plan_state[:, 1] - y_act)[keep]
        heading = np.degrees(np.abs((plan_state[:, 4] - yaw_act + np.pi) % (2 * np.pi) - np.pi))[keep]
        print(f"{run.name}: planning {planning * 1000:.0f} ms, {keep.sum()} steps above {args.min_speed} m/s")
        print(f"  measured state vs true now:                  median {np.median(now_error) * 100:5.1f} cm, "
              f"p90 {np.percentile(now_error, 90) * 100:5.1f} cm")
        print(f"  planner start vs true when the command acts: median {np.median(start_error) * 100:5.1f} cm, "
              f"p90 {np.percentile(start_error, 90) * 100:5.1f} cm; heading median {np.median(heading):.1f} deg")


if __name__ == "__main__":
    main()
