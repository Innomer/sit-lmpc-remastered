"""Per-run details of the demo runs: lap times, crashes with position and speed, stops, top speed.

python scripts/demo_report.py demo-none-v11-laps-s1 demo-none-v11-laps-base-s1
python scripts/demo_report.py --change-lap 8 demo-final-bicycle-laps-gripdrop-s1   # laps before / after the change

Read from <run>/trajectories (index.jsonl and the attempt files; frenet[:, 0] = s, cartesian[:, 3] = speed).
Attempts 1..--warmup are warm-up laps. "Stop" = a learned attempt whose speed drops under --stop-speed after its first
20 steps; the position of the lowest speed is given. Crash = an attempt that did not finish the lap.
With --change-lap N the learned attempts are split at the N-th finished lap of the run, as the condition scheduler
counts them (crashed attempts do not count).
"""
import argparse
import json
import pathlib

import numpy as np


def describe(run, warmup, stop_speed, change_lap):
    rows = sorted((json.loads(line) for line in (run / "trajectories" / "index.jsonl").read_text().splitlines()
                   if line.strip()), key=lambda r: r["attempt_id"])
    out = {"name": run.name, "attempts": len(rows), "warm": [], "laps": [], "crashes": [], "stops": [],
           "top_speed": 0.0, "steps": 0, "before": [], "after": [], "crashes_before": 0, "crashes_after": 0}
    finished = 0
    for row in rows:
        ok = row["outcome"] == "success"
        learned = row["attempt_id"] > warmup
        after = change_lap is not None and finished >= change_lap
        with np.load(run / "trajectories" / row["file"], allow_pickle=True) as data:
            s, e_y, speed = data["frenet"][:, 0], data["frenet"][:, 1], np.abs(data["cartesian"][:, 3])
        if not learned:
            if ok:
                out["warm"].append(row["duration"])
        else:
            out["laps"].append(f"{row['duration']:.1f}" if ok else "X")
            out["top_speed"] = max(out["top_speed"], float(speed.max()))
            out["steps"] += row["steps"]
            (out["after"] if after else out["before"]).append(row["duration"] if ok else None)
            if not ok:
                out["crashes_after" if after else "crashes_before"] += 1
        if not ok:
            out["crashes"].append(f"#{row['attempt_id']} {row['termination_reason']} after {row['steps']} steps at "
                                  f"s = {s[-1]:.1f} m, e_y = {e_y[-1]:+.2f} m, {speed[-1]:.2f} m/s")
        elif learned and len(speed) > 20 and speed[20:].min() < stop_speed:
            i = 20 + int(speed[20:].argmin())
            out["stops"].append(f"#{row['attempt_id']} ({row['duration']:.1f} s lap) {speed[i]:.2f} m/s at s = {s[i]:.1f} m, "
                                f"{int((speed[20:] < stop_speed).sum())} steps under {stop_speed:g} m/s")
        finished += ok
    done = [float(v) for v in out["laps"] if v != "X"]
    out["last3"] = sum(done[-3:]) / 3 if len(done) >= 3 else None
    out["best"] = min(done) if done else None
    out["warm_mean"] = sum(out["warm"]) / len(out["warm"]) if out["warm"] else None
    return out


def mean(values):
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.2f}" if values else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--root", default="results/Spielberg")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--stop-speed", type=float, default=3.0)
    parser.add_argument("--change-lap", type=int, default=None)
    args = parser.parse_args()
    runs = [describe(pathlib.Path(args.root) / name, args.warmup, args.stop_speed, args.change_lap) for name in args.runs]
    print("| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) "
          "| Crashes (learned) | Stops |")
    print("|---|---|---|---|---|---|---|---|")
    for r in runs:
        crashes = sum(v == "X" for v in r["laps"])
        last3 = f"{r['last3']:.2f}" if r["last3"] is not None else "n/a"
        delta = f"{r['last3'] - r['warm_mean']:+.2f}" if r["last3"] is not None and r["warm_mean"] else "n/a"
        best = f"{r['best']:.1f}" if r["best"] is not None else "n/a"
        print(f"| `{r['name']}` | {', '.join(r['laps'])} | {last3} | {delta} | {best} | {r['top_speed']:.2f} "
              f"| {crashes}/{len(r['laps'])} | {len(r['stops'])} |")
    print()
    for r in runs:
        for line in r["crashes"]:
            print(f"- `{r['name']}` crash: {line}")
        for line in r["stops"]:
            print(f"- `{r['name']}` stop: {line}")
    if args.change_lap is not None:
        print()
        print(f"| Run | Learned laps before the change (s) | Mean (s) | Crashes | Laps after the change (s) | Mean (s) "
              f"| Last 3 finished (s) | Crashes |")
        print("|---|---|---|---|---|---|---|---|")
        show = lambda values: ", ".join("X" if v is None else f"{v:.1f}" for v in values)
        for r in runs:
            after = [v for v in r["after"] if v is not None]
            last3 = f"{sum(after[-3:]) / 3:.2f}" if len(after) >= 3 else "n/a"
            print(f"| `{r['name']}` | {show(r['before'])} | {mean(r['before'])} | {r['crashes_before']}/{len(r['before'])} "
                  f"| {show(r['after'])} | {mean(r['after'])} | {last3} | {r['crashes_after']}/{len(r['after'])} |")


if __name__ == "__main__":
    main()
