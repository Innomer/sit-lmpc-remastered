"""Results table of the demo runs, from <run>/trajectories/index.jsonl.

python scripts/demo_table.py                      # every results/Spielberg/demo-none-* run
python scripts/demo_table.py demo-none-v11-net-s1 # chosen runs
Attempts 1..--warmup are warm-up laps, the rest are learned attempts. X marks an attempt that did not finish the lap.
The last-3 mean uses the last three learned attempts; if one of them is not a finished lap it is reported as n/a,
with the mean of the last three finished learned laps in brackets.
--summary adds one row per config (run name without the -s<seed> suffix): mean and sample std over the seeds of each
seed's last-3 mean (last three finished learned laps, so a seed with a crash there still counts) and best lap.
"""
import argparse
import json
import pathlib
import re
import statistics


def load(run):
    rows = [json.loads(line) for line in (run / "trajectories" / "index.jsonl").read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda r: r["attempt_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--root", default="results/Spielberg")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    root = pathlib.Path(args.root)
    runs = [root / r for r in args.runs] or sorted(p for p in root.glob("demo-none-*") if p.is_dir())
    print("| Run | Attempts | Warm-up mean (s) | Learned attempts (s, X = no lap) | Last 3 learned (s) | Best learned (s) | Crashes |")
    print("|---|---|---|---|---|---|---|")
    groups = {}
    for run in runs:
        index = run / "trajectories" / "index.jsonl"
        if not index.exists():
            print(f"| `{run.name}` | no index.jsonl | | | | | |")
            continue
        rows = load(run)
        ok = lambda r: r["outcome"] == "success"
        warm = [r for r in rows if r["attempt_id"] <= args.warmup]
        learned = [r for r in rows if r["attempt_id"] > args.warmup]
        warm_ok = [r["duration"] for r in warm if ok(r)]
        warm_mean = f"{sum(warm_ok) / len(warm_ok):.2f}" if warm_ok else "n/a"
        if len(warm_ok) != len(warm):
            warm_mean += f" ({len(warm) - len(warm_ok)} warm-up X)"
        laps = ", ".join(f"{r['duration']:.1f}" if ok(r) else "X" for r in learned)
        done = [r["duration"] for r in learned if ok(r)]
        last = learned[-3:]
        if len(last) == 3 and all(ok(r) for r in last):
            last3 = f"{sum(r['duration'] for r in last) / 3:.2f}"
        elif len(done) >= 3:
            last3 = f"n/a ({sum(done[-3:]) / 3:.2f} over last 3 finished)"
        else:
            last3 = "n/a"
        best = f"{min(done):.1f}" if done else "n/a"
        crashes = sum(not ok(r) for r in rows)
        reasons = sorted({r["termination_reason"] for r in rows if not ok(r)})
        crash = f"{crashes}/{len(rows)}" + (f" ({', '.join(reasons)})" if reasons else "")
        print(f"| `{run.name}` | {len(rows)} | {warm_mean} | {laps} | {last3} | {best} | {crash} |")
        groups.setdefault(re.sub(r"-s\d+$", "", run.name), []).append({
            "seed": run.name.rsplit("-s", 1)[-1], "warm": warm_ok, "done": done, "crashes": sum(not ok(r) for r in learned),
            "learned": len(learned), "faster": sum(d < sum(warm_ok) / len(warm_ok) for d in done) if warm_ok else 0})
    if not args.summary:
        return
    spread = lambda values: (f"{statistics.mean(values):.2f} ± {statistics.stdev(values):.2f}" if len(values) > 1
                             else f"{values[0]:.2f}" if values else "n/a")
    print()
    print("| Config | Seeds | Warm-up mean (s) | Last 3 finished learned laps, per seed (s) | Mean ± std over seeds (s) "
          "| Minus warm-up (s) | Best lap, mean ± std (s) | Learned crashes per seed | Learned laps faster than warm-up mean |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, seeds in groups.items():
        warm = [d for s in seeds for d in s["warm"]]
        warm_mean = sum(warm) / len(warm)
        last3 = [sum(s["done"][-3:]) / 3 for s in seeds if len(s["done"]) >= 3]
        best = [min(s["done"]) for s in seeds if s["done"]]
        crashes = ", ".join(str(s["crashes"]) for s in seeds)
        total = sum(s["crashes"] for s in seeds)
        attempts = sum(s["learned"] for s in seeds)
        faster = sum(s["faster"] for s in seeds)
        finished = sum(len(s["done"]) for s in seeds)
        print(f"| `{name}` | {', '.join(s['seed'] for s in seeds)} | {warm_mean:.2f} | {', '.join(f'{v:.2f}' for v in last3)} "
              f"| {spread(last3)} | {statistics.mean(last3) - warm_mean:+.2f} | {spread(best)} "
              f"| {crashes} ({total}/{attempts}) | {faster}/{finished} |")


if __name__ == "__main__":
    main()
