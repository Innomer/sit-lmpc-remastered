"""Results table of the demo runs, from <run>/trajectories/index.jsonl.

python scripts/demo_table.py                      # every results/Spielberg/demo-none-* run
python scripts/demo_table.py demo-none-v11-net-s1 # chosen runs
Attempts 1..--warmup are warm-up laps, the rest are learned attempts. X marks an attempt that did not finish the lap.
The last-3 mean uses the last three learned attempts; if one of them is not a finished lap it is reported as n/a,
with the mean of the last three finished learned laps in brackets.
"""
import argparse
import json
import pathlib


def load(run):
    rows = [json.loads(line) for line in (run / "trajectories" / "index.jsonl").read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda r: r["attempt_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--root", default="results/Spielberg")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    root = pathlib.Path(args.root)
    runs = [root / r for r in args.runs] or sorted(p for p in root.glob("demo-none-*") if p.is_dir())
    print("| Run | Attempts | Warm-up mean (s) | Learned attempts (s, X = no lap) | Last 3 learned (s) | Best learned (s) | Crashes |")
    print("|---|---|---|---|---|---|---|")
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


if __name__ == "__main__":
    main()
