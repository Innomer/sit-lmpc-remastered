# Stage D: bicycle `laps` runs for the recordings, Spielberg, 10 m/s cap, seed 1

Written 2026-12-03 from `python scripts/demo_report.py --change-lap 8 <runs>`. Config
`configs/demo/bicycle-cap10-laps.yaml`, 25 attempts per run (5 warm-up + 20 learned), LiDAR bridge, lockstep, retry
mode, one run per scenario. `src/` as in `10359c10` (HEAD `e7c02acd` for the two no-change runs, `18a361c3` for the
other two). Warm-up laps in every run: 38.4, 38.3, 38.3, 38.2, 38.3 s (mean 38.30 s).

- `-none-s1-nobag`: first try of the no-change run. `ros2 bag record` did not start (`PYTHONPATH` in
  `scripts/run_demo_batch.sh` hid the ROS Python path, see `demo-final-bicycle-laps-none-s1-nobag.bag.log`), so this
  run has no bag. Its files were renamed from `demo-final-bicycle-laps-none-s1*` after it finished; paths inside its
  log still show the old name. Kept as the run without a recorder.
- The other three were recorded with `ros2 bag record -s mcap -a` into `results/Spielberg/<run>.bag/` (not in git:
  769, 635 and 535 MB).
- Scenarios: `spielberg-no-change`, `spielberg-grip-drop-lap8` (mu 1.05 → 0.7 on the whole track after 8 finished
  laps), `spielberg-patch-lap8` (mu 0.6 on s = 85–115 m after 8 finished laps).

| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) | Crashes (learned) | Stops |
|---|---|---|---|---|---|---|---|
| `demo-final-bicycle-laps-none-s1-nobag` | 37.8, 38.2, 37.0, 37.4, 37.3, 37.1, 37.0, 37.2, 37.2, 37.4, 37.2, 37.0, 37.4, 37.3, X, 37.1, 37.2, 37.2, 37.4, 37.2 | 37.27 | -1.03 | 37.0 | 10.16 | 1/20 | 0 |
| `demo-final-bicycle-laps-none-s1` | 37.8, 37.9, 37.2, 37.4, 37.5, 37.2, 37.2, 37.3, 37.3, 37.1, 37.1, 37.1, 37.2, 37.0, 36.9, 37.1, 37.4, 37.3, 37.1, 36.8 | 37.07 | -1.23 | 36.8 | 10.16 | 0/20 | 0 |
| `demo-final-bicycle-laps-gripdrop-s1` | 37.8, 37.9, 37.3, 38.3, 38.5, X, 38.3, 38.3, 38.4, 38.7, 38.5, X, X, X, X, 38.9, X, 39.0, X, 39.0 | 38.97 | +0.67 | 37.3 | 10.11 | 7/20 | 0 |
| `demo-final-bicycle-laps-patch-s1` | 37.8, 37.9, 37.3, 37.6, 37.7, X, X, 37.6, 37.7, 37.3, X, X, X, X, X, X, X, X, X, X | 37.53 | -0.77 | 37.3 | 10.11 | 12/20 | 0 |

- `demo-final-bicycle-laps-none-s1-nobag` crash: #20 collision after 120 steps at s = 112.0 m, e_y = -0.83 m, 5.68 m/s
- `demo-final-bicycle-laps-gripdrop-s1` crash: #11 collision after 248 steps at s = 222.4 m, e_y = -0.87 m, 8.29 m/s
- `demo-final-bicycle-laps-gripdrop-s1` crash: #17 collision after 42 steps at s = 39.2 m, e_y = +0.95 m, 3.72 m/s
- `demo-final-bicycle-laps-gripdrop-s1` crash: #18 collision after 128 steps at s = 115.6 m, e_y = +0.91 m, 7.61 m/s
- `demo-final-bicycle-laps-gripdrop-s1` crash: #19 collision after 129 steps at s = 114.3 m, e_y = +0.92 m, 7.93 m/s
- `demo-final-bicycle-laps-gripdrop-s1` crash: #20 collision after 125 steps at s = 115.0 m, e_y = +0.91 m, 7.76 m/s
- `demo-final-bicycle-laps-gripdrop-s1` crash: #22 collision after 42 steps at s = 38.2 m, e_y = +0.91 m, 2.62 m/s
- `demo-final-bicycle-laps-gripdrop-s1` crash: #24 collision after 44 steps at s = 40.4 m, e_y = +0.91 m, 8.59 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #11 collision after 127 steps at s = 115.3 m, e_y = +0.92 m, 7.48 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #12 collision after 127 steps at s = 115.0 m, e_y = +0.94 m, 7.59 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #16 collision after 124 steps at s = 112.6 m, e_y = +0.92 m, 6.54 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #17 collision after 123 steps at s = 113.4 m, e_y = +0.90 m, 1.88 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #18 collision after 125 steps at s = 113.3 m, e_y = +0.88 m, 2.20 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #19 collision after 124 steps at s = 114.6 m, e_y = +0.95 m, 2.73 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #20 collision after 124 steps at s = 113.6 m, e_y = +0.91 m, 7.01 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #21 collision after 123 steps at s = 113.3 m, e_y = +0.91 m, 7.23 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #22 collision after 123 steps at s = 113.3 m, e_y = +0.91 m, 1.83 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #23 collision after 121 steps at s = 113.4 m, e_y = +0.91 m, 7.64 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #24 collision after 120 steps at s = 112.9 m, e_y = +0.93 m, 1.62 m/s
- `demo-final-bicycle-laps-patch-s1` crash: #25 collision after 121 steps at s = 113.0 m, e_y = +0.93 m, 1.72 m/s

| Run | Learned laps before the change (s) | Mean (s) | Crashes | Laps after the change (s) | Mean (s) | Last 3 finished (s) | Crashes |
|---|---|---|---|---|---|---|---|
| `demo-final-bicycle-laps-none-s1-nobag` | 37.8, 38.2, 37.0 | 37.67 | 0/3 | 37.4, 37.3, 37.1, 37.0, 37.2, 37.2, 37.4, 37.2, 37.0, 37.4, 37.3, X, 37.1, 37.2, 37.2, 37.4, 37.2 | 37.23 | 37.27 | 1/17 |
| `demo-final-bicycle-laps-none-s1` | 37.8, 37.9, 37.2 | 37.63 | 0/3 | 37.4, 37.5, 37.2, 37.2, 37.3, 37.3, 37.1, 37.1, 37.1, 37.2, 37.0, 36.9, 37.1, 37.4, 37.3, 37.1, 36.8 | 37.18 | 37.07 | 0/17 |
| `demo-final-bicycle-laps-gripdrop-s1` | 37.8, 37.9, 37.3 | 37.67 | 0/3 | 38.3, 38.5, X, 38.3, 38.3, 38.4, 38.7, 38.5, X, X, X, X, 38.9, X, 39.0, X, 39.0 | 38.59 | 38.97 | 7/17 |
| `demo-final-bicycle-laps-patch-s1` | 37.8, 37.9, 37.3 | 37.67 | 0/3 | 37.6, 37.7, X, X, 37.6, 37.7, 37.3, X, X, X, X, X, X, X, X, X, X | 37.58 | 37.53 | 12/17 |

"Before the change" = learned attempts 6–8, "after" = attempts 9–25, in all four rows (for the no-change runs the
split is only there for comparison). "Last 3 finished" in the first table is over the whole run.

## Was the change applied?

| Run | `<run>.conditions.jsonl` | `<run>.bridge.log` | Attempt 8 → attempt 9 |
|---|---|---|---|
| `…-gripdrop-s1` | one event, `lap: 8`, `condition: {mu: 0.7}`, time 1796284434.528 | `vehicle condition set to {'mu': 0.7, 'mass_ratio': 1.0}` at 1796284434.533 | 37.3 s → 38.3 s |
| `…-patch-s1` | one event, `lap: 8`, `patches: [{s_start: 85.0, s_end: 115.0, mu: 0.6}]`, time 1796285313.501 | `60 friction zones set` at 1796285313.508 | 37.3 s → 37.6 s |
| `…-none-s1` | no file (scheduler log: `0 events by lap`) | – | 37.2 s → 37.4 s |

The condition was not read back from the simulator state itself; the check is the scheduler record, the bridge log
line and the lap times.

## What the runs show

- No change, with recorder: 20 learned laps, no crash, last 3 laps 37.07 s.
- No change, without recorder: 1 collision in 20 learned attempts (#20, s = 112.0 m, 5.68 m/s), last 3 laps 37.27 s.
  This is the first collision of a bicycle `laps` run in this series (0 in the 3 × 10 learned attempts of
  `demo-none-bicycle-laps-s1..3` and the 10 of `-s1-newcode`).
- Grip drop: after the change 10 laps finished of 17 attempts, 7 collisions. Finished laps after the change are
  38.3–39.0 s (mean 38.59 s), slower than the warm-up (38.30 s); before the change 37.67 s.
  Collisions: one at s = 222.4 m (#11), three at s = 114–116 m (#18, #19, #20), three at s = 38–40 m (#17, #22, #24).
  Six of the seven are on the positive e_y side.
- Patch: after the change 5 laps finished of 17 attempts, 12 collisions, all at s = 112.6–115.3 m (the end of the
  patch, s = 85–115 m), all on the positive e_y side. The last 10 attempts (#16–#25) all crash there; the last
  finished lap is attempt 15. The 5 finished laps after the change are 37.3–37.7 s.
- The same seed gives the same laps 6–8 in the grip-drop and patch runs (37.8, 37.9, 37.3 s) and in the recorded
  no-change run 37.8, 37.9, 37.2 s; the run without recorder differs (37.8, 38.2, 37.0 s).

## Recorder on or off

| | Without recorder (`-nobag`) | With recorder (`-none-s1`) |
|---|---|---|
| Wall time of the run (s) | 666 (one attempt cut short by the crash) | 772 |
| Planning time, learned steps, p50 / p95 (ms) | 46.6 / 60.3 | 46.3 / 58.3 |
| Last 3 finished laps (s) | 37.27 | 37.07 |
| Mean of finished learned laps (s) | 37.29 | 37.25 |
| Crashes | 1/20 | 0/20 |

One run each, so the difference in laps and crashes cannot be told apart from run-to-run variation (the 15-attempt
runs `demo-none-bicycle-laps-s1` and `-s1-newcode`, both without recorder, also differ lap for lap).

## Chart videos

`scripts/render_run_video.py <run> --speedup 2 --max-speed 10`, libx264, whole run including warm-up and crashes.

| File (`results/Spielberg/`) | Duration | Size |
|---|---|---|
| `demo-final-bicycle-laps-none-s1.mp4` | 469.5 s (7 min 49 s) | 2.6 MB |
| `demo-final-bicycle-laps-gripdrop-s1.mp4` | 384.4 s (6 min 24 s) | 2.1 MB |
| `demo-final-bicycle-laps-patch-s1.mp4` | 321.6 s (5 min 22 s) | 1.8 MB |
| `demo-final-bicycle-laps-none-s1-nobag.mp4` | 457.3 s (7 min 37 s) | 2.5 MB |

The videos were rendered and their duration read with `ffprobe`; nobody has watched them yet.
