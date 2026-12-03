# Demo runs on Spielberg (10 m/s cap): observations

Written 2026-12-02. Observations only: no planner code was changed, and no cause below was confirmed in the code.

## Setup

- Branch `irl-v11-speed-value-function` at `431c5c38`, WSL2 Ubuntu 24.04, RTX 2060 (6 GB), Python 3.12 venv,
  f1tenth_gym `dev-jax` at `ec3b1a4`, f1tenth_gym_ros `1fef653` + `patches/f1tenth_gym_ros-sit-lmpc.patch`.
- Spielberg, no change (`configs/scenarios/spielberg-no-change.yaml`), LiDAR bridge
  (`configs/ros-bridge-lockstep-sensors-lidar.yaml`), lockstep, retry mode.
- 15 attempts per run (5 warm-up + 10 learned), seeds 1–3, one run per config and seed: 12 runs.
- Configs in `configs/demo/`, all with `final_pick: value`, `safety_speed_cap: 10.0`, `plan_log: true`:
  - `net`: nothing else.
  - `laps`: plus `value_source: stored_laps_plus_network` and `wall_limit_margin: 0.05`.
- Run names: `demo-none-<bicycle|v11>-<net|laps>-s<seed>`. Lap times and the 3-seed summary:
  `results/Spielberg/demo-table.md` (`python scripts/demo_table.py --summary`).
- Positions (s, e_y) and speeds below are read from `trajectories/<outcome>/attempt-*.npz` (`frenet`, `cartesian`).
  Planning times are from `control_timing.npz`.

Warm-up laps are the same in all 12 runs: 38.4, 38.3, 38.3, 38.2, 38.3 s.

## 1. Stops and near-stops at s ≈ 105–111 m (`net` configs only)

Same place as the boxed-in stop of README entries 41–42 (s ≈ 107 m). Seen with both motion models, only in `net`
runs; none of the six `laps` runs has an attempt that drops under 3 m/s after the start.

| Run | Attempt | Outcome | What happened |
|---|---|---|---|
| `demo-none-v11-net-s1` | 14 | lap, 47.9 s | lowest speed 0.44 m/s at s = 105.7 m; 78 steps under 3 m/s; under 5 m/s from s = 104.6 to 110.9 m; no contact |
| `demo-none-v11-net-s2` | 14 | lap, 47.2 s | lowest speed 0.42 m/s at s = 106.7 m; 72 steps under 3 m/s |
| `demo-none-v11-net-s2` | 12 | lap, 41.0 s | lowest speed 2.60 m/s at s = 106.5 m; 4 steps under 3 m/s |
| `demo-none-bicycle-net-s2` | 12 | failure, `stopped`, 128 steps | car at rest at s = 106.9 m, e_y = 0.81 m (0.09 m/s) |
| `demo-none-bicycle-net-s2` | 14 | failure, `stopped`, 133 steps | car at rest at s = 107.0 m, e_y = 0.81 m (0.04 m/s) |

The two `stopped` attempts are counted as not finished in the table; they are not collisions.

## 2. Collisions in the v11 `laps` runs (5 of 30 learned attempts)

| Run | Attempt | Steps | Where | Speed at the end |
|---|---|---|---|---|
| `demo-none-v11-laps-s1` | 6 | 124 | s = 112.0 m, e_y = −0.86 m | 7.78 m/s |
| `demo-none-v11-laps-s1` | 7 | 39 | s = 36.3 m, e_y = −0.73 m | 8.53 m/s |
| `demo-none-v11-laps-s2` | 11 | 199 | s = 175.7 m, e_y = −0.74 m | 7.71 m/s |
| `demo-none-v11-laps-s2` | 12 | 38 | s = 35.6 m, e_y = −0.80 m | 8.33 m/s |
| `demo-none-v11-laps-s3` | 6 | 123 | s = 109.4 m, e_y = −0.52 m | 6.47 m/s |

- Every seed has at least one collision. In seeds 1 and 3 the first learned attempt (6) crashes, at s ≈ 109–112 m,
  the stretch of section 1.
- Both attempts that follow a crash directly (s1 attempt 7, s2 attempt 12) crash again after 38–39 steps at
  s ≈ 36 m. After those, all remaining attempts of each run finish.
- All five end on the same side (negative e_y).
- No collisions in the six bicycle runs or the three v11 `net` runs.

## 3. Long planning steps: step 0 of attempts 6 and 11

In every one of the 12 runs the only planning steps over 500 ms after the run start are step 0 of attempt 6 and step 0
of attempt 11 (ms):

| Run | Attempt 6, step 0 | Attempt 11, step 0 | Start of the run (attempt 1) |
|---|---|---|---|
| `demo-none-bicycle-net-s1` | 3100 | 3970 | – |
| `demo-none-bicycle-net-s2` | 3022 | 4167 | step 0: 507 |
| `demo-none-bicycle-net-s3` | 3146 | 4001 | – |
| `demo-none-bicycle-laps-s1` | 5594 | 4237 | – |
| `demo-none-bicycle-laps-s2` | 3336 | 4154 | – |
| `demo-none-bicycle-laps-s3` | 3124 | 4063 | – |
| `demo-none-v11-net-s1` | 9322 | 4445 | step 0: 1334, step 1: 1007 |
| `demo-none-v11-net-s2` | 3640 | 5044 | step 0: 707 |
| `demo-none-v11-net-s3` | 3439 | 4281 | step 0: 633 |
| `demo-none-v11-laps-s1` | 4612 | 4246 | step 0: 655 |
| `demo-none-v11-laps-s2` | 3619 | 4223 | step 0: 639 |
| `demo-none-v11-laps-s3` | 3713 | 4116 | step 0: 614 |

- Attempt 6, step 0 is the first step of the learned planner (log line `[learned_controller_started] step=1915`).
  In the 6-attempt smoke run of the same bicycle `net` config it took 11.0 s.
- Attempt 11, step 0 comes right after `[checkpoint_saved] file=checkpoints/trial-000010` in the log. Checkpoints are
  written at trials 0, 10 and 15 only. The first steps of attempts 7–10 and 12–15 also follow a value training and do
  not show this, so the long step goes with the trial-10 checkpoint, not with the training after every lap.
- In lockstep the simulator waits, so lap times are not affected. With a 100 ms control period on the car both steps
  would matter.

Other planning times, learned steps without the first 5 of the run's learned phase:

| Config | p50 (ms) | p95 (ms) | Steps of 100–500 ms per run |
|---|---|---|---|
| bicycle `net` | 46.2–47.1 | 60.9–62.3 | 10–17 of 3,362–3,855 |
| bicycle `laps` | 49.9–50.9 | 65.7–66.2 | 17–19 of 3,714–3,736 |
| v11 `net` | 70.3–71.1 | 86.6–89.2 | 35–56 of 3,999–4,088 |
| v11 `laps` | 71.1–73.4 | 87.6–91.7 | 43–53 of 3,234–3,580 |

In seed 1 most of the 100–500 ms steps fall in the first 80 steps of an attempt; this was not looked at further.

## Not checked

- Why the car stops at s ≈ 107 m with `net` and not with `laps`.
- Why the v11 `laps` runs hit the wall; whether `wall_limit_margin` or `value_source` is involved (they were only
  run together).
- What the 3–5 s at attempt 11, step 0 is spent on.
- Whether the 10 m/s cap is what stops the bicycle `laps` laps improving after about lap 8 (37.0–37.5 s from then on).
