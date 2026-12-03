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

---

# Overnight runs, 2026-12-03 (stages A–D)

Observations only; no file under `src/sit_lmpc/`, `configs/levine/` or `configs/car/` was changed, and no planner
behaviour was fixed. All runs: Spielberg, LiDAR bridge, lockstep, retry mode, `PYTHONPATH=$PWD/src`, 5 warm-up laps
(38.4, 38.3, 38.3, 38.2, 38.3 s, mean 38.30 s in every run). One run per config and seed. Full tables with every
crash position: `results/Spielberg/demo-lowspeed-table.md` (stage A), `demo-stage-bc-table.md` (B, C),
`demo-stage-d-table.md` (D). Scripts: `scripts/run_demo_batch.sh` with the lists in `configs/demo/batches/`,
`scripts/demo_report.py`.

Code: the 12 runs of the first part ran on `431c5c38`. Everything below ran with `src/` as in `10359c10`; the HEAD
at run time (given per stage) differs from it only in `configs/demo/`, `scripts/`, `docs/` and `results/`. Three
newer commits on `origin/irl-v11-speed-value-function` (up to `44e8211e` at the last fetch) were not pulled.

"s 105–112" and "s ≈ 36" below mean: a crash or a speed under 3 m/s at s = 105–112 m, and a crash at s = 35–37 m.

## Stage A: v11 with `rssm_low_speed: [3.0, 4.0]` (HEAD `cec5a592`, 15 attempts)

| Run | Learned attempts (s) | Last 3 | Crashes | s 105–112 | s ≈ 36 |
|---|---|---|---|---|---|
| `demo-none-bicycle-laps-s1-newcode` (control) | 37.7, 38.1, 37.1, 37.0, 37.3, 37.2, 37.2, 37.5, 37.2, 37.2 | 37.30 | 0/10 | no | no |
| `demo-none-v11-net-ls-s1..3` | see table file | 40.92 ± 2.52 | 1/30 (s3 #11, s = 106.3 m, 1.90 m/s) | yes: that crash; near-stops s1 #14 (51.0 s lap), s2 #13 | no |
| `demo-none-v11-laps-ls-s1..3` | see table file | 38.30 ± 0.19 | 6/30 | yes: 5 crashes at s ≈ 112.0 m (s1 #6, s2 #6, s2 #12, s3 #7, s3 #8) | yes: s1 #11, s = 35.6 m |

Old v11 runs (`431c5c38`) for comparison: `net` 41.52 ± 1.46 s, 0/30 crashes, 3 near-stops; `laps` 38.26 ± 0.07 s,
5/30 crashes. In the old runs 1.27 % of the learned steps of v11 `net` were under 3 m/s (1.37 % under 4 m/s), all in
the three near-stop laps; v11 `laps`: none.

## Stage B: v11 `laps` variants (HEAD `64661ffb` seed 1, `e7c02acd` seeds 2–3, 15 attempts)

| Run | Learned attempts (s, X = crash) | Last 3 | Minus warm-up | Crashes: attempt, s, speed | s 105–112 | s ≈ 36 |
|---|---|---|---|---|---|---|
| `demo-none-v11-laps-s1` (`431c5c38`) | X, X, 38.9, 38.7, 38.2, 38.4, 38.4, 38.0, 38.3, 38.7 | 38.33 | +0.03 | #6 112.0 m 7.78 m/s; #7 36.3 m 8.53 m/s | yes | yes |
| `…-base-s1` | 38.8, 38.7, 38.3, 37.9, 38.4, X, X, X, 38.1, 38.2 | 38.23 | −0.07 | #11 35.6 m 8.20; #12 112.1 m 8.42; #13 35.2 m 9.37 | yes | yes |
| `…-nocorr-s1` | 39.1, 39.1, 38.5, 38.3, 38.1, 38.2, 38.2, 38.1, 38.1, 38.4 | 38.20 | −0.10 | none | no | no |
| `…-nocorr-s2` | 39.1, 38.8, 38.6, 38.6, 38.3, 38.7, 38.4, 38.5, 38.2, 38.5 | 38.40 | +0.10 | none | no | no |
| `…-nocorr-s3` | 39.2, 38.9, 38.5, 38.8, 38.6, 38.5, 38.3, 38.9, 38.6, 38.6 | 38.70 | +0.40 | none | no | no |
| `…-measstate-s1` | 37.8, 37.8, 36.9, 36.8, 37.2, 37.0, 37.0, 37.3, 36.9, 37.1 | 37.10 | −1.20 | none | no | no |
| `…-measstate-s2` | 37.9, 37.8, 37.8, 37.3, 37.2, X, 37.5, X, 37.0, 37.2 | 37.23 | −1.07 | #11 36.0 m 5.85; #13 110.0 m 4.43 | yes | yes |
| `…-measstate-s3` | 37.8, 38.0, 36.9, 37.2, 37.0, 36.9, 37.6, 37.1, 36.9, 36.9 | 36.97 | −1.33 | none | no | no |
| `…-nocorr-measstate-s1` | 38.1, 37.7, 37.1, 37.4, 37.4, 37.1, 37.2, 37.5, 37.1, 37.0 | 37.20 | −1.10 | none | no | no |
| `…-nocorr-measstate-s2` | 37.7, X, 38.2, 37.5, 37.4, X, 37.3, 37.2, 36.8, 37.3 | 37.10 | −1.20 | #7 112.0 m 5.81; #11 36.0 m 5.47 | yes | yes |
| `…-nocorr-measstate-s3` | 38.2, 37.8, 37.2, 37.1, 37.6, 37.0, 37.3, 37.1, 37.0, 36.9 | 37.00 | −1.30 | none | no | no |

- No finished learned attempt in these runs drops under 3 m/s.
- Over three seeds: `nocorr` 38.43 ± 0.25 s, 0/30 crashes; `measstate` 37.10 ± 0.13 s, 2/30; `nocorr-measstate`
  37.10 ± 0.10 s, 2/30.
- Variant 5 (`noclear`, `rssm_clearance_weight: 0.0`) was not run. Its condition was that variants 2–4 all still
  crash or stop; the decision was taken after seed 1, where none of them did. After seeds 2–3 the condition is still
  not met (`nocorr` has no crash), but `measstate` and `nocorr-measstate` do crash in seed 2. The config
  `configs/demo/v11-cap10-laps-noclear.yaml` exists and loads.
- Seeds 2 and 3 were run for all three variants: each had 0 crashes and last 3 laps under 38.30 s in seed 1
  (`nocorr` by 0.10 s).

## Stage C: speed cap, bicycle `laps`, seed 1 (HEAD `e7c02acd`, 15 attempts)

| Run | Learned attempts (s) | Last 3 | Relative to 10 m/s (37.30 s, `-s1-newcode`) | Top speed (m/s) | Crashes |
|---|---|---|---|---|---|
| `demo-none-bicycle-laps-s1-newcode` (10 m/s) | 37.7, 38.1, 37.1, 37.0, 37.3, 37.2, 37.2, 37.5, 37.2, 37.2 | 37.30 | – | 10.12 | 0/10 |
| `demo-none-bicycle-laps-cap12-s1` | 37.0, 37.0, 34.5, 34.0, 33.1, 32.4, 33.0, 32.4, 32.3, 32.4 | 32.37 | −4.93 s | 11.68 | 0/10 |
| `demo-none-bicycle-laps-nocap-s1` | 36.7, 37.3, 33.9, 33.8, 31.8, 31.5, 30.4, 30.1, 29.7, 29.3 | 29.70 | −7.60 s | 13.32 | 0/10 |

No crash, no stop, nothing at s 105–112 m or s ≈ 36 m in either run. Without a cap the lap time is still falling in
the last attempts.

## Stage D: bicycle `laps`, 10 m/s cap, seed 1, 25 attempts (HEAD `e7c02acd` / `18a361c3`)

| Run | Learned laps 6–8 (s) | Attempts 9–25 (s, X = crash) | Mean before / after | Crashes before / after | s 105–112 | s ≈ 36 |
|---|---|---|---|---|---|---|
| `demo-final-bicycle-laps-none-s1` | 37.8, 37.9, 37.2 | 37.4, 37.5, 37.2, 37.2, 37.3, 37.3, 37.1, 37.1, 37.1, 37.2, 37.0, 36.9, 37.1, 37.4, 37.3, 37.1, 36.8 | 37.63 / 37.18 | 0/3, 0/17 | no | no |
| `demo-final-bicycle-laps-none-s1-nobag` | 37.8, 38.2, 37.0 | 37.4, 37.3, 37.1, 37.0, 37.2, 37.2, 37.4, 37.2, 37.0, 37.4, 37.3, X, 37.1, 37.2, 37.2, 37.4, 37.2 | 37.67 / 37.23 | 0/3, 1/17 | yes: #20, s = 112.0 m, 5.68 m/s | no |
| `demo-final-bicycle-laps-gripdrop-s1` | 37.8, 37.9, 37.3 | 38.3, 38.5, X, 38.3, 38.3, 38.4, 38.7, 38.5, X, X, X, X, 38.9, X, 39.0, X, 39.0 | 37.67 / 38.59 | 0/3, 7/17 | no (three crashes at 114.3–115.6 m) | no (three crashes at 38.2–40.4 m) |
| `demo-final-bicycle-laps-patch-s1` | 37.8, 37.9, 37.3 | 37.6, 37.7, X, X, 37.6, 37.7, 37.3, X, X, X, X, X, X, X, X, X, X | 37.67 / 37.58 | 0/3, 12/17 | no (all 12 crashes at 112.6–115.3 m) | no |

- The change was applied after 8 finished laps in both change runs (scheduler record and bridge log line, see the
  table file). Crash positions and speeds, one line per crash, are in `demo-stage-d-table.md`.
- Grip drop: the laps after the change are slower than the warm-up (38.3–39.0 s) and 7 of 17 attempts crash.
- Patch: the last 10 attempts all crash at the end of the patch; the run does not recover within 25 attempts.
- The first no-change run has no bag (recorder failed to start, my script error, fixed in `18a361c3`); it was kept
  under the `-nobag` name and the run repeated.
- Chart videos (`render_run_video.py --speedup 2 --max-speed 10`, whole run): `demo-final-bicycle-laps-none-s1.mp4`
  7 min 49 s, `…-gripdrop-s1.mp4` 6 min 24 s, `…-patch-s1.mp4` 5 min 22 s, `…-none-s1-nobag.mp4` 7 min 37 s; each
  under 3 MB. Not watched yet. No v11 video was rendered.
- Bags: `results/Spielberg/<run>.bag/` (mcap; 769, 635, 535 MB; not in git).

## Other observations

- Every `<run>.scheduler.log` (35 of 35 `demo-*` runs) starts with `Failed to allocate device memory of 4.50GiB …
  CUDA_ERROR_OUT_OF_MEMORY`: the condition scheduler process also asks for GPU memory while the controller holds it.
  The scheduler goes on and applies its events; the controller logs do not contain the message.
- Positive e_y crashes appear only in the two change runs; all v11 collisions and the one bicycle no-change
  collision are on the negative side.

## Not checked

- Why `measstate` and `nocorr-measstate` crash in seed 2 only, and whether `noclear` changes anything.
- Why the bicycle `laps` run without recorder crashed once at s = 112.0 m.
- Whether more attempts let the patch or grip-drop run recover; only 17 attempts after the change were run.
- Where the lap time levels off without a cap.
- The videos and bags were not viewed.

## Foxglove recording from a bag (to do by hand)

The bags hold `/scan`, `/ego_racecar/odom`, `/tf`, `/drive`, `/clock`, `/sim/vehicle_condition*`,
`/ego_racecar/lap_count`, `/ego_racecar/lap_time`, `/ego_racecar/collision`. They do not hold `/map` or the robot
model; `scripts/ros_viz_launch.py` publishes those and runs `foxglove_bridge`. Launch plus `ros2 bag play` was tried
once on this machine: port 8765 listens and the topics are there. The picture in Foxglove itself was not checked.

1. Windows: install Foxglove (https://foxglove.dev/download, needs a free account) or open https://app.foxglove.dev
   in Chrome. For the screen recording: Xbox Game Bar (`Win+Alt+R`) or OBS.
2. WSL terminal 1:

       cd ~/sit-lmpc-remastered
       source /opt/ros/jazzy/setup.bash && source ~/sim_ws/install/setup.bash
       export ROS_DOMAIN_ID=77
       ros2 launch scripts/ros_viz_launch.py map:=Spielberg open_foxglove:=false

3. Foxglove: Open connection → Foxglove WebSocket → `ws://localhost:8765`. Layout: import
   `\\wsl$\Ubuntu-24.04\home\vip\sim_ws\src\f1tenth_gym_ros\config\foxglove\gym_bridge_foxglove.json`
   (the layout of f1tenth_gym_ros; set the 3D panel to follow `ego_racecar/base_link` if wanted).
4. WSL terminal 2 (same three `source` / `export` lines, do not set `PYTHONPATH`), then start the screen recording
   and play one bag:

       ros2 bag play results/Spielberg/demo-final-bicycle-laps-gripdrop-s1.bag --start-offset 190

   `--start-offset 190` starts about 20 s before the change in the grip-drop bag (change at 211 s) and in the patch
   bag (213 s); leave it out for the whole run (about 10 min) or for `demo-final-bicycle-laps-none-s1.bag`.
5. The bag was recorded in wall-clock time while the simulator ran in lockstep: the car does not move at a constant
   multiple of real time (on average about 1.2× in the grip-drop bag: 774 s of simulated time in 627 s), and it
   pauses between attempts while the value function is trained. A speed label on the video should say this.
6. Stop terminal 1 with Ctrl+C when done.
