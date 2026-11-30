# Car log: SIT-LMPC with the v11 world model on the F1TENTH car

Branch `irl-world-model`. Car: Jetson Orin Nano Super 8 GB, JetPack 7, ROS 2 Jazzy. Track: Levine hallway loop
(`levine_self_again`, 62.6 m). Steps to run everything: `docs/CAR_RUNBOOK.md`.

## 2026-11-27/28: first day on the car

### 1. Before the car: dry runs of the car code in the ROS sim

The car configs ran in real time against the ROS sim on the Levine sim map (`scripts/car_dryrun.sh`), the same code
path as on the car. Every bug below only shows in real time (in the lockstep sim the sim waits for the planner):

| Found | What happened | Fix |
|---|---|---|
| a stop after moving ended the whole run | no retry possible | it is a failed attempt; the car waits for go |
| restart launched at the failed lap's line speed | 7 m/s from standstill within 2 m | restarts drive to the line at 1.5 m/s (`retry_speed`) |
| the lap checkpoint waited for value training | control loop frozen 2.8 s at 7 m/s, car into the wall | see the last row |
| first learned step compiled the planner | 26 s without commands while driving | planner and value training compiled at startup |
| stale obstacle flag | false stop after a restart | cleared when a start is accepted |
| training in the same process | 0.26-0.64 s control-loop pauses; spins at 7 m/s | **the car stops after every lap**, trains and saves while standing, then waits for go |
| Ctrl-C inside a ROS callback | run ended as `error` | Ctrl-C is raised after the ROS spin returns |

Final dry run: warm-up and first learned lap clean, 0 watchdog stops, planning max 62 ms (laptop).

### 2. Car setup: sensors and software

| Item | Finding | Result |
|---|---|---|
| Python packages | Ubuntu's `coverage` and `matplotlib` (built for NumPy 1) broke imports in the venv | newer copies installed in the venv |
| LiDAR | SICK TiM5xx: 811 beams over 270 deg at 15 Hz (training layout: 1080 beams) | resampled to 1080 beams |
| VESC IMU | the VESC sends only zeros (no IMU on this board); `/imu` belongs to the SICK driver and is never filled | not usable |
| RealSense D435i IMU | IMU disabled at first: the Jetson kernel has no HID sensor modules | librealsense built with the RSUSB backend + realsense-ros from source: `/camera/camera/imu` at 200 Hz |
| IMU in the car code | camera axes differ from the car's; camera tilted; IMU 0.35 m ahead of the rear axle | axis remap `[z, -x, -y]`; automatic levelling from gravity at start (1.4 deg on the floor); accelerations moved to the centre of gravity using the camera offset from the vision lab (`DEFAULT_C_L`) and the LiDAR TF; 0.1 s averaging; best-effort QoS (the RealSense publishes best effort) |
| `car_check.py` | IMU signs and units right (x, y slopes positive; z 9.8 at rest); VESC/PF speed ratio 1.001 | `imu_yaw_scale` 1.0, `imu_accel_scale` [1, 1] |
| Particle filter CPU | numpy's OpenBLAS kept one busy-waiting thread per core: **388% CPU**, all 6 cores at 100%, PF gaps up to 0.37 s | `OPENBLAS_NUM_THREADS=1`: **58% CPU**, same 47 Hz, gaps under 35 ms |

### 3. Track from the SLAM map

`scripts/make_track.py` on the PF map: 62.64 m, wall distance from the centreline median 0.76 m, 5th percentile
0.62 m, so `planner.half_width: 0.62` (the old guess was 0.40). The right straight (y = 9-13.5 m) has SLAM noise:
the measured centreline wobbles and steps about 0.15 m there (13 narrow spots, one at 0.00 m). More smoothing
(`--smooth 2.5`) made it worse (5th percentile 0.48 m: corners get rounded), so the default was kept. The start line
is in the middle of the bottom-left corner; the car drives counterclockwise on the map.

### 4. First car run: bicycle model, 2 m/s cap

`configs/car/levine-bicycle-slow.yaml`, full stack, bag recorded. Results: `results/car/car-levine-bicycle-slow-20261128-011526/`.

| | Result |
|---|---|
| 5 warm-up laps (pure pursuit) | all clean, 32.2-32.5 s at 2.0 m/s |
| stop after each lap, training while standing, restart on go | worked every time; 4 value generations trained on the Jetson |
| watchdog stops | 0 |
| learned laps | both failed within 0.7 s: the planner took p95 243 ms, max 327 ms per step with the full stack, and with the control step and its waits a new command reached the car only every **0.6-0.75 s**, so the car drove 0.4-0.5 m per decision on old steering (heading error grew to 0.45-0.55 rad, then a "stopped" failure and a LiDAR obstacle stop) |

### 5. v11 on real data (offline bag check)

`scripts/bag_check.py` on the 5 warm-up laps (349 starts over 500 s): v11 vs the bicycle model, predicted with the
commands that were actually sent, compared with what was measured.

| Ahead | Position error median / p90: v11 | bicycle model | v11 vs bicycle |
|---|---|---|---|
| 0.5 s | 0.14 / 0.25 m | 0.15 / 0.27 m | about equal |
| 1.0 s | 0.26 / 0.49 m | 0.38 / 0.71 m | **31% smaller** |
| 1.5 s | 0.49 / 0.96 m | 0.74 / 1.57 m | **34% smaller** (p90: 39%) |

Yaw rate: v11 better at 0.5 s (0.45 vs 0.74 rad/s), equal later. Speed: the bicycle model is better (0.01 vs
0.05 m/s). Slow, steady laps only. The first real evidence that the world model beats the physics model on the car,
and that the RealSense IMU path works.

### 6. Planning time on the Jetson

Budget: 100 ms per control step (p95 under 90 ms). `scripts/jetson_check.py` (made-up centreline laps, no driving):

| Setting | Bicycle p50 / p95 | v11 p50 / p95 |
|---|---|---|
| first check (PF at 388% CPU) | 204 / 232 ms | 430 / 446 ms |
| 512 / 256 samples, or a 10-step horizon | 181-186 / 208-214 ms | 425-428 / 446-459 ms |
| full stack up, PF fixed | 155 / 188 ms | - |
| + XLA command buffers | 160 / 195 ms | - |
| + 4 value samples instead of 20 | 168 / 201 ms | - |
| XLA autotuning off | GPU matmul 7x slower (0.98 to 6.9 ms): do not use | - |

Fewer samples and the shorter horizon barely help, so the GPU math is not what limits the Jetson.
`scripts/profile_step.py` on the Jetson (bicycle, 160 ms per step) shows where the time goes: **each small JAX
operation run from Python costs about 1.3 ms on the Jetson** (about 0.1 ms on the laptop). About 49 of them per step
cost 63 ms. The biggest blocks: track-limit check with the car's corners 25 ms, candidate safety totals 18 ms,
reduced-speed and previous-plan candidates 20 ms, validity counts 7 ms, reading results back from the GPU 17 ms,
Python in the step itself 13 ms.

**Fix in progress ("folding"):** those operations are put into a few compiled functions, so each step makes a handful
of GPU calls instead of about 50, with the same math. Branch `planner-jit` (sim) and the car test branch
`irl-planner-jit`. Bicycle: the chosen plans are exactly identical to the original code over 40 steps. v11 cannot
be checked bit for bit: the original code run twice already differs (0.0002 at step 0, growing to 1.1 through the
planner's choices; GPU sums are not bit-exact run to run), and folded vs original differs by the same amount.
Jetson, bicycle, stack on (`profile_step.py`): **160 ms -> 112 ms median, p95 192 -> 127 ms** (max 135 ms). Loose
operations 63 -> 16 ms. Still over the budget; what is left: waiting for GPU results 50 ms, Python in the step 22 ms,
remaining loose operations and slices about 28 ms, hull build 6.5 ms, random-key splits 5.3 ms.

With 512 samples (instead of 1024) the GPU wait dropped from 50 to 35 ms: now that the per-operation overhead is
gone, the sample count matters. Second folding round (both random keys in one compiled split, the state read to
the CPU once per step; bicycle plans again exactly identical): loose operations 16 -> 7.8 ms. **Bicycle, 512
samples: 160 -> 80 ms median, p95 192 -> 96 ms** on the Jetson with the full stack. Left per step: GPU results
30 ms, Python in the step 21 ms, hull build 5.6 ms, hull check 4.4 ms, 4 loose operations 7.8 ms.

**v11** (same folds, plus the filter step folded to one upload and one read: 30 -> 24 ms, outputs identical): 430 ->
172 ms median at 512 samples, 165 ms at 256. Its LiDAR clearance check (`latent_costs`, 2 calls) costs 42 ms on the
Jetson whatever the number of plans (clearance off: 117 ms), and v11's other compiled calls also cost a fixed amount
each: the time is per call, not per plan. On the laptop the same call returns in about 1 ms and finishes in 2.3 ms
even for 8 plans. XLA command buffers and full loop unrolling did not help. Next: compute the clearance once per step
on the 256 final candidates only (needs a sim check), then reduce v11's per-call cost.

Also learned: compiling the planner takes several minutes on the Jetson at every start; with
`JAX_COMPILATION_CACHE_DIR` set, only the first start compiles.

### 7. Sim checks of the speed-ups (2026-11-28)

**Clearance on the final candidates only** (`planner.dynamics.rssm_sample_clearance: false`, branch `planner-jit`
`16ef7b41`): v11's LiDAR clearance cost is no longer computed for the sampled plans, only for the final candidates
(one model call less per step). The final pick still checks clearance on every candidate. Jetson, v11, 256 samples:
165 -> 143 ms median, p95 197 -> 165 ms (clearance 42 -> 21 ms).

| Levine sim map, retry from standstill, 7 m/s cap, 20 attempts | Plain v11 | Clearance on candidates only |
|---|---|---|
| crashes | 12 (9 walls, 3 off track) | 13 |
| crash spots | s = 39.5 (x6), 59-60 (x4), 8 (x2) | s = 39.5 (x8), 57-60 (x3), 8, 36 |
| clearance changed the final pick | 0.3% of steps | 0.2% |
| laps with a wall closer than 0.2 m | 10 of 15 | 6 of 15 |
| planning p50 / p95 (laptop) | 42.3 / 51.1 ms | 38.5 / 48.3 ms |

No measurable change in behaviour; the crash spots are entry 45's. v11 crashes in about 60% of learned attempts on
this map in both variants: that, not only the planning time, is open before v11 drives the car.

**Spielberg, unexplained:** plain v11 in retry mode (config identical to entry 45's capped run, which crashed 2 of
25 times) crashed on every learned attempt today (3 of 3 on the original code, 3 of 3 and 20 of 20 on the folded
branch), always after about 4 s at s = 31-35 m with a spin (heading error -1.0 rad, slip 0.49). Entry 45's lap 6
passed the same corner with heading error -0.75 rad and slip 0.25 and recovered. Code, model files, packages and the
sim bridge are unchanged since that run, and the laptop was plugged in. The corner is at the edge of what v11
handles; why today's runs fall on the other side is not known.

**Integrator substep** 0.02 -> 0.05 s (Jetson): no gain (v11 168 ms vs 172 ms; bicycle update 73 vs 77 ms); reverted.

### 8. v11 speed-ups, round 3 (2026-11-28)

On `planner-jit` `cf25d105`, merged into `irl-planner-jit`; the clearance safety stays on for every final candidate.

| Change | Check | Jetson, v11, 256 samples, p50 / p95 |
|---|---|---|
| (before) clearance on final candidates only | Levine sim: same crashes as plain v11 | 143 / 165 ms |
| candidate prediction and clearance from one rollout call (they ran the same rollout twice) | trajectories and clearance identical (max difference 0.0) | 126 / 167 ms |
| safety-cost terms summed inside compiled code | v11 on the CPU, 40 planner steps: plans, choices and summaries identical to the original code | (in the line above) |
| filter step on the CPU (`planner.dynamics.rssm_filter_device: cpu`), its state handed to the GPU once per step | outputs within 3.3e-6 of the GPU version | **114 / 145 ms** |

v11 on the Jetson: 430 -> 114 ms median, 446 -> 145 ms p95; still over the budget. Left per step: v11's two compiled
calls about 54 ms (a fixed cost per call on the Orin), GPU results 20 ms, filter 18 ms, 8 loose operations 14.5 ms,
hull 5 ms. Note: on the CPU backend the bicycle's plans now differ from the original by one rounding step at step 28
(then the planner amplifies it); on the GPU, which the car uses, the bicycle was bit-identical after both fold rounds.

### 9. Learned laps on the car fail; reproduced in the sim (2026-11-28 evening)

Car test branch `irl-planner-jit` (folded planner, 512 samples, bicycle model, 2-2.5 m/s cap).

**Car runs.**

| Run | Setup | Warm-up laps | Learned attempts |
|---|---|---|---|
| 19:26 (resume of 01:15) | 2.0 m/s cap, 512 samples | (from 01:15) | 0 of 7: 4 "stopped", 2 off track, 1 obstacle stop; planning p50 86 ms, 104 of 111 steps over 100 ms |
| 19:52 | low-speed model fix | - | crashed at the first step (code bug, fixed) |
| 19:57 | low-speed model fix | (from 01:15) | 0 of 7, each within 1.4-1.9 s (`learned_attempts.png` in `results/car/` on `irl-planner-jit`) |
| 20:07 | varied warm-up (1.4-2.5 m/s), 1.5 m/s launch | 5 laps 28.2-28.3 s, 2.29 m/s | 0 of 15: 11 "stopped", 2 off track, 2 obstacle stops |

**Bugs found on the car and fixed:**

| Found | Evidence | Fix |
|---|---|---|
| the single-track tyre model diverges at 0.5-0.8 m/s with the 0.02 s integrator | replay: yaw -1.4e6 rad, yaw rate 3e8 from 0.5 m/s; the planner got a -135 rad heading from the delay compensation; most plans invalid | kinematic model below 1.0 m/s on the car (`simulation.kinematic_speed`); sim default 0.5 unchanged |
| brake plans reversed to -2.5 m/s, where the tyre model diverges again | 600 of 1600 replayed brake rollouts diverged | planner model stops at 0 m/s on the car (`simulation.min_speed: 0`; pure pursuit keeps its gains). Replay 0.05-7 m/s: 0 of 11760 rollouts diverge |
| delay prediction could return nonsense | as above | falls back to the measured state if not finite, turned > 1 rad or moved > 2 m (`prediction_rejected` count: 0 since the fix) |
| the warm-up was flat: the 2.0 m/s cap flattened the speed profile to 2.0 m/s on 100% of the lap | entry 13: a flat warm-up breaks SIT-LMPC | `configs/car/levine-bicycle-varied.yaml`: 2.5 m/s cap, cornering limit 1.5 m/s^2 (1.44-2.5 m/s around the lap), 1.5 m/s launch |
| a stop ended the attempt at once ("stopped", from the retry fix earlier today) | 11 of 15 failures at 20:07 were stops of under 3 s | a stop counts only after 3 s (`simulation.stop_grace`) |

What the planner showed (19:57 run): the heading error swings positive (up to +0.5 rad) then fast negative (-0.8 to
-1.1 rad) in every attempt; legal plans exist (250+ of 256 within the track limits) but almost none ends inside the
stored laps.

**Sim reproduction** (ROS sim, Levine sim map, the car code path, same settings as the 20:07 car run: varied warm-up,
1.5 m/s launch, 512 samples, stop grace 3 s):

| Sim run | Learned attempts |
|---|---|
| no actuation delay, normal planning (~30 ms) | **2 of 2** laps (30.4 s, 29.4 s) |
| real 0.2 s delay on every command (test relay) + the car's 0.2 s compensation + planning slowed to ~150 ms (as on the Jetson) | **0 of 9**, failures within 2-3 s, as on the car |

So the car's learned-lap failures come from the command delay and timing, not from the track, the warm-up or the
sensors, and they can now be studied in the sim. Tools: `scripts/drive_delay_relay.py`,
`scripts/slow_planner_racecar.py`, `scripts/car_dryrun.sh` with `DRIVE_DELAY` / `EXTRA_PLAN_DELAY`
(`irl-planner-jit` `a5af2fa3`).

| Sim run (continued) | Learned attempts |
|---|---|
| real 0.2 s delay + compensation, normal planning (~13 ms) | **5 of 6** laps (32.3, 32.0, 33.5, 34.7, 28.9 s); 1 off track |

So the delay compensation works; the slow planning is the cause. Target: the whole control cycle under 100 ms.

**256 samples on the car.** Jetson profile with 256 samples (PF and camera running): planning p50 66.3 ms, p95 94.5
ms, max 102.2 ms. Car run 20:48 (resumed from the 20:07 run, trial 19, 256 samples): 0 of 3 learned laps, all off
track after 23-25 steps (2.4 s, 1.8-2.4 m/s), then a crash (`not enough local safe-set points`, a bug: it should end
the attempt, not the program). The run's timing file: planning p50 70 ms, p95 90 ms, as profiled, but the full control
cycle was **~152 ms** (p95 174 ms; overruns 86 of 112 steps):

| Part of one cycle | Time |
|---|---|
| planner update | 70 ms |
| reading the car state: 50 ROS `spin_once` calls, twice per step, even with nothing waiting; the IMU callback re-scanned 1 s of samples on every message | ~32 ms |
| extra wait after every late step (half a control period) | 50 ms |

Fix (`irl-planner-jit` `8ded43f3`): no extra wait after a late step; ROS callbacks drained only while messages
arrive; the IMU average looks only at the newest samples. Sim check, 256 samples, real 0.2 s delay + compensation,
planning slowed to ~90 ms (the Jetson's p95): 9 late steps in ~1200 learned steps; **3 of 4** learned laps (31.6, 32.0,
33.5 s), the other a scan stop at 0.08 m/s near a wall. Next: the same on the car (resume from 20:48, trial 22).

**Parallel planner** (branch `irl-async-planner`, `fbf3f01f`): the planner in its own thread, the control loop at a
steady 0.1 s, with latency compensation. Sim, v11, planner slowed to ~150 ms: 0 of 7 learned laps (as synchronous);
not slowed: 4 of 7. Not used.

### 10. First learned laps on the car (2026-11-28 night to 11-29)

Bicycle model, 256 samples, branch `irl-planner-jit`. Each row is one car run; most were resumed from the previous
run's checkpoint, so the warm-ups did not have to be driven again.

| Run | Setting tried | Learned attempts | What it showed |
|---|---|---|---|
| 21:06 | car loop timing fix (`8ded43f3`) | 0 of 1, then a crash | late steps 39 of 50 -> 3 of 50; the car got 70 steps instead of 23-25. Crash `not enough local safe-set points` (below) |
| 21:15 | `footprint_buffer: 0` | 0 of 11 | no crash; up to 150 steps; the learned laps weave (14% of steps near full steering, 0% in the warm-up) |
| 22:00 | `steering_limit: 0.24` (VESC servo clamp) | 0 of 6 | all leave at the first bend in 25-42 steps; stored laps too thin (below) |
| 22:07 | `safe_set_relaxation: 0.2` | 0 of 2 | `lambda_ss` 9-13 -> 4-6; 82-90 steps |
| 00:07 | `actuation_delay: 0.3` | 0 of 3 | 112, 34, 100 steps; 3 late steps in 246 |
| 00:23 | new warm-up line near the centre, delay 0.3 | 0 of 4 | the 0.3 s delay made the warm-up controller chatter (below); back to 0.2 |
| 00:42 | 3 warm-ups only (`safe_set_size: 2`) | 0 of 4 | first attempt 186 steps |
| 00:54 | warm-up = pure pursuit on the centre line (new `centerline` controller) | **1 of 9: the first learned lap on the car, 52.1 s (1.32 m/s)** | the other attempts left at the bend right after the start line, which sat in a corner (below) |
| 01:17 | start line on the long straight, warm-up lookahead 0.6 + 0.5 v, about 4 laps kept | **2 of 16: 37.5 s (1.81 m/s) and 38.2 s (1.76 m/s)** | most failures after 250-516 steps (most of a lap); the learned laps zig-zag (below) |
| 01:47 | `sample_std` steering 0.1, `temperature` 0.05 / 0.03 | 0 of 2+ | less zig-zag (`lambda_boundary` 0.49 against about 2), but it stops or runs wide; the Jetson shut down during the run |

Warm-up laps in every run: 28.3-29.9 s at 2.2-2.3 m/s (1.4-2.5 m/s profile), all clean.

**What each fix was for:**

| Problem | Evidence | Fix |
|---|---|---|
| crash `not enough local safe-set points` | laptop replay of the 20:48 attempt: the planner asked for stored points at 10-12 m along the lap; 27 were there, the footprint filter dropped 24. The stored laps' body edge reached 0.66 m from the centre line against the planner's limit of 0.52 m (`half_width` 0.62 - `footprint_buffer` 0.1): 9% of stored points outside, 30-44% on the stretches where attempts failed (sim: 1%) | `footprint_buffer: 0` (planner limit 0.62 m on the body edge: about 0.21 m from the walls of the 1.65 m corridor) |
| steering commands beyond what the servo can do | VESC `servo = -1.3135 * angle + 0.53`, clamped to 0.15-0.85: the wheels stop turning past +0.29 rad left and -0.24 rad right, while the planner used +-0.34. The VESC was retuned to the car's standard (outer front wheel circle 1.78 m across at full lock) | `steering_limit: 0.24` |
| the planner cannot end its plans near the stored laps | at the same lap position the five car warm-ups differed by 0.01 m sideways, 0.02 rad heading, 0.03 m/s (sim: 0.03 m, 0.10 rad, 0.06 m/s); the learned attempts were 0.11-0.78 m, 0.23-0.34 rad, 0.44-0.57 m/s away. Chosen plans ended 0.18-0.43 from the stored laps (sim successes: 0.01-0.02) | `safe_set_relaxation: 0.2` |
| the warm-up controller chattered | with a 0.3 s delay: sideways wiggle of the stored states 0.16 m per step (0.03 m at 0.2 s), steering command change 0.14 rad per 0.1 s, IMU yaw-rate wobble 0.47 rad/s (0.16 at 0.2 s) | delay back to 0.2 s |
| the warm-up hugged the out-of-bounds line | the warm-up (lab-5 pure pursuit) followed `configs/racelines/levine_self_again_raceline.csv`, up to 0.30 m off centre, plus the car's mechanical drift to the right (median 5 cm, up to 14 cm); the real walls stayed about 0.4 m away | warm-up controller `centerline`: the same pure pursuit as the drive to the start line, on the centre line, speed from the corner curvature (1.4-2.5 m/s) |
| two warm-ups give one stored lap | a stored lap is extended past the finish with the next lap, so 2 warm-ups give 1 record: `hull_facets` 42, crash after 6 learned steps | 3 warm-ups (`safe_set_size: 2`), `safe_set_min_states: 1200` keeps about 4 laps |
| failures right after the start | the start line sat in a corner: at the handover to the learned planner the car was at full lock (0.24) and 0.36 rad off the centre line in every attempt; 8 of 9 failures ended 2-5 m later | start line moved to the middle of the long right-hand straight (`tracks/levine_self_straight`) |
| the warm-up swayed | a fixed 1 m lookahead at 2.2 m/s; offline kinematic lap with a 0.2 s delay: up to 0.48 m off centre | lookahead 0.6 + 0.5 x speed (offline: 0.22 m, steering swing 4x lower) |
| the learned laps zig-zag | 01:17 run: steering-speed command 0.36-0.49 typical in learned attempts against 0.12 in the warm-ups; 9-14% of learned steps near full lock against 1% | lower sampling noise and softer averaging smoothed it but made the planner stop or run wide; next: a cost on steering changes in the planner |

Not the cause: the model's one-step prediction error was the same in learned attempts as in the clean warm-ups (about
7 cm and 3 degrees per step), so the vehicle model itself is not what fails.

Other changes: start anywhere on the track (`start_zone: 100`, `launch_timeout: 60`; the car drives itself to the
start line); the 238 tests that fail only on this laptop's setup (old gym API, a test helper named `setup`, imports of
the main checkout, Qt keyboard) are deselected through `tests/known_env_failures.txt`: 440 passed, 0 failed.
Plots: `results/car/car-levine-bicycle-*-2026112*/learned_attempts.png` on `irl-planner-jit`.

### 11. Sim checks after the car session (2026-11-29)

ROS sim, Levine sim map, the car's code path and the settings of `levine-bicycle-centre` (centre-line warm-up, 3 laps,
256 samples, steering limit 0.24, relaxation 0.2), real 0.2 s delay on every command with compensation, planning
slowed to the Jetson's speed unless noted. Learned attempts resume from the same 3 warm-ups within each pair.

| Run | Learned laps | Notes |
|---|---|---|
| bicycle, no steering cost | **4 of 4** (34.2, 41.3, 31.6, 27.6 s) | the sim does not zig-zag like the car: steering-speed command 0.14-0.21 typical (car 0.36-0.49) |
| bicycle, `steering_rate_penalty` 0.1 | 1 of 3 (valid only: 0 of 3, section 14) | smoother (0.10) but slows down (0.93 and 0.52 m/s average) and stops |
| bicycle, `steering_rate_penalty` 0.03 | 0 of 2 (void: teleport bug, section 14) | turns in late and runs wide |
| v11, Jetson-speed planning (about 95-115 ms) | **0 of 4** (102-294 steps) | 803 of about 930 learned steps late |
| v11, laptop speed (about 40 ms) | 2 of 5 (36.8, 37.8 s) | 1 late step |

So the per-step steering cost (`irl-planner-jit` `0caee702`, off by default) does not fix the zig-zag: it penalises
the turning corners need. The car's zig-zag does not appear in the sim, so it comes from what only the car has (PF and
IMU noise, model mismatch, the planner switching between different plans from one step to the next). v11 is not ready
for the car: at the Jetson's speed it misses the control period, and even at full speed it finishes fewer learned laps
than the bicycle with the same setup. Configs: `configs/car/levine-v11-centre.yaml` (car) and
`configs/car/dryrun-levine-v11-centre.yaml` (sim), `irl-planner-jit` `03462481`.

### 12. Why v11 fails, and the low-speed fix (2026-11-29)

`scripts/replay_rssm_attempts.py` (`irl-planner-jit` `ac84c6dc`) replays every learned attempt of a v11 run: from the
measured state, with the commands actually applied (shifted by the 0.2 s delay), it predicts 1.5 s ahead with v11
and with the bicycle model and compares with what happened.

**1. Speed range.** v11 almost never saw the car below 1.2 m/s: 0.3% of its training states (corrected 11-30: this
once said `data_cut` limited it to 1.2-10 m/s; `data_cut` is the slip and yaw-rate limit, 1.2 rad and 10 rad/s). The learned
laps often slow below that in corners and when braking:

| Start speed | v11 position error at 1.5 s | bicycle |
|---|---|---|
| below 0.8 m/s | **0.68-0.84 m** | **0.06-0.36 m** |
| 0.8-1.2 m/s | 0.60-1.14 m | 0.54-0.99 m |
| 1.2-2.0 m/s | 0.55-0.87 m | 0.54-0.86 m |
| 2.0-3.0 m/s | **0.61-0.79 m** | 0.69-0.87 m |

Fix: `planner.dynamics.rssm_low_speed: [0.8, 1.2]` scales v11's learned correction (each v11 step is a bicycle step
plus a learned correction) from 0 below 0.8 m/s to 1 above 1.2 m/s, in planning and in the filter. Replay: below 0.8
m/s the error falls to 0.06 m; at 2-3 m/s v11 keeps its lead.

**2. Stale state.** With `rssm_state: true` the car code first predicts the car 0.2 s ahead (delay compensation), then
replaces speed, yaw rate and slip with v11's filter estimate, which matches the yaw rate measured 0.2 s earlier (gap
0.11 rad/s at -2 steps against 0.41 at +2): about 0.4 s out of step. Smaller effect: `rssm_state: false` 3 of 5
against 2 of 5. To fix in code: replace first, then predict through the delay.

**3. Planning time.** Learned laps, sim, car settings, real 0.2 s delay, all from the same 3 warm-ups:

| v11 | Learned laps |
|---|---|
| full speed (about 40 ms), no blend | 2 of 5 |
| full speed, no state estimate | 3 of 5 |
| **full speed, low-speed blend** | **4 of 6** (35.1, 45.4, 34.1, 34.4 s) |
| Jetson speed (about 95-115 ms), no blend | 0 of 4 (803 of about 930 steps late) |
| Jetson speed, low-speed blend | 0 of 3 (277 of 350 steps late) |
| (bicycle, Jetson-like speed) | 4 of 4 |

So with the blend v11 drives learned laps when it plans in time; on the Jetson it does not plan in time. Next: one
compiled v11 call per step instead of two (about 27 ms fixed cost each on the Orin), then half precision if needed.
Results: `results/dryrun/dry-v11-*` on `irl-planner-jit` (`53e03c45`).

### 13. v11 speed on the Jetson; planning time limits both models (2026-11-30)

Branch `irl-v11-speed` (from `irl-planner-jit`). Jetson, PF and camera running, 256 samples, `scripts/jetson_check.py`:

| Change | v11 p50 / p95 | Notes |
|---|---|---|
| (before, section 8) | 114 / 145 ms | |
| **v11 weights put on the GPU once** (`02ffedca`) | **85 / 105 ms** | the 62 weight arrays (2.1 MB) were host arrays, copied to the GPU on every v11 call (twice per step) |
| merged step: the whole step as one compiled call (`rssm_merged_step`, needs `safe_set_selection: predicted_window`) | 110 / 125 ms | parked (off by default). Plans identical to the two-call path on the CPU (30 steps, difference 0), but on the Jetson the safe region must be built before the call (14 ms, and bigger with the 5 m window padding), plus 8 ms padding it and 8.5 ms starting the call; the saved GPU call does not make up for it |

Jetson profile of the merged step (60 steps): GPU work about 45 ms, world-model filter step 20 ms (CPU), safe-region
building 14 ms, about 15 ms of small loose array operations (1-2 ms each on the Orin).

**Sim, planning slowed to the Jetson's speed** (car settings, real 0.2 s delay, same warm-ups per model):

| Model | Planning time | Learned laps (as first logged) | Valid attempts only (section 14: teleport bug) |
|---|---|---|---|
| bicycle | about 65 ms | 4 of 4 | 4 of 4 (fresh run) |
| bicycle | about 85 ms | 1 of 4 | **0 of 1: no evidence** (3 of 4 attempts teleported) |
| v11, low-speed blend | about 20 ms | 4 of 6 | 4 of 5 |
| v11, low-speed blend | about 85 ms | 1 of 5 | 1 of 6 (no teleports) |
| v11, low-speed blend, delay compensation 0.3 s | about 85 ms | 0 of 2 | **void** (all attempts teleported) |

At 85 ms there are almost no late steps (1 in 700), yet v11 fails: the command goes out about 85 ms after the
state it was planned from, on top of the 0.2 s actuation delay. **Corrected (section 14):** the bicycle at 85 ms and
the 0.3 s compensation were spoiled by the teleport bug and say nothing; "planning time limits both models" rests on
v11 only (1 of 6 at 85 ms vs 2 of 3 at 75 ms). Target stays: v11 at about 65-75 ms on the Jetson.

**What the filter step is:** each control step, v11's filter takes the newest sensor reading (IMU, wheel speed, PF pose
change, the last command, 64 LiDAR beams), updates v11's memory (h, the recurrent state) and latent (s), and
estimates speed, yaw rate and slip. The planner's v11 predictions start from that memory. On the Jetson it runs on the
CPU (`rssm_filter_device: cpu`) and takes about 20 ms.

**Parallel filter** (`rssm_parallel_filter`, `3dcbc7bb`): the filter step for the newest reading runs in a background
thread while the planner plans with the memory from the previous filter step (0.1 s old) and the measured state.
Laptop: 12.5 -> 10.6 ms. **Jetson: 75 / 95-97 ms** p50 / p95 (from 85 / 105; 10 ms saved, not 20: the filter thread
still shares the CPU and Python's lock with the planner). Config: `configs/car/levine-v11-centre-parallel.yaml`.

| Sim, real 0.2 s delay, same v11 warm-ups | Planning time | Learned laps |
|---|---|---|
| v11, parallel filter (0.1 s old memory, measured state), low-speed blend | about 75 ms (measured 73-74) | **3 of 5** (39.1, 40.4, 40.2 s); valid attempts only: 2 of 3 |

The parallel filter works through the car code path, and v11 at its Jetson speed now drives learned laps in the sim.

### 14. Comparison: 30 learned attempts each, bicycle and v11 (sim, 2026-11-30)

Both models in the ROS sim with the car settings (`dryrun-levine-*-centre`), the real 0.2 s delay, each at its Jetson
planning time (bicycle about 65 ms, v11 about 75 ms with the parallel filter and the low-speed blend), from their own
3 centre-line warm-ups, 30 learned attempts each; failures count. Runs on `irl-v11-speed` (`results/dryrun/`):
`long-bike-65ms`, `long-v11-75ms` (speed cap 2.5 m/s, as on the car), `cap10-bike-65ms`, `cap10-v11-75ms-resumed3`
(learned laps allowed up to 10 m/s, v11's upper limit; warm-up 2.0 m/s). Run 5 on `irl-failure-rule`:
`results/dryrun/map-v11-75ms`. Each run folder has `learned_attempts.png` (map, sideways offset, steering) and
`run.mp4` (4x speed); comparisons in `results/dryrun/compare-2.5.png`, `compare-10.png`, `compare-v11-rule.png`.

**Two problems found on the way, and how the numbers were cleaned:**

1. **Teleport bug in resumed sim runs.** The dry-run operator script counted attempts in `events.jsonl`, which a
   resumed run copies from its checkpoint. It thought the car was waiting and teleported it back to the start in the
   middle of the first 1-3 attempts after a resume. Fixed (`f93afba1`: count in the run's own log). Every learned
   attempt was checked for a jump over 1 m between steps; those attempts are left out below. Affected here: run 1 #4-5,
   run 2 #4, #5, #25, run 5 #4 (a startup overrun stop, not a teleport). Run 3 was fresh; run 4's attempts 27-33 were
   redone after the fix. The real car never had this (a person places the car).
2. **The out-of-bounds line (0.57 m from the centre) does not match the walls.** At two narrow spots (lap distance
   about 9-15 m and about 40 m, door frames and a corner exit) the wall is closer than the line, so a lap could scrape
   the wall and still count. Re-scored with the car body against the occupancy map (`MapContact`, no margin): a
   finished lap that touched a wall is not clean.

| Run | Valid attempts | Laps (old rule) | Clean laps (no wall touch) | Clean in last 10 | Clean lap times |
|---|---|---|---|---|---|
| 1. bicycle, cap 2.5 | 28 | 19 | **11** | 3 | 27.0-30.4 s (one 53.5) |
| 2. v11, cap 2.5 | 27 | 13 | **3** | 0 | 38.6-40.9 s |
| 3. bicycle, cap 10 | 30 | 17 | **7** | 0 | 24.1-35.9 s (one 50.9) |
| 4. v11, cap 10 | 30 | 16 | **5** | 3 | 37.0-51.3 s |
| 5. v11, cap 2.5, wall rule (below) | 29 | 3 | **3** | 0 | 36.9-41.9 s |

Wall touches on finished laps sit at the same few places: lap distance 8.5-16 m (corner and its exit) and 39.5-40 m
(a door frame); the bicycle at cap 10 also at 28-32 m. The bicycle's late laps (run 1: 10 of the last 10 finished)
mostly cut the 40 m door frame.

**What it shows:**

- **Bicycle beats v11** in every setting: 11 vs 3 clean laps at cap 2.5, 7 vs 5 at cap 10, and 10-15 s faster laps.
- **No learning trend for either model** over 30 attempts. At cap 2.5 the warm-up already spends 66% of the lap at the
  cap, so there is little to gain. At cap 10 the bicycle's logged laps go 35.8 -> 21.3 s, but its fastest laps touch
  walls; its best clean lap is 24.1 s.
- **v11's steering slams between full left and full right** every few steps (`learned_attempts.png`, steering panel;
  median steering-speed command 0.24 vs the bicycle's 0.11-0.18), and its laps are 37-51 s against the warm-up's
  smooth line. This is the main problem, not the speed.

**Run 5: failure only on a real wall touch** (`simulation.failure_rule: map`, branch `irl-failure-rule`). Instead of
ending an attempt at 0.57 m from the centre, it ends when the car body touches a wall on the map. v11 at cap 2.5 from
the same warm-ups: **3 laps of 29**, none in the last 10 (19 wall touches, 5 crash stops, 3 stalls). Same 3 clean laps
as the old rule: given more room, v11 still drives into the walls. Run 6 (the same at cap 10) was stopped before it
started, as agreed. A first version that used the wall distances in the track file (`failure_rule: walls`) gave false
touches (about 1 in 3; the file has noisy widths) and was dropped. To use the map rule on the car, the PF map needs
cleaning first (unscanned grey patches and noise blobs in the corridor).

**Earlier small checks (3-6 attempts) re-checked for teleports** (section 13 corrected):

| Check | As first logged | Valid attempts only |
|---|---|---|
| bicycle 85 ms | 1 of 4 | 0 of 1: no evidence |
| v11 blend 85 ms + 0.3 s compensation | 0 of 2 | void |
| v11 blend 20 ms | 4 of 6 | 4 of 5 |
| v11 parallel filter 75 ms | 3 of 5 | 2 of 3 |
| v11 `rssm_state: false` | 3 of 5 | 2 of 3 |
| steering cost 0.03 / 0.1 (section 11) | 0 of 2 / 1 of 3 | void / 0 of 3 |

Unchanged by either problem: all real-car results (first learned laps 37.5 and 38.2 s, the zig-zag), the Jetson
timings, the offline v11 diagnosis (low-speed error, blend fix), and fresh sim runs.

### 15. Why v11 picks plans that end at a wall (sim, 2026-11-30)

New `planner.plan_log` (off by default; costs time, leave off on the car) keeps every learned step's chosen plan
(`irl-v11-speed` `ff4b2316`). One v11 run with it: `results/dryrun/diag-v11-75ms` (v11 2.5, 75 ms, same warm-ups as
run 2; 2 of 10 learned laps). Figure: `results/dryrun/diag-v11-75ms/plan_diagnosis.png`
(`scripts/analyze_plans.py`, `scripts/plot_plan_diagnosis.py`).

How v11 is used in a step: v11's filter turns the newest sensor reading into its memory (h, 128 numbers) and a
summary (s, 32). Each candidate is predicted 1.5 s ahead (15 x 0.1 s): bicycle step + v11's learned correction, h and
s stepped along, and v11 also guesses the LiDAR along the way (clearance cost when the nearest guess is under 0.35 m).
The plan is picked by: (1) body inside the 0.57 m line, (2) end near the safe set, (3) the clearance cost, then (4) the
most aggressive (lowest lambda) of the ties. Nothing rewards room to spare.

| Finding | Number |
|---|---|
| The plans saw the wall touches coming | 6 touches: 2 planned (plan had the body on the wall), 3 seen (within 0.15 m), 1 not seen |
| At the narrow spots (lap distance about 13 m and 40 m) the 0.57 m line is past the wall | plans inside the line touch it |
| Often **no** candidate stays inside the line, and the least-bad one is taken | v11 2.5: 15-23% of steps; bicycle 2.5: 0.4%; at cap 10: 8-9% both |
| v11's LiDAR guess misses close walls | when the real nearest wall is under 0.35 m, v11 guesses 0.41 m (0.1 s ahead) to 0.66 m (1.5 s); below the margin only 15-29% of the time; at 1-1.5 s it hardly follows the real range (correlation 0.12-0.16) |
| Turning: v11 is right, the bicycle over-predicts | predicted / real turn at 0.5 s: v11 0.96-0.97, bicycle 1.17-1.21 (both over at 1.0 s: 1.2-1.35) |
| Error on the commands really sent, 1.0 s | smooth steering: equal (0.27-0.38 m); 2-4 reversals: v11 0.60-0.67 m vs bicycle 0.47 m (rare: 2-6% of windows) |
| Chosen plan vs real path | 0.16 / 0.35 / 0.51 m median at 0.5 / 1.0 / 1.5 s; 1 in 10 over 1.0 m at 1.5 s |

So it is mostly not a hidden prediction error: the planner picks plans it knows are at the edge, because (a) the rule
gives no credit for room, (b) the line is past the wall at two spots, and (c) v11's honest, smaller turning makes many
corners look impossible, so it often has only out-of-bounds choices and takes the least bad one; the bicycle
over-predicts turning, sees an in-bounds plan and gets away with it more often (it re-plans every 0.1 s). v11's wall
guess (the clearance cost) is too weak to help.

Next candidates: a margin in the choosing rule (prefer plans with room, e.g. `planner.boundary_margin`, or the
clearance from the map instead of v11's LiDAR guess); the line at the two narrow spots from the real wall
distance; then re-check how often no candidate is in bounds.

### 16. rssm-v12: a nearest-wall loss for v11's LiDAR guess (2026-11-30)

`world-model` `55da88db`: v11 fine-tuned 8,000 steps (10.6 min) with a new loss `prediction_nearest`: along every
1.5 s rollout the nearest guessed range against the nearest real one (log range, guessing too far counts double), and
`prediction_lidar` 0.5 -> 1.0 (`configs/train-rssm-v12.yaml`, `results/rssm-v12/`; weights in `irl-v11-speed`
`models/rssm-v12`, not committed).

| Held-out data | v11 | v12 |
|---|---|---|
| walls < 0.35 m: guessed nearest range, median | 0.42 m | 0.36 m |
| walls < 0.35 m: guess below 0.35 m (flagged) | 49% | 66% |
| 1 s position error / prediction loss | 1.15 m / 2.40 | 1.13 m / 2.37 |

On the diagnosis run (`diag-v11-75ms`, both models re-filtered on its recorded readings, true pose for the PF pose)
the gain is small: close walls flagged 29 / 27 / 23 / 18% (v11) -> 34 / 30 / 26 / 22% (v12) at 0.1 / 0.5 / 1.0 /
1.5 s ahead. Reason: 60% of that run's near-wall moments are below 1.2 m/s, which is 0.005% of the training data
(about 25 states; speed < 1.2 m/s is 0.3%, near walls mostly above 2 m/s). The loss is not the limit; the data is.

**v13 and v14** (`world-model` `d907cac6`): 588 slow wall-wander episodes added to the dataset
(`collect_track_data.py --wander 0.6`, levine and custom1, 0.4-2.5 m/s; slow states 0.3% -> 9.1%, slow and near a
wall about 25 -> about 3,000). v13: v12 fine-tuned on it (10,000 steps). v14: v11's recipe from scratch on all the
data with the nearest-wall loss (30,000 steps, 40 min; best at 24,500).

| Closed loop, diagnosis run: close walls (< 0.35 m) flagged | 0.1 s ahead | 0.5 s | 1.0 s | 1.5 s | 1 s position error |
|---|---|---|---|---|---|
| v11 | 29% | 27% | 23% | 18% | 0.40 m |
| v12 | 34% | 30% | 26% | 22% | 0.40 m |
| v13 | 34% | 29% | 23% | 23% | 0.39 m |
| v14 | **43%** | 29% | 25% | 21% | 0.41 m |

Correction to the reason above: the slow near-wall moments were not the main misses (flagged 40-75% by all
models); the misses are approaches, the car still above 1.2 m/s and reaching a wall 0.5-1.5 s later. Figure
`irl-v11-speed` `results/dryrun/diag-v11-75ms/world_model_outputs.png` (four moments, v11-v14): in a real fast
approach the predicted paths are good (about 0.2 m at 1 s), but every model's guessed scan 1 s ahead looks like the
scan now (right wall about 0.6 m; real 0.34 m). **The models do not move the wall geometry along with the predicted
motion**, and even the scan just seen comes back blurred near walls (real 0.17 m, rebuilt about 0.30 m). More data,
a new loss or training from scratch do not change that. These checks start from the delay-predicted state
(section 17), the same for every model.

**Two more checks before deciding** (`irl-v11-speed`):

- Does the guess change between candidates? From 300 moments above 1.5 m/s, v11 rolled with hard left, straight,
  hard right and the chosen plan: its guessed nearest wall 1.0 s ahead spreads by 0.19 m (median; p90 0.34) across
  them, the real clearance at their predicted poses by 0.50 m (p90 0.65). The clearance cost (decoded for about 250
  candidate steps per step) separates candidates only about 40% as much as it should, and is zero above 0.35 m.
- Own scan fed back as the next reading (`scripts/check_lidar_feedback.py`): each step the decoded scan and sensors
  go through the encoder and posterior as if read. Close walls flagged at 0.1 / 0.5 / 1.0 / 1.5 s: v11 20 / 0 / 0 /
  0% (normal 29 / 27 / 23 / 18%), v14 28 / 1 / 0 / 1% (normal 43 / 29 / 25 / 21%); correlation with the real range
  about 0 from 0.5 s. The blurred scan read back pulls the memory to a typical corridor (guess 0.6-0.7 m).

Conclusion: keep v11 for the motion prediction and take the walls from the real scan (option A: the latest scan's
points, the car body moved along the predicted path).

### 17. Stale state and IMU lag on the real car (bags, 2026-11-30)

`scripts/extract_car_bag.py` (ROS Python) and `scripts/check_car_lags.py` on the two learned-lap runs of 11-29
(`car-levine-bicycle-centre-...-005457` and `...-011758`; `irl-v11-speed` `bf39260c`, figures and numbers in each
run's `lags.png` / `lags.txt`). Lags from cross-correlation while moving (> 0.8 m/s, 200 Hz grid, receive times);
the planner's inputs from `car_log.npz` aligned to the bag by its steering command (mismatch < 0.001 rad).

| Signal | Lag | Note |
|---|---|---|
| RealSense gyro, 200 Hz | reference (fastest) | its header stamps are 22 ms *after* receive (own clock), so receive times are used |
| PF pose (`/pf/pose/odom`, 50 Hz) | **75-80 ms behind the gyro** | 11 ms of it is transport, the rest the filter |
| VESC odom yaw rate | 150-170 ms *ahead* of the gyro | computed from the steering command, not measured |
| steering command -> real yaw rate (gyro) | **180-195 ms** | the actuation delay; the planner assumes 200 ms: right |
| speed command -> wheel speed | about 0 ms | weak correlation (0.38-0.77) |
| the planner's IMU yaw rate | 50 ms old | the 0.1 s averaging window |
| the planner's speed | 15 ms old | |
| the planner's pose / heading | 5 ms behind the PF message, so **about 80 ms behind the car** | |

What the planner does with it: it takes the measured state (pose about 80 ms old, yaw rate about 50 ms old), predicts
it 0.2 s ahead with the bicycle model and the two pending commands, plans (65-75 ms on the Jetson), then sends. The
0.2 s matches the actuation delay, but **the input age (about 80 ms) and the planning time (65-75 ms) are not
compensated: the plan starts from a state about 0.15 s older than the moment its first command takes effect.** The
learned laps in the figure zig-zag with about a 2 s period (yaw rate +-1.5 rad/s), with the command leading the
gyro by about 0.2 s. An uncompensated delay of this size is a known cause of such oscillation; not proven here.

**Correction to sections 8, 14-16 (sim):** in the car-path runs (ROS sim dry runs and the car), the state the
planner gets and every saved trajectory (`trajectories/*.npz`, `encoder_true_states.npy`) is the *delay-compensated*
state, i.e. the measurement predicted 0.2 s ahead with the bicycle model (`RosCar._observe`), not the simulator's
true state. So: the replay errors (section 8, `replay_rssm_attempts.py`; section 15's turning and steering-reversal
numbers) compare against these predictions; the map-contact re-score (section 14) and the plan analysis (section 15)
check the predicted pose 0.2 s ahead, not the true one; the LiDAR-guess checks (sections 15-16) start the models
0.2 s ahead of the scan they compare with. The pattern of the results is likely the same, but the numbers are not
true-state numbers. The 300 ms "sim gyro lag" measured against these states is mostly the 200 ms prediction.
To fix: save the measured state (and in the sim the bridge's true state) next to the planner's state.

**Fix (implemented on `irl-v11-speed`, off by default, not yet run):** new `simulation.car` settings:

| Setting | What it does | Covers |
|---|---|---|
| `dead_reckon_pose` + `pose_lag` | moves the last PF pose from (receive time - `pose_lag`) to now: rear axle along its heading at the measured wheel speed, turning at the measured IMU yaw rate (0.005 s steps). Car: `pose_lag` about 0.075 | the about 80 ms PF age |
| `imu_yaw_window` | seconds of gyro samples averaged for the yaw rate (null = 0.1 s as before); car: about 0.02-0.03 | about 40 ms of the 50 ms yaw-rate age |
| `compensate_planning` | the delay prediction goes to now + planning time (median of the last 20 steps) + actuation delay; at each moment it applies the command sent `actuation_delay` before it (timestamped command log, 0.02 s steps, one compiled call) | the 65-75 ms planning time |

Also saved now: `measured_states.npz` (measured state, after dead reckoning, next to the planner's state, every
step), so sim and car analyses can compare with what was measured. Checked offline: 0.08 s at 2 m/s and 1 rad/s
moves the pose 0.159 m and 0.08 rad; the timed prediction applies each command only in its window.

Next: sim check with the bridge's pose lag set to the car's (0.05 -> 0.08 s): bicycle, about 10 learned attempts
with and without the fixes (the sim does not zig-zag, so this checks that nothing breaks); then learned laps on the
car from the 01:17 checkpoint with the fixes, and the same bag analysis (yaw-rate swing size and period, steering
speed command).

**Sim check of the fix** (`irl-v11-speed` `9494a12a`; `results/dryrun/lag-off-bike-65ms`, `lag-on-bike-65ms`,
`compare-lag-fix.png`): bicycle, 65 ms planning, from the same 3 centre-line warm-ups, sim PF pose lag set to the
car's 0.08 s (`configs/car/ros-bridge-dryrun-levine-carlag.yaml`, `BRIDGE_CONFIG` in `car_dryrun.sh`), 10 learned
attempts each. The first "on" run crashed at its first step (the timed prediction returned a read-only array;
fixed in `7c7f316a`, kept as `lag-on-bike-65ms-crashed`).

| | Fixes off | Fixes on (`dead_reckon_pose`, `pose_lag 0.08`, `imu_yaw_window 0.03`, `compensate_planning`) |
|---|---|---|
| learned laps | 10 of 10 | 10 of 10 |
| lap time median / best | 28.9 / 27.2 s | 29.9 / 26.3 s |
| steering-speed command (median) | 0.12 | **0.08** |
| steps near full steering lock | 5% | **2%** |
| late steps | 2 in about 3,000 | 3 in about 3,000 |
| measured pose vs true position now | 11.4 cm | **7.4 cm** |
| planner's start vs true position when its first command acts | 22.1 cm (p90 26.8) | **10.9 cm** (p90 15.1) |
| heading error at that moment | 1.9 deg | **0.8 deg** |

(`scripts/check_start_state.py`: true position = the logged PF pose 0.09 s later, so the sim's PF noise stays in
it; command acts at planning time + 0.19 s.) The fix halves the start-state error and calms the steering, at no
cost in laps or late steps. The sim does not zig-zag, so the zig-zag itself can only be tested on the car: learned
laps from the 01:17 checkpoint with these settings (`pose_lag` 0.075 there), then `check_car_lags.py` and
`check_start_state.py --pose-lag 0.075` on the run.

### 18. Which world model predicts the real car best (bags, 2026-11-30)

`scripts/bag_check.py` on the three 11-29 bags (the 11-28 warm-up bag behind section 5's 31-34% is no longer on the
laptop): each model filtered along the bag, predicting 0.5 / 1.0 / 1.5 s ahead with the commands sent, against the
measured pose. First with the check's old settings (no low-speed blend, v11's own speed / yaw-rate / slip estimate
as the start), then with the car's (`rssm_low_speed [0.8, 1.2]`, `rssm_state: false`). Results in `irl-v11-speed`
`results/car/<run>/bag_check-*.json`.

| Median position error, model / bicycle | 0.5 s | 1.0 s | 1.5 s |
|---|---|---|---|
| **00:23** (old pure-pursuit warm-up, 0.3 s compensation: chattering steering), 152 starts | | | |
| v11, old settings | 0.16 / 0.23 | 0.41 / 0.73 | 0.75 / 1.50 |
| v12 / v13 / v14, old settings, 1.5 s | | | 0.79 / 0.80 / 1.26 |
| **v11, car settings** | 0.15 / 0.23 | **0.33 / 0.73** | **0.65 / 1.50** |
| v13, car settings | 0.16 / 0.23 | 0.33 / 0.73 | 0.68 / 1.50 |
| **00:54** (centre-line warm-up, 0.2 s), 189 starts | | | |
| v11, old settings | 0.20 / 0.15 | 0.44 / 0.36 | 0.68 / 0.50 |
| v12 / v13 / v14, old settings, 1.5 s | | | 0.72 / 0.63 / 0.74 |
| v11, car settings | 0.16 / 0.15 | 0.36 / 0.36 | 0.59 / 0.50 |
| v13, car settings | 0.15 / 0.15 | 0.35 / 0.36 | 0.55 / 0.50 |
| **01:17** (centre-line warm-up, 0.2 s, most learned laps), 598 starts | | | |
| v11, old settings | 0.19 / 0.14 | 0.44 / 0.32 | 0.69 / 0.51 |
| v13, old settings | 0.16 / 0.14 | 0.39 / 0.32 | 0.63 / 0.51 |
| v11, car settings | 0.16 / 0.14 | 0.36 / 0.32 | 0.59 / 0.51 |
| v13, car settings | 0.15 / 0.14 | 0.34 / 0.32 | 0.58 / 0.51 |

- The car's settings matter: 10-20% smaller errors for both models on every bag.
- With them, v11 and v13 are about equal (v13 a little better on the two centre-line bags, v11 on 00:23); v14
  (from scratch) is clearly worse on real data, v12 slightly worse than v11.
- Against the bicycle it depends on the driving: with chattering steering (00:23) the world models are twice as
  good at 1.0-1.5 s; on the smoother centre-line runs they are equal at 0.5-1.0 s and 10-15% worse at 1.5 s, but
  with a smaller p90 at 1.0 s (0.67-0.70 against 0.67-0.83 m).
- So section 5's "31-34% better" does not hold on these bags in general; it held on the slow warm-up bag and on the
  chattering one.

### 19. A margin inside the out-of-bounds line (sim, v11, 2026-11-30)

`planner.boundary_margin` (pulls the 0.57 m line inwards, ramped over the 1.5 s plan, in the plan scoring and the
final choice), v11 at 75 ms from the diagnosis run's warm-ups, plan logging on, 10 learned attempts each
(`irl-v11-speed` `results/dryrun/margin15-v11-75ms`, `margin25-v11-75ms`; `simulation.car.command_timeout: 5.0`
because of the first-step compile pause, see Open).

| | No margin (diagnosis run) | 0.15 m | 0.25 m |
|---|---|---|---|
| learned laps (clean, no wall touch) | 2 (1) | 1 (0) | 3 (1) |
| wall touches: planned / seen / not seen | 2 / 3 / 1 | 2 / 0 / 1 | 6 / 2 / 0 |
| steps with no candidate inside the line | 22.9% | 25.0% | **35.9%** |
| chosen plan vs real path at 1.5 s, median | 0.51 m | 0.47 m | 0.51 m |

No improvement: a tighter line makes "no legal plan" more frequent (the least-bad plan is taken, still at the edge),
as entry 25's large margin did. The root is upstream: v11's (more accurate) turning makes many corners look
impossible, and nothing in the choice rewards room. Walls from the real scan (option A) is postponed; the margin is
not the fix.

### 20. First learned step without a compile pause (2026-11-30)

The first learned step after a resume compiled about 25 kernels the warm-up missed (`sample_rollouts`, `propose`,
`rollout_with_costs`, `step_diagnostics`, `predict_value`, the RSSM filter's `first` / `step`, ...): a 0.55-2.96 s
pause, the watchdog braked the car to a stop, and from a standstill the program could end with `not enough local
safe-set points`. Cause (JAX compile log): the warm-up ran on made-up laps with fresh arrays, while the live step's
state, previous plan and v11 memory sit on the GPU; JAX compiles those as different calls.

Fix (`irl-v11-speed` `be25191c`): before the reset that starts the first learned attempt (car
backend only, once per run), while the car stands at the line, the runner runs the RSSM filter's two steps on zero
inputs and one real planner step (`LMPPI.warm_step`: real planner, model, safe set and value; the previous plan,
logs, counters and random keys are put back afterwards); `update()` now puts the state and previous plan on the GPU
every step, so warm and live calls look the same. Sim check (v11, 75 ms, normal 0.3 s watchdog): warm step 7 s
while standing, first learned step **76 ms** (before 0.55-2.96 s), 0 watchdog stops; only two tiny array operations
still compile at launch. 443 tests pass. The 5 s `command_timeout` used for the margin runs is no longer needed.

### Open

- Timing fix on the car (section 17): learned laps from the 01:17 checkpoint with `dead_reckon_pose`, `pose_lag`
  0.075, `imu_yaw_window` 0.03, `compensate_planning`; check the zig-zag (`check_car_lags.py`) and the start-state
  error (`check_start_state.py --pose-lag 0.075`). Measure the planning-time cost on the Jetson first.
- Walls from the real scan (option A, section 16): latest scan points, the car body moved along the predicted path,
  replacing v11's LiDAR guess in the clearance cost; plus a margin in the choosing rule (section 15).
- Smooth learned laps on the car: the per-step steering cost failed in the sim (section 11); next, a cost on how much
  each new plan differs from the previous one, tested on the car since the sim does not zig-zag. Meanwhile more
  learned laps from the 01:17 checkpoint (`levine-bicycle-centre`, trial 18).
- The program stops on `not enough local safe-set points`; it should end only that attempt.
- v11's learned steering slams full left / full right every few steps and touches walls (section 14). Fix this in
  the sim before v11 goes on the car: likely the same cure as the car's zig-zag (a cost on how much each new plan
  differs from the previous one), plus the stale-state fix below.
- Rerun the small checks spoiled by the teleport bug, where they decide something: bicycle at 85 ms, delay
  compensation 0.3 s.
- v11 on the car: 75 / 95-97 ms on the Jetson with the parallel filter, 2 of 3 valid learned laps in the sim at that
  speed (sections 13-14). Next: the car (`configs/car/levine-v11-centre-parallel.yaml`, branch `irl-v11-speed`); then the delay
  compensation including the measured planning time, and the small loose operations (about 15 ms on the Orin).
- Then v11 and v11 + learned change handling on the car, and the change test (weight or slippery patch, runbook step 10).

## Appendix: Jetson measurements (2026-11-27/28, as measured)

### Sensors (`scripts/car_check.py`, 40 s, car pushed by hand)

| Topic | Rate, first check (VESC IMU) | Rate, second check (RealSense IMU) |
|---|---|---|
| `/pf/pose/odom` | 44.0 Hz | 39.6 Hz |
| `/odom` (VESC) | 49.0 Hz | 49.6 Hz |
| IMU | `/sensors/imu/raw` 49.0 Hz, all zeros | `/camera/camera/imu` 191.3 Hz |
| `/scan` (SICK TiM5xx) | 14.6 Hz | 14.0 Hz |
| `/joy` | 71.2 Hz | 65.2 Hz |

- LiDAR: 811 beams over 270 deg (-135 to +135 deg), angle step 0.333 deg, scan time 0.0667 s, range max 100 m.
- VESC speed / PF speed median ratio: 1.001.
- RealSense IMU at rest (camera frame): acceleration (-0.108, -9.728, 1.030) m/s^2, gyro (0.001, 0.006, 0.007) rad/s; `ros2 topic hz`: 199.99 Hz.
- After remap and levelling (car frame, at rest): acceleration (0.000, 0.000, 9.779) m/s^2; gyro z bias 0.011 rad/s. Mount tilt measured: 6.9 deg on the stand, 1.4 deg on the floor (the camera itself is nearly level).
- IMU vs PF: x slope +1.02 (correlation 0.53), y slope +0.59 (correlation 0.40), suggested yaw scale 1.19 with 0.94 rad/s scatter; kept at 1.0 (references from the PF are noisy at walking speed).
- v11 inputs while pushing (mean / std; training in brackets): ax 0.02 / 1.03 (0.63 / 2.64), ay 0.30 / 1.17 (0.28 / 5.00), gyro z 0.14 / 0.75 (0.06 / 1.08), wheel speed 1.48 / 0.90 (5.39 / 2.87), PF dx/dt 1.38 / 0.93 (5.34 / 2.92), PF dy/dt -0.11 / 0.37 (-0.05 / 0.86), PF dyaw/dt 0.01 / 0.08 (0.06 / 1.04).

### Particle filter and system load

| | Before (`OPENBLAS_NUM_THREADS` unset) | After (`OPENBLAS_NUM_THREADS=1`) |
|---|---|---|
| PF CPU | 388% (23 threads; 5 OpenBLAS workers with ~17 min CPU each in 25 min) | 58% (18 threads) |
| PF rate | ~47 Hz | 46-48 Hz |
| largest PF gap | 0.367 s (at subscription start; 0.079 s steady) | 0.033 s |
| all 6 CPU cores, stack only | 84-100% | (headroom freed) |
| GPU load (GR3D), stack only | 0-14% | - |
| RAM | 3.2 GB of 7.5 GB with the stack; 6.3 GB during a planner compile | - |

PF settings: 10000 particles, `rmgpu` (GPU ray marching), every 18th beam, max range 10 m.

### Planning time (`scripts/jetson_check.py`, synthetic centreline laps; p50 / p95 / max)

| Run | Stack | XLA flags | GPU matmul 1024x1024 | Bicycle | v11 | v11-learned |
|---|---|---|---|---|---|---|
| 1 | off | none | 0.97 ms | 203.6 / 232.4 / 403.7 ms | 429.7 / 446.0 / 466.3 ms | 431.1 / 446.3 / 479.4 ms |
| 1, 512 samples | off | none | | 183.4 / 214.3 / 327.5 ms | 425.0 / 446.4 / 471.1 ms | 425.3 / 455.4 / 466.1 ms |
| 1, 256 samples | off | none | | 181.2 / 211.9 / 227.4 ms | 425.9 / 454.9 / 468.4 ms | 425.9 / 455.5 / 475.9 ms |
| 1, 10-step horizon | off | none | | 186.3 / 207.6 / 217.5 ms | 427.9 / 459.3 / 474.4 ms | 426.2 / 454.5 / 478.4 ms |
| 2 | on, PF 388% | autotune off + command buffers | 8.59 ms | 269.5 / 322.4 / 476.5 ms | | |
| 3 | on, PF fixed | autotune off + command buffers | 6.92 ms | (not finished) | | |
| 4 | on, PF fixed | none | 0.98 ms | 155.1 / 187.6 / 380.7 ms | | |
| 5 | on, PF fixed | command buffers only | 0.81 ms | 160.0 / 195.2 / 325.6 ms | | |
| 6 | on, PF fixed | none; 4 value samples | 0.96 ms | 167.7 / 200.9 / 326.6 ms | | |
| 7 (folded planner, `irl-planner-jit`) | on, PF fixed | none | - | 114.9 / 129.9 / 135.1 ms | | |
| 8 (folded, 512 samples) | on, PF fixed | none | - | 97.1 / 118.1 / 139.3 ms | | |
| 9 (folded round 2, 512 samples) | on, PF fixed | none | - | **79.6 / 96.3 / 101.4 ms** | | |
| 10 (folded round 2, 512 samples) | on, PF fixed | none | - | | 178.8 / 225.3 / 256.8 ms (filter 29.6 ms) | |
| 11 (+ folded filter step, 512 samples) | on, PF fixed | none | - | | 171.8 / 203.7 / 215.6 ms (filter 23.9 ms) | |
| 12 (same, + command buffers) | on, PF fixed | command buffers | - | | 167.7 / 196.9 / 239.3 ms | |
| 13 (same, 256 samples) | on, PF fixed | none | - | | 164.6 / 196.7 / 215.7 ms | |
| 14 (same, 256 samples, clearance off; timing only) | on, PF fixed | none | - | | 116.6 / 155.6 / 162.9 ms | |
| 15 (same, 256 samples, clearance on final candidates only) | on, PF fixed | none | - | | 143.4 / 165.4 / 172.5 ms (filter 23.4 ms, clearance 20.8 ms) | |
| 16 (same + prediction and clearance in one rollout call) | on, PF fixed | none | - | | 126.2 / 166.9 / 179.4 ms (filter 23.8 ms) | |
| 17 (same + filter step on the CPU) | on, PF fixed | none | - | | **114.2 / 145.2 / 148.7 ms** (filter 17.7 ms, p95 23.6) | |

Laptop for comparison (same check, on battery): bicycle 21 / 25 ms, v11 36 / 43 ms (filter step 3.9 ms of it).

### Where the time goes on the Jetson (`scripts/profile_step.py`, bicycle, stack on, 60 steps)

Planner step median 159.7 ms, p95 192.0 ms.

| Function | ms per step | calls per step |
|---|---|---|
| `update` (whole step) | 161.9 | 1 |
| loose JAX ops (`apply_primitive`) | 63.5 | 49 |
| array indexing (`__getitem__`) | 51.3 | 18 |
| `boundary_view` / `with_footprint` | 24.8 | 1 |
| `total_safety` | 17.9 | 1 |
| reading GPU results (`_value`) | 17.4 | 18.6 |
| `.at[].set` scatters | 16.4 | 3 |
| `with_reduced_speed` | 14.0 | 1 |
| Python in `update` itself | 13.2 | 1 |
| `safety_step_costs` | 12.1 | 1 |
| `sample_validity` | 7.2 | 1 |
| `with_previous_plan` | 5.8 | 1 |

(Rows overlap: the indexing and loose-op rows are part of the named functions.)

### Car run (`levine-bicycle-slow`, 2026-11-28 01:15)

- Startup: value precompile 17.0 s, planner precompile 151.9 s, then the hull precompile (238 variants); before the compile cache, starts took several minutes; with `JAX_COMPILATION_CACHE_DIR` the next start was quick.
- Warm-up laps: 32.3, 32.4, 32.4, 32.2, 32.5 s, all at 2.0 m/s; pure-pursuit step 0.7 ms (p50), up to 9.8 ms.
- Value training while standing: losses -1.19, -2.03, -2.26, -3.10 (generations 1-4).
- Control loop over the run: 1701 steps, 21 overruns, 0 watchdog stops; control step p50 98.7 ms, p95 128.9 ms.
- Learned steps (last window): planner p95 243.0 ms, max 327.4 ms; car step p50 94.7 ms, p95 140.1 ms; commands reached the car every 0.6-0.75 s; overruns went from 10 to 20 within 13 learned steps.
- Starts: rejected at `behind` 54.14 m and 62.61 m (car past the line), accepted at 0.80-1.29 m; on the stand the launch timed out after 10 s (expected: it cannot reach the line).

### Track (`scripts/make_track.py` on the PF map)

| Smoothing | Length | Points | Wall distance min / 5th pct / median | Narrow spots | Gaps (no wall within 1 m) |
|---|---|---|---|---|---|
| default (1 m) | 62.64 m | 627 | 0.00 / 0.62 / 0.76 m | 13 | 36 |
| 2.5 m | 61.56 m | 616 | 0.00 / 0.48 / 0.76 m | 36 | 27 |

Start line: (-6.48, 3.42) in the map frame, heading -61 deg (bottom-left corner).

### Jetson profiles after folding (`scripts/profile_step.py`, stack on)

| | Bicycle, fold 1, 1024 | Bicycle, fold 1, 512 | Bicycle, fold 1+2, 512 | v11, fold 1+2, 512 | v11, + filter fold, 512 | v11, 256, clearance off |
|---|---|---|---|---|---|---|
| step p50 / p95 | 114.9 / 129.9 ms | 97.1 / 118.1 ms | 79.6 / 96.3 ms | 178.8 / 225.3 ms | 171.8 / 203.7 ms | 116.6 / 155.6 ms |
| `update` median | 112.1 ms | 94.5 ms | 77.3 ms | 145.3 ms | 143.7 ms | 90.4 ms |
| v11 filter step median | - | - | - | 29.6 ms | 23.9 ms | 23.4 ms |
| Python in `update` itself | 22.0 ms | 21.9 ms | 21.3 ms | 54.2 ms | 52.6 ms | 50.1 ms |
| waiting for GPU results | 49.8 ms | 35.3 ms | 29.7 ms | 27.5 ms | 25.3 ms | 23.8 ms |
| loose JAX ops | 16.0 ms (10) | 15.8 ms (10) | 7.8 ms (4) | 21.1 ms (11) | 12.9 ms (8) | 13.4 ms (8) |
| v11 clearance check | - | - | - | 43.2 ms (2 calls) | 42.1 ms (2 calls) | off |
| hull build | 6.6 ms | 5.9 ms | 5.6 ms | 5.6 ms | 5.1 ms | 4.9 ms |
| random-key splits | 5.3 ms | 4.9 ms | (folded) | - | - | - |

## Appendix: code changes (2026-11-27/30)

| Change | Branch, commit | Effect |
|---|---|---|
| retry restart speed 1.5 m/s; checkpoint waits moved off the control loop; obstacle flag cleared at start; planner and value training precompiled at startup; stop after every lap | `irl-world-model` `9d9f5ad1` | dry-run bugs fixed (section 1) |
| RealSense IMU: axis remap, automatic levelling, centre-of-gravity correction, 0.1 s averaging; Ctrl-C raised after the ROS spin; `scripts/car_dryrun.sh` | `bb3d490d` | IMU usable for v11 |
| IMU and LiDAR subscriptions with best-effort QoS | `21cdfc6f` | RealSense IMU messages arrive |
| `jetson_check.py`: timed steps kept away from the finish line | `e279adf5` | the check crashed on the short real track |
| `scripts/profile_step.py` | `c1e0fdcc` | per-function time on the Jetson |
| fold 1: track-limit check, step summary, validity count, candidate safety totals, reduced-speed and previous-plan candidates, plan shift and terminal-state slices as compiled calls | `planner-jit` `cdea813f` | bicycle 160 -> 112 ms on the Jetson; plans identical |
| fold 2: both random keys in one compiled split; the state read to the CPU once per step | `planner-jit` `501a9611` | loose ops 16 -> 7.8 ms; plans identical |
| v11 filter step: one upload, one read; LiDAR log features computed on the CPU | `planner-jit` `e4fce382` | filter 30 -> 24 ms; outputs identical |
| all of the above for the car | `irl-planner-jit` (merges `1a8a79b6`, `2ce7014c`) | car test branch |
| stop grace (3 s) for retry mode; sim delay relay and slowed-planner tools | `irl-planner-jit` `a5af2fa3` | stops under 3 s are not failures; car failures reproduced in the sim |
| car loop timing: no extra wait after a late step, callbacks drained only while messages arrive, IMU average on newest samples | `irl-planner-jit` `8ded43f3` | cycle ~152 ms -> about planning + a few ms |
| `footprint_buffer 0`, `steering_limit 0.24`, relaxation 0.2 (car configs, no code) | `irl-planner-jit` | learned attempts get further |
| `scripts/margin_raceline.py`; tracks `levine_self_centre`, `levine_self_straight` (start line on the straight) | `irl-planner-jit` `c9e80a69`, `cdca8a2d` | warm-up line near the centre; handover on a straight |
| warm-up controller `centerline` (pure pursuit on the centre line, speed from curvature, lookahead 0.6 + 0.5 v) | `irl-planner-jit` `3edbf850`, `cdca8a2d` | clean warm-ups; first learned laps on the car |
| `configs/car/levine-bicycle-centre.yaml`, `-smooth.yaml` | `irl-planner-jit` `a76ed3a4` ... `66136ec8` | the settings of section 10 |
| tests: environment failures deselected | `irl-planner-jit` `8def51a3` | 440 passed, 0 failed |
| `planner.steering_rate_penalty` (off): per-step cost on the steering speed | `irl-planner-jit` `0caee702` | sim: slows down or runs wide; not used |
| v11 car and sim configs with the car settings (`levine-v11-centre`) | `irl-planner-jit` `03462481` | v11 sim checks |
| `planner.dynamics.rssm_low_speed`: v11's learned correction fades to the bicycle model below 1.2 m/s; `scripts/replay_rssm_attempts.py` | `irl-planner-jit` `ac84c6dc` | full-speed learned laps 2 of 5 -> 4 of 6 |
| v11 weights put on the GPU once | `irl-v11-speed` `02ffedca` | Jetson 114 -> 85 ms |
| `planner.dynamics.rssm_merged_step` (off): whole step as one compiled call; `levine-v11-centre-merged` | `irl-v11-speed` `02ffedca`, `50135b35` | Jetson 110 ms; parked |
| `planner.dynamics.rssm_parallel_filter`: filter step in a background thread; `levine-v11-centre-parallel` | `irl-v11-speed` `3dcbc7bb` | Jetson 85 -> 75 ms; sim 3 of 5 at 75 ms (2 of 3 valid) |
| `simulation.failure_rule: walls` (track-file wall distances) | `irl-failure-rule` `1eb99a6c`, `cb54e02b` | false touches (noisy widths); dropped |
| `simulation.failure_rule: map`: attempt ends when the car body touches a wall on the occupancy map; `track/walls.py` `MapContact` | `irl-failure-rule` `bb1b9947` | v11 cap 2.5: 3 of 29, same as the old rule (section 14) |
| tests import the worktree's own `src/` first | `irl-failure-rule` `0c6ac775` | the earlier "440 passed" had tested the main checkout's code; 443 pass |
| `car_dryrun.sh`: operator retries; counts this run's own log lines | `irl-failure-rule` `aa703626`, `537629ea`, `0f4ae3d5` | fixes the teleport bug in resumed sim runs (section 14) |
| runbook: SICK bringup, RealSense IMU launch, `OPENBLAS_NUM_THREADS=1`, `ros2 bag record`, stop after every lap | `irl-world-model` | `docs/CAR_RUNBOOK.md` |

Config settings found or changed on the car (not committed; local on the Jetson): `planner.half_width: 0.62`
(from the track), `planner.samples: 512`, `planner.safe_set_size` (warm-up laps = this + 1), `simulation.car.command_timeout: 0.5`
for the slow test; environment: `OPENBLAS_NUM_THREADS=1`, `JAX_COMPILATION_CACHE_DIR`, no `XLA_FLAGS`.

## Appendix: diagnostic tests on the laptop

| Test | Result | Conclusion |
|---|---|---|
| first profile of the planner check | counted the check's own setup (fake laps, value training) as planner time: 62 + 23 loose ops "per step" | wrong; a profile limited to the planner step showed the real picture |
| eager-op trace inside the step (bicycle) | 12 loose ops and 15 GPU reads per step (indexing ops not caught by that trace; about 50 in total) | the step was already mostly compiled |
| value samples 20 / 4 / 1 (laptop) | 20.7 / 13.8 / 15.3 ms | a third of the step on the laptop; no change on the Jetson (GPU not the bottleneck there) |
| fold 1 on the laptop | 24 ms before and after | the laptop is GPU-limited, so the saved CPU work was hidden |
| equality: original vs folded, 40 steps | bicycle identical (max difference 0.0); v11 differs, but the original run twice differs just as much (0.0002 at step 0, up to 1.1) | v11 on the GPU is not bit-exact run to run |
| speed passed to the candidate assembly as a CPU number (float64, then float32) | plans no longer identical (1e-5 at step 3, growing) | kept the GPU value `state[3]` |
| v11 filter, 30 steps, original vs folded, on the CPU | identical (max difference 0.0) | filter fold exact |
| v11 clearance call vs plan count | 512 / 64 / 8 plans: returns in 1.04 / 1.46 / 1.05 ms, done in 3.02 / 3.30 / 2.33 ms | fixed cost per call, not per plan |
| passing v11's model to a compiled call | 0.02 ms (same or a new object each step); flatten 66 arrays 0.009 ms | not the cause |
| XLA full loop unrolling | clearance 3.01 -> 3.84 ms, bicycle rollout 1.23 -> 1.68 ms | slower; not used |
| XLA autotuning off (Jetson) | GPU matmul 0.98 -> 6.9 ms | never use for runs |

