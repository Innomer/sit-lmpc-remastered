# Handoff: how to continue this project

Written for an AI agent (or a person) that has not seen any of the earlier work. Read sections 1 to 4 first, then do the first open
step in section 5. Keep section 4 up to date after every result.

Last updated: 3 December 2026, 04:35. Final presentation: **10 December 2026**.

## 1. The project in short

An F1TENTH car (1:10 race car) learns to drive faster laps in a hallway track (Levine, 61.8 m). The planner is SIT-LMPC: each 0.1 s it
tries 256 plans of 1.5 s, stays close to states from laps it has already finished, and learns from every finished lap. It starts from
3 warm-up laps driven by a simple planner at up to 4 m/s.

Two motion models are compared, with everything else equal:

- **bicycle**: a fixed physics model that always assumes normal grip (1.0489). This is the baseline.
- **v11** (`models/rssm-v11`): a world model. It predicts with the bicycle and adds a learned correction from its memory of the recent
  sensor data. Its job is to notice a change (less grip, more weight) and adapt. This is the actual project.

In the simulator with nothing changed, the bicycle is almost exact, so v11 can only show a clear advantage **after a change**.

### What counts as success

| Stage | Criterion |
|---|---|
| Mid-term | Baseline lap times of the fixed model on the car; a world model with lower multi-step prediction error than the bicycle |
| Final, baseline | With the world model on the car, lap times drop faster and there are fewer wall hits than with the fixed model; stable for 5 laps |
| Final, adaptation | After a change in the middle of a run (added weight or slippery patch), back within 5% of the lap time the planner eventually reaches under the new condition |
| Reach | Recovery within one lap from the memory alone; beat SIT-LMPC on the same track |

Report for every run: lap time per lap, top stable speed, wall contacts, laps to recover after a change.

The presentation needs: the problem, the method in detail, results against a baseline, at least one simulator demo and one real-car demo
of the whole method, and the challenges. Ablations are a bonus.

## 2. Rules from the owner

1. **The car's computer (Jetson): ask before every single step**, even a read-only login. One yes covers only the step it named. On the
   car always start the full bringup, never the LiDAR alone.
2. Do not start runs, trainings or data collection that were not agreed. Propose, say what it will show, wait for a yes.
3. No new world-model training or data before there is an inventory of the existing data in buckets (speed, grip, steering, wall distance)
   with target counts.
4. Never change the branches `irl` and `ros-sim`. Simulator work goes on `irl-v11-speed-value-function`.
5. Reports, notes and results may be committed and pushed freely. Code only when the owner agreed to it.
6. No AI names or co-author lines in commits.
7. New maps get config changes only, no code for one special map.
8. Do not edit the simulator repo `~/sim_ws/src/f1tenth_gym_ros`. It has the owner's own uncommitted changes. Wrap it from `scripts/`.
9. Explain things in simple words and short sentences. Say plainly when something failed or is only a guess. One run proves little.
10. No added comments in new code. Simple style. New behaviour goes behind a setting that is off by default, listed in
    `src/sit_lmpc/config/default.yaml`, with a unit test.
11. Heavy jobs one at a time and outside VS Code (section 3). The laptop has 15 GB of memory and has killed VS Code before.
12. Nothing heavy while a simulator run is going. The runs are in real time, so a busy laptop changes the result.

## 3. Where things are and how to run them

| What | Where |
|---|---|
| Code for this work | `~/sim_ws/wt-v11-speed`, branch `irl-v11-speed-value-function` |
| Python | `~/sim_ws/.venv/bin/python`, with `PYTHONPATH=src` from the code folder |
| Run configs, run scripts, analysis scripts | `~/sim_ws/keep/fix-runs/` on the laptop. Backup of the scripts and configs in git: `tools/car-matched-runs/` (copy of 3 December, without the extracted signals; the paths inside still point to the laptop folder) |
| Results of car-like simulator runs | `results/dryrun/<name>/` and `results/dryrun/<name>.log` (large, only on the laptop; never use `git add -A`) |
| Videos and their list | `results/videos-setups/` (in git) |
| All findings with numbers | `docs/ABLATIONS.md`; sections D4 to D11 matter most now |
| Running on the car | `docs/CAR_RUNBOOK.md`, `docs/CAR_DEPLOYMENT.md` |

### The simulator matched to the real car

Steering acts 200 ms late, speed commands act at once, wheel speed reads 5% high, the position is 80 ms old with 1 cm noise. The values come
from recordings of the real car (`docs/ABLATIONS.md`, D4). The bridge config is `~/sim_ws/keep/fix-runs/bridge-car.yaml`; the run scripts set
the rest.

### Start a run

A run is one config file `~/sim_ws/keep/fix-runs/<name>.yaml` that extends another one. `exp_name` must equal the file name. Example:

```yaml
extends: /home/mann-bhanushali/sim_ws/keep/fix-runs/car-v11-slowfirst.yaml
output: {exp_name: car-v11-mytest}
simulation: {car: {steering_ramp: true, tyre_slip: true}}
```

The number after the name is the extra planning time that imitates the Jetson: `0.057` for v11, `0.052` for the bicycle.

```bash
K=~/sim_ws/keep/fix-runs
# normal grip, stops after 13 attempts (3 warm-up, 10 learned), about 8 minutes
systemd-run --user --unit=myrun --collect bash -c "bash $K/matched_chain.sh 'car-v11-mytest 0.057' > $K/myrun.out 2>&1"
# grip drops to 0.7 after 8 finished laps, stops after 30 attempts
systemd-run --user --unit=myrun --collect bash -c "bash $K/change_chain.sh 'car-v11-mytest 0.057' > $K/myrun.out 2>&1"
# progress
systemctl --user is-active myrun; grep -E "^\[attempt\]|first_lap_speed" ~/sim_ws/wt-v11-speed/results/dryrun/car-v11-mytest.log
```

Several runs can be given as several quoted arguments; they run one after another. A line with `Killed` in the output is normal, the script
stops the simulator that way. Use a new name for every run: an old name mixes with the old results.

Grip-drop configs also need `simulation: {car: {odom_timeout: 5.0}}`, because the simulator freezes briefly when the grip changes. This is for
the simulator only, never for the car.

### Analyse a run

From `~/sim_ws/wt-v11-speed`, with `PYTHONPATH=src JAX_PLATFORMS=cpu ~/sim_ws/.venv/bin/python`:

| Script in `~/sim_ws/keep/fix-runs/` | Arguments | Shows |
|---|---|---|
| `touch.py` | `<run> <run> ...` | learned laps finished, lap times, hard wall hits (speed drops over 1.3 m/s in 0.1 s), clean laps |
| `corner2wall.py` | `<run> ...` | smallest gap between body and wall at each corner, per lap |
| `firstlap.py` | `<run> <attempts, e.g. 4,10> <steps>` | one attempt step by step with the chosen plan |
| `extract_sim.py` | `results/dryrun/<run>/bag --out <K>/<run>-sig.npz` (run with `python3` after `source /opt/ros/jazzy/setup.bash`) | signals from the recording, needed by the next three |
| `truth.py` | `<K> <run>` | our state estimate against the simulator's true pose |
| `steertime.py` | `<K> <run>` | the steering angle we assume against the one that really acts |
| `gripcheck.py` | `<K> <run>` (grip-drop runs only) | the grip that fits the car's true sliding before and after the drop |
| `slipcmp.py` | `<K> <run>` (v11 runs only) | three slip estimates against the true slip |

`<K>` is `/home/mann-bhanushali/sim_ws/keep/fix-runs`.

### Tests and videos

```bash
JAX_PLATFORMS=cpu PYTHONPATH=src ~/sim_ws/.venv/bin/python -m pytest tests -q     # about 2.5 minutes, 453 passed on 3 December
# videos: add a line to render_all.sh (copy an existing one), then
systemd-run --user --unit=render-setups --collect -p MemoryMax=3G -p MemorySwapMax=0 bash -c "bash $K/render_all.sh > $K/render.out 2>&1"
```

`render_all.sh` skips videos that already exist. Never edit it while it is running. Look at a frame of every new video, then add it to
`results/videos-setups/README.md`.

## 4. Where things stand

### Known (details in `docs/ABLATIONS.md`)

- v11's memory was fed the wrong command time. Fixed with `rssm_delay_steps: 3` (D5).
- The first learned lap is the hard one. A speed limit of 3.7 m/s until two learned laps have finished (`first_lap_speed: 3.7`) raised v11 from
  14 of 37 to 28 of 30 finished learned laps, three runs each (D7).
- Finished laps are often not clean: only 12 of those 28 had no hard wall hit. The car clips the inside wall at about 9, 40 and 48 m, with both
  models (D8).
- Two errors of ours while turning: the steering angle we assumed was 75 to 80 ms late, and the slip had the wrong sign. With both corrected, all 30
  learned laps of three runs were clean (D9).
- Slip estimates against the true slip, v11 run at normal grip, average error in left corners: 0.107 rad with the old formula, 0.018 with the
  tyre formula, 0.021 from v11 itself. In right turns: 0.040, 0.018 and 0.033.
- v11's own grip estimate (`encoder_grip.npy`) is too low on this setup: median 0.95 and 0.76 in two runs where the true grip was 1.05. Reason
  unknown. In `car-v11-steerslip` the average is 0.53 in the warm-up laps and 0.88 to 0.95 in the learned laps.
- Laps do not get faster over a run, also when they are clean. See the open problem in section 5.

### The steering and slip settings

In `src/sit_lmpc/adapters/ros_car.py`, test in `tests/unit/test_car_steering.py`. Both are off by default:

- `simulation.car.steering_ramp`: the steering is sent in small steps over each 0.1 s, as the model assumes, and the angle acting now is the one
  sent 200 ms ago.
- `simulation.car.tyre_slip`: slip from speed, turn rate and tyre grip, also when the old position is moved forward.

### Runs

| Run | Settings | Result |
|---|---|---|
| `car-v11-slowfirst`, `2`, `3` | speed limit only | 8, 10 and 10 of 10 learned laps; 3, 5 and 4 laps without a hard hit; median lap 17.7, 17.1, 17.0 s |
| `car-v11-steerslip` | plus `steering_ramp` and `tyre_slip` | **10 of 10 learned laps, all 10 without a hard hit**; median 17.0 s, best 15.8 s |
| `car-v11-steerslip2` | the same, repeat | 10 of 10, all clean; median 17.9 s, best 16.2 s, slower from the 5th learned lap on |
| `car-bike-steerslip` | the same with the bicycle | 10 of 10, all clean; median 16.3 s, best 15.9 s |
| `car-v11-steerslip-wall10` | plus 10 cm to the wall (`wall_limit_margin: 0.10`) | **not valid**: the simulator of the run before was still running, two simulators sent positions at the same time. Do not use its numbers |

## 5. The plan, in order

Overview on 3 December. Everything marked "ask" needs a yes from the owner first.

| When | What | State |
|---|---|---|
| 3 December | Settings chosen, grip-drop runs, memory test, slow bicycle car settings checked in the simulator | done |
| 3 to 4 December | Car, steps 1 to 7 of `docs/CAR_RUNBOOK.md` ("Start here"): sensors, planning time on the Jetson, wheels off the ground, slow bicycle laps | next, the owner drives |
| 4 to 5 December | Car: faster bicycle laps (the baseline), then v11 at the same speed | after clean slow laps |
| night of 3 December | Simulator: repeat both grip-drop runs, one run each so far | done, see below |
| 6 December, evening | Decide the demo: v11 on the car, or the bicycle on the car and v11 in the simulator | proposed, ask |
| 6 to 7 December | Car: a change in the middle of a run (added weight or a slippery patch), both models | only if both models drive clean laps |
| 8 to 9 December | Final recordings and slides | step 5 |
| 10 December | Presentation | |

**Repeat of the grip-drop runs, done** (`car-v11-grip07c2`, `car-bike-grip07c2`, details in `docs/ABLATIONS.md`, D10). Median after the drop: v11 17.5 and 16.0 s,
bicycle 19.0 and 19.3 s. v11 had no hard wall hit, the bicycle one, in the first lap after the drop. In the repeat v11 is within 5% of its final lap time
from the first lap after the drop. This is the main simulator result for the presentation, shown by videos 22 (v11) and 23 (bicycle).
The memory test was repeated on the v11 repeat too (D11): v11's better prediction after the drop and the memory swap hold in both runs. The classifier
(graph 3) gives many false alarms on runs with normal grip, so use graphs 1 and 2 as the evidence.

**Slippery patch, done** (D12 in `docs/ABLATIONS.md`): grip 0.6 on one corner from attempt 9. Both models slide off on the patch again and again and
neither slows down: v11 finished 9 and 0 of 22 laps with the patch, the bicycle 12 and 5. Do not
claim adaptation to a local patch; the grip drop over the whole track (D10) is the result to show.

**Spielberg runs, started 3 December 05:50** (the laptop had to be shut down about 2 hours later, so not all may be done). Lockstep simulator,
10 m/s cap, 25 attempts, change after 8 finished laps: grip drop 0.7 (`spielberg-grip-drop-lap8`) and patch 0.6 at 85 to 115 m (`spielberg-patch-lap8`).
v11 config `configs/demo/v11-cap10-laps-ours.yaml` (our settings: `rssm_state: false`, `rssm_low_speed: [3, 4]`), bicycle `configs/demo/bicycle-cap10-laps.yaml`.
The first bicycle run of each condition is the teammate's (`demo-final-bicycle-laps-{none,gripdrop,patch}-s1` on branch `demo-spielberg-results`,
`docs/DEMO_SPIELBERG_NOTES.md` there, stage D: grip drop 7 of 17 crashed, patch 12 of 17). Order of our runs, each committed when done:
`sp-v11-{patch,gripdrop,none}-s1`, then seed 2 of v11 and bicycle (list in `tools/car-matched-runs/spielberg_list.txt`). A run that is in
`results/Spielberg/` without a `[finish]` line in its log was cut off; run it again with `scripts/run_demo_batch.sh` and a one-line list.
**All 9 done; results in `docs/ABLATIONS.md`, D13.** After a change v11 finished 66 of 68 laps, the bicycle 24 of 68; with no change v11 crashed 6 of 34 times, the bicycle never. This is the main simulator result. Videos not made yet.

**Suite with v11's correction on from 1 m/s, done 4 December 21:31** (`tools/car-matched-runs/suite_on.sh`; details and table in
`docs/ABLATIONS.md`, D15). All 12 runs finished. Best v11 so far: Levine patch 25 of 44 laps after the patch (November v11 9, bicycle 17), Levine
no change medians 15.8 and 16.3 s, Spielberg 66 of 66 laps after a change. Spielberg with no change still crashes (25 of 31). The car v11 configs
now use `rssm_low_speed: [0.8, 1.2]`. Videos of these runs not made yet.

**Safe set tagged by v11's memory, 7 December** (`docs/ABLATIONS.md`, D16 and D17). Built and run once per condition on Levine (car-matched).
Patch: 18 of 22 laps after the patch (v11 without tagging 13 and 12, bicycle 12 and 5), but about 10% slower; grip drop 22 of 22, median
16.7 s; no change 10 of 10, 16.5 s. Committed with crash-limit rule v1 (every crash lowers the limit; the owner's choice); `memory_tag: true` turns it on. Car-matched runs must run without live Foxglove (it starved the planner).

**Summary figure for the slides:** `results/summary/v11-vs-bicycle-changes.png` (and `.svg`), made by `results/summary/make_summary.py`
from the run data: laps finished after a change for both models on Spielberg and Levine, and the lap time after the grip drop. To add later:
the teammate's lap-time-by-attempt videos (`results/videos-spielberg/`) and Foxglove recordings of the Spielberg patch (v11 and bicycle).
Newer figures with three models (bicycle, v11 November, v11 now), kept next to the old one to show progress: `results/summary/progress-*-dec.png`
from `results/summary/make_progress.py` (laps finished, lap time per lap, success measures; D15).

**The real car, 7 and 8 December** (`docs/ABLATIONS.md`, D18). On the Jetson the bicycle drives clean learned laps with 20 cm to the walls,
but v11's planning step takes 91 to 98 ms in a real run and most commands come late. So the planner now runs on the laptop
(`configs/car/levine-bicycle-laptop.yaml`, `levine-v11-laptop.yaml`; car stack only on the Jetson). How to run it:
- Laptop as the Wi-Fi access point (`nmcli connection up Hotspot`, the Jetson joins `sitlmpc` and gets 10.42.0.179, `ssh jetson`), phone
  tethered over USB for internet. Keep the laptop near the car (dead spots behind the walls) and on power (battery triples the planning time).
- On the laptop: `source /opt/ros/jazzy/setup.bash; export ROS_DOMAIN_ID=8 PYTHONPATH=$PWD/src:$PYTHONPATH XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
  OPENBLAS_NUM_THREADS=1`, then `~/sim_ws/.venv/bin/python -m sit_lmpc.cli.racecar --config configs/car/levine-v11-laptop.yaml`. Keep
  `$PYTHONPATH` in the export, or ROS (`rclpy`) is not found.
- The car steers about 1.3 times the command: `simulation.car.steering_scale` 1.3 (bicycle), 1.5 for v11 (v11 also expects a slower steering
  response than the car has).
- Result: v11 3 learned laps at 27.6 s median (spread 0.2 s, 10% faster than its warm-up), bicycle 4 at 28.8 s (spread 5.0 s, 5%).

**The real car at 4 m/s, 9 December** (`docs/ABLATIONS.md`, D19). Configs `configs/car/levine-*-laptop-4.yaml`: cap 4 m/s, warm-up at 2 m/s,
bicycle grip fixed at 0.6. Both models learn from the same 3 warm-up laps: start the bicycle from scratch, then start v11 with
`--resume <bicycle run>/checkpoints/trial-000003`. Bicycle 6 of 14 learned attempts finished (median 24.1 s), v11 5 of 17 (25.4 s); warm-up
33.9 s. Both slide off the outside of the first left corner; after four slides there v11 slowed down in that corner for three attempts,
the bicycle never did (`results/summary/car-corner-speed-v11-vs-bicycle.png`). Camera: record the colour image on the Jetson
(`rs_launch.py ... enable_color:=true rgb_camera.color_profile:=640,480,15`, `ros2 bag record -o ~/camera_bags/levine-<time>
/camera/camera/color/image_raw /camera/camera/color/camera_info /pf/pose/odom /drive /tf /tf_static`), turn the bag into frames on the Jetson
(`~/bag_to_frames.py <bag> <out>`), copy the frames over and run `~/sim_ws/keep/fix-runs/camera_video.py <out.mp4> <profile>`; it follows the
timeline of `scripts/render_setup_video.py` frame for frame, so map and camera videos play in sync. Videos 6 to 11 in `results/videos-car/`.
Memory tags on the car: crash limits now apply from the first crash and the tag state is kept through checkpoints (`82e5201c`,
`fe307cc3`); both tagged Levine runs of that night are invalid (lost tags after a restart, 8% battery).

**A new track, 10 December** (`docs/ABLATIONS.md`, D20). `tracks/newtrack`, a tight 21 m loop; configs `configs/car/newtrack-*.yaml`. A new map:
SLAM, save into `particle_filter/maps`, set `map:` in `particle_filter/config/localize.yaml` and rebuild the package, record one slow lap of
`/pf/pose/odom`, then `bag_to_path.py`, `margin_raceline.py --max-offset 0.2` and `make_track.py` (it prints `planner.half_width`).
Results at 2.5 m/s: bicycle 17 of 17 (median 9.9 s), v11 7 of 15, v11 with memory tags 11 of 17. v11 drives mostly below the speeds it was
trained on here, so the plain bicycle model does better. Steering scale 1.3 for both models on this floor.
Before more driving: `simulation.car.odom_timeout` in `src/sit_lmpc/config/default.yaml` was raised to 3.3 s locally and not committed; put it
back to 0.3.

**Jetson planning time, 3 December** (bringup, particle filter and camera running; `jetson_check.sh`, 150 steps). Target: p95 under 90 ms.

| Config | p50 | p95 |
|---|---|---|
| old `levine-bicycle-centre` | 58.8 ms | 73.0 ms |
| `levine-bicycle-fixed` | 71.6 to 75.2 ms | 87.5 to 89.0 ms |
| the same, each setting off on its own: `plan_log`, `value_source: network`, `wall_limit_margin`, `final_pick: lambda` | 67 to 74 ms | 82 to 89 ms |
| `levine-bicycle-fixed-fast` (after the fix `4577cd84`) | 92.8 to 94.0 ms | 108.5 to 109.0 ms |
| the same without `first_lap_speed` | 73.8 ms | 88.9 ms |
| `levine-v11-fixed` | 92.4 ms | 105.0 ms |
| `levine-v11-fixed-fast` | 102.9 ms | 117.3 ms |

- `first_lap_speed` costs about 20 ms per step on the Jetson, also after `4577cd84`: every extra cost term goes through code that runs step by step
  (`safety_activity` and the sum before it in `planners/lmppi.py`). The other December settings cost 1 to 5 ms each, about the noise of the check.
- Decided by the owner on 3 December: the fast configs no longer have `first_lap_speed`; they run in two parts, `levine-*-fixed-start.yaml`
  (3.7 m/s) until two learned laps are done, then `--resume` with `levine-*-fixed-fast.yaml` (runbook steps 9 and 10).
- v11 stays about 15 ms over the bicycle (p95 about 105 ms slow). Decided: first a car-matched simulator run at the Jetson's planning time
  (`car-v11-jetsontime`, `EXTRA_PLAN_DELAY` 0.066 instead of 0.057, 3 December), then drive v11 only if it works there.
  **Done:** planning time p50 92 ms, p95 96 ms (Jetson: 92 and 105 ms), 334 of 2202 steps over 100 ms; 10 of 10 learned laps, no hard wall hit,
  median 16.8 s (the two earlier v11 runs at 57 ms: 17.0 and 17.9 s). So v11 copes with the Jetson's planning time in the simulator; the
  Jetson's slowest steps are longer than the simulator's, so watch `overruns` on the car.
- Sensor check (`car_check.py`, wheel speed ratio) not done yet: it needs the car in Levine. The particle filter's map is back on
  `levine_self_again`; its new version publishes the rear-axle pose (the old one the LiDAR's, 0.27 m ahead) stamped with the odometry time, so
  `pose_lag: 0.08` may now be too large: measure it from the first slow run's recording.

The biggest risk is the planning time on the Jetson: 94.5 ms (bicycle) and 95 to 97 ms (v11) at the 95th percentile in the earlier check, the target is
under 90 ms.

Cleanup: reviewed on 3 December. The owner decided to delete nothing for now, including the old recordings in `results/dryrun/*/bag`.

### Step 1: pick the settings (done on 3 December)

Done: the comparison above (details in `docs/ABLATIONS.md`, D9). The steering and slip changes work as designed.

The repeat and the bicycle run are done too. All 30 learned laps of the three runs are clean.

Settings for the next runs, both models: 3.7 m/s limit for the first two learned laps, `steering_ramp: true`, `tyre_slip: true`, 5 cm to the wall.
Configs: `car-v11-steerslip.yaml` and `car-bike-steerslip.yaml`. The 10 cm gap is only worth testing if wall hits come back.

Be honest about this in the presentation: at normal grip the bicycle is faster than v11 (16.3 s against 16.9 and 18.1 s, median after the limit).
v11 has to show its value after a change, that is step 3.

Lead, not proven: v11's laps are slower when it believes the grip is lower, in all five runs, although the true grip never changed
(`docs/ABLATIONS.md`, D9). It is open which one causes the other.

### Step 2: the grip graph in the videos

**Done**, video 13 is rendered again with it. In `scripts/render_setup_video.py`, only for runs with a grip change: a second graph under the lap times with

- the actual grip: 1.05, then the new value (`grip_changes()` already reads it from `<run>.conditions.jsonl`),
- bicycle: a flat line at 1.05, "grip used by the model",
- v11: the average of `encoder_grip.npy` per attempt, "grip readout (one small output of v11)". Do not call it "used" or "believed": the planner
  uses the memory, not this number.

Videos 20 and 21 (the grip-drop runs) show it. Video 12 stays as it is, because the grip never dropped in that run.

### Step 3: adaptation in the simulator (4 to 6 December)

This is the main result of the project. Ask before starting.

**First runs done** (`car-v11-grip07c`, `car-bike-grip07c`, details in `docs/ABLATIONS.md`, D10). Both finished 30 of 30 laps without a hard wall hit.
After the drop v11 is faster: median 17.5 s against 19.0 s, faster on 18 of 22 laps. The repeat confirms it, more clearly (overview above). Open after the first pair:

- Neither model settles on a lap time after the drop, so "laps until within 5%" cannot be measured yet. v11 ends at 19.0 s, the bicycle at 18.1 s.
- v11's grip number misses the drop: 0.83 to 0.93, the true grip is 0.7. But its memory does carry the change (next paragraph).
- Two runs per model now. In the repeat v11 does settle (15.9 s); why the first v11 run slows down at the end is unknown.

**Good result for the presentation** (`docs/ABLATIONS.md`, D11, figure `results/memory-adaptation/v11-memory-grip-drop.png`): v11 adapts inside its
memory. Its 1 s prediction error in turns grows by 19% after the drop, the fixed bicycle's by 75%. With the memory of a lap from the wrong side of the
drop it predicts worse in 21 of 22 laps, and in runs without a change the same swap makes no difference. The scripts are also in
`results/memory-adaptation/`: `extract_sim.py` on the run, then `memtest.py <K> <run>`, then `memfig.py <K> <out.png>`.
`memfig.py` also needs the two runs without a change, `car-v11-steerslip` and `car-v11-steerslip2`. Its optional third argument is the grip-drop run
(default `car-v11-grip07c`). `memcross.py <K> <run a> <run b>` trains the classifier on one grip-drop run and tests it on the other.

The owner decided on 3 December to start on the car first. The slowdown is an open problem (next heading).

What the test is:

1. The configs extend the two above with `odom_timeout: 5.0`. Grip 1.05 to 0.7 after 8 finished laps (`configs/levine/scenario-grip07-lap8.yaml`,
   `change_chain.sh`). The script stops after 30 attempts.
2. Measure for each model: lap times before and after the drop, the best lap time it finally reaches on the new grip, the number of laps until it
   is back within 5% of that, and the wall hits after the drop.
3. Compare v11's grip estimate with the true grip.
4. The tyre slip formula assumes normal grip, so it is off after the drop. Run `slipcmp.py` on the v11 run and look at the laps after the drop. If
   v11's own slip is better there, propose taking only the slip from v11 and keeping the measured speed and turn rate.
5. If there is time: a slippery patch (`configs/levine/scenario-patch06-lap8.yaml`) and added weight.

If v11 is not better than the bicycle after the drop, report that honestly and look for the reason before any new run: is the grip estimate wrong,
does the correction point the right way, does the planner stay close to old laps that are now too fast?

### Open problem: laps get slower over a run

Not urgent for the first car runs, because the laps are clean and stable. It is needed for one success number, "back within 5% after a change",
which has no meaning while lap times drift.

- It happens with both models, with and without a grip change. The time is lost in certain places, not evenly. In v11's worst lap (lap 28 of
  `car-v11-grip07c`, 24.2 s) the car drives at about 1 m/s from 50 to 56 m, on a straight.
- The safety limits do not force this: more than 250 of the 256 candidate plans are allowed there in most steps.
- Lead for v11, not proven: the final pick takes the lowest clearance cost (from v11's predicted LiDAR) first and uses the expected time only between
  exact ties. Without that cost it would pick another plan in 70 to 98% of the steps. The share goes with the lap time in `car-v11-steerslip2` (rank
  correlation 0.78) but only weakly in `car-v11-grip07c` (0.31).
- The bicycle has no clearance cost and also slows down, so there is a second cause. Next thing to check: what the saved value functions
  (`checkpoints/trial-*/value_model`) say about slow and fast speeds at the same place, and which stored laps the planner uses there.
- Scripts in `~/sim_ws/keep/fix-runs/`: `slowdown.py <run>` (where each lap loses time), `picks.py <run>` (which plans were picked).

### Step 4: the real car (5 to 7 December)

Ask before every step that touches the car.

1. Offline check, done on the four recordings of 28 and 29 November (`realslip.py`): the angle between heading and motion grows with the turn rate but
   not with the speed, about 0.1 s times the turn rate in all four. That is the particle filter giving its position about 0.1 s later than its
   heading, not tyre slide. So these recordings can neither confirm nor reject the tyre number in `tyre_slip`. At 2.5 m/s it changes the slip by only a
   few hundredths of a radian. The steering delay on the car is 180 to 195 ms (earlier check), which fits the assumed 200 ms.
2. Check that the wheel speed still reads 5% high with the current particle filter.
3. Planning time of the current settings on the Jetson. The loop has 100 ms.
4. Short slow runs, then learned laps with the bicycle, then v11 with `rssm_delay_steps: 3`.

Slow bicycle settings in the simulator (`car-bike-slow`, 3 December, one run): the 2.5 m/s limit, 10 cm wall distance and timing fixes of
`configs/car/levine-bicycle-fixed.yaml`. All 13 laps finished (3 warm-up, 10 learned), no hard wall hit, learned laps 25.6 to 28.3 s (median 27.4 s),
smallest gap between body and wall in the three corners 13 cm. Learned laps do not get faster here either. Two differences from the car config:
the map, and the track-wide limit, which is 0.47 m from the centreline in the simulator and 0.62 m on the car (the 10 cm to the real wall holds
in both). So the car may drive wider than in this run. The slow v11 config and both fast car configs have not been run in the simulator.

**Fallback, proposed and not yet confirmed by the owner:** if v11 is not stable in the simulator by the evening of 6 December, the car demo uses the
bicycle and v11 is shown in the simulator.

### Step 5: final recordings and slides (8 and 9 December)

- Simulator: no change, change after some laps, slippery patch, each with both models. Graph videos, plus Foxglove recordings. Foxglove only for
  these final ones.
- Car: at least one full demo of the method.
- Slides: problem, method, results against the bicycle, demos, challenges, and the ablations from `docs/ABLATIONS.md`.

### Later, if there is time

- Why laps do not get faster over a run.
- Keep v11's memory from one attempt to the next. Now it is cleared at the start of every attempt (`rssm_filter.reset()` in
  `src/sit_lmpc/experiments/runner.py`, three places). Small change behind a config switch, off by default. v11 was trained on 4 s windows that start
  empty, so check its predictions over long stretches first. Could help the reach goal "recovery within one lap from memory alone"; probably little
  help on the patch, because the memory holds the last seconds, not places.
- Learn from failed attempts: slow down near where an attempt failed (like the speed reaction of entries 39 to 41 in `EXPERIMENTS.md`). This is
  what the patch (D12) needs. Larger, needs tuning; probably too much before 10 December.
- Walls from the live LiDAR scan instead of the world model's predicted scan. Postponed by the owner, to be discussed.
- The ablations in sections A and B of `docs/ABLATIONS.md` with 3 seeds.

## 6. The teammate's runs on the Spielberg track

Their setup has no delay, so the timing problems here do not explain their results (3 seeds, 10 m/s cap, warm-up lap 38.30 s):
bicycle 37.1 s; v11 38.26 s with 5 crashes in 30 laps. Suggested to them, result not known: one v11 seed with the correction off, one with
`rssm_state: false`, one with both. The bicycle is ready to record there, v11 is not.

## 7. How the main problems were found

Useful for the "challenges" part of the presentation. These came from questions the owner asked.

| Question | What it led to |
|---|---|
| Is the 200 ms delay missing in the safe set? (why laps got slower) | The safe set was right, but the check showed that the speed command was built from the old speed, so the car got about 60% of the planned acceleration. With the change 92%, and the laps no longer got slower in that setup (D3). The real car's speed command is not delayed, so the car does not use this setting (D4) |
| 9 of 10 and then 0 of 17 with the same settings cannot be chance, check the reasoning | The attempts of a run depend on each other: until the first learned lap finishes, every attempt starts from the same 3 warm-up laps (D6). This led to the speed limit on the first learned laps (D7) |
| Why not keep only the newest message in the sensor queues? | The turn rate the planner used was about 150 ms old. With queue 1, and 8 for the gyro, 20 ms. Not enough alone, but needed for the timing fix (D) |
| Check the car recordings for old states and IMU lag first | Led to the timing fix (`docs/CAR_LOG.md` on `irl-world-model`, section 17) |
| Use the recording with the new particle filter from the car | Part of the data for the simulator matched to the car (D4) |
| Did v11 not take in the grip change in h and s? | Entry 32 of `EXPERIMENTS.md`, and the memory test that shows it (D11) |

## 8. Mistakes already made, do not repeat

- Reading one good run as proof. The same v11 settings gave 9 of 10, 5 of 10 and 0 of 17.
- Counting a finished lap as a good lap. Always run `touch.py`.
- Comparing a plan with our own later state estimate. Both can be wrong in the same way. Use the true pose (`truth.py`).
- Starting many renders in parallel: the memory filled up and VS Code was killed.
- `pkill -f <name>` also kills the shell it is typed in. Stop the systemd unit instead: `systemctl --user stop <unit>`.
- Editing the code while a queue of runs is going: the next run in the queue loads the changed code.
- Starting a car-like run from saved laps (`quick_load`) does not work yet: "learned controller requires a completed value snapshot".
- Leaving an old simulator running: the next run then gets positions from two cars. Both run scripts now refuse to start in that case. Check with
  `ros2 bag info` on the recording: `pf_odom` must come about 250 times per second, not 500.
