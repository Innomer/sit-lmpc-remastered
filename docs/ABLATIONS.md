# Ablations

What each part of the method does, measured in simulation. Learned laps only (warm-up laps not counted). Unless a
row says otherwise it is one run with one seed, so small differences mean nothing yet.
Sections A and B use seed 1. The car-like runs (C and D) each drew their own random seed and run in real time, so
those pairs differ in the named setting and in chance.

## A. Planner parts, Levine, no delay

Bicycle, value pick, 7 m/s cap, full steering, 1024 plans per step, sim waits for the planner, seed 1, 10 learned
attempts. Warm-up laps 9.7 s. Each row adds or swaps one part.

| Value score | Track limit | Run | Laps | Lap times | Nearest wall on laps | Failures |
|---|---|---|---|---|---|---|
| network alone | fixed 0.47 m | `step1` | 3/10 | 10.9, 11.9, 14.6 s | 0.07 m | 7 stalls |
| stored laps alone | fixed 0.47 m | `fix1`* | 5/10 | 11.2 to 10.5 s | 0.05 m | 5 wall hits (door corner) |
| stored laps alone | real walls, 0.05 m margin | `fix2`* | 9/10 | 10.4 to 11.0 s | 0.05 m | 1 stall |
| stored laps + learned correction | real walls, 0.05 m margin | `fix3`* | 10/10 | 10.7 to 11.7 s | 0.15 m | none |

\* Raw data lost in a reboot; the numbers were recorded before that. To be rerun with 3 seeds.

- The network alone scored going faster as worse at 99% of places, which is what stalled the car.
- The real wall limits removed the door-corner hits.
- The learned correction did not make laps faster; the run with it had no failures and kept more distance.
- Learned laps are still slower than the warm-up in every row.

## B. Motion model, same planner as the last row of A

| Model | Run | Laps | Lap times, first and last | Nearest wall on laps | No legal plan | Failures |
|---|---|---|---|---|---|---|
| bicycle | `fix3`* | 10/10 | 11.4, 11.1 s | 0.15 m | not noted | none |
| v11, correction fully on | `fix4` | 10/10 | 10.8, 12.4 s | 0.05 m | 3.3% of steps | none |
| v11, correction off below 3 m/s, full above 4 | `fix5` | 8/10 | 11.1, 11.7 s | 0.05 m | 3.6% of steps | 2 wall hits |

Only 4 to 7% of the steps were below 3 m/s, so this says little about the low-speed setting.

## C. v11's correction at low speed, Levine, car-like, 2.5 m/s cap

Real time, 0.2 s command delay, steering limit 0.24 rad, 256 plans per step, lambda pick, network value.

| v11's correction | Run | Laps | No legal plan |
|---|---|---|---|
| blended in from 0.8 to 1.2 m/s | `pick-v11-lambda` | 2/10 | 21.8% of steps |
| blended in from 3 to 4 m/s (so off in this run) | `pick-v11-nocorr` | 10/10 | 1.5% of steps |

The learned correction causes v11's bad plans at low speed. The bicycle did 10/10 here (`pick-bike-lambda`).

**Again with the December settings (4 December).** Car-matched Levine, 2.5 m/s cap, the settings of D9 and `levine-bicycle-fixed.yaml`
(steering ramp, tyre slip, memory timing, value pick, 10 cm to the wall), correction on from 1 m/s (`rssm_low_speed [0.8, 1.2]`); every learned
step was above 1.2 m/s, so the correction was fully on throughout. One run each.

| Model | Run | Learned laps | Hard wall hits | Median lap | Best lap |
|---|---|---|---|---|---|
| v11 | `car-v11-slow-on` | 10 of 10 | 0 | 26.0 s | 25.7 s |
| v13 (v11 fine-tuned with slow data, 30 Nov) | `car-v13-slow-on` | 10 of 10 | 0 | 26.9 s | 25.9 s |
| bicycle (`car-bike-slow`, 3 December) | | 10 of 10 | 0 | 27.4 s | 25.6 s |

- **The low-speed problem of the first table is gone with the December fixes:** v11 with its correction on drives 10 of 10 clean laps at
  2.5 m/s and is the fastest of the three. The cause of the 2 of 10 above was not the correction alone but its mix with the timing problems fixed
  in D4 to D9. So `rssm_low_speed [3, 4]` in the car configs is no longer needed at this speed.
- v13's slow training data brings nothing here; v11 stays the model.
- The training data still has almost no driving below 1.5 m/s (0.7% of v11's data, bucket table in `DATA_DISTRIBUTIONS.md`), and the car launches and
  stops at those speeds. The runs above never went below 1.2 m/s in learned steps, so this is not tested by them.

## D. The planner parts of A on the car-like setup, up to 7 m/s

Real time, 0.2 s command delay, steering limit 0.24 rad, 256 plans per step, value pick, 4 m/s warm-up (18.1 s).

| Model | Value score and limit | Timing fix | Run | Laps | Failures |
|---|---|---|---|---|---|
| bicycle | network alone, fixed limit | off | `step4` | 3/10 | 7 out of bounds |
| bicycle | stored laps + correction, real walls | off | `car-bike` | 0/4 | 2 out of bounds, 1 stall, 1 planner error (run ended) |
| v11, correction off below 3 m/s | stored laps + correction, real walls | off | `car-v11` | 0/3 | 1 out of bounds, 1 wall hit, 1 planner error (run ended) |
| bicycle | stored laps + correction, real walls | on | `car-bike-timing` | 0/10 | 10 out of bounds |
| bicycle, short sensor queues | stored laps + correction, real walls | off | `car-bike-queue` | 0/10 | 8 out of bounds, 2 wall hits |
| bicycle, short sensor queues | stored laps + correction, real walls | on | `car-bike-queue-timing` | 1/10 (17.0 s, touched a wall) | 9 out of bounds |

- The parts that fixed the no-delay setup do not fix this one. Whether they make it worse cannot be told from one run
  each.
- A and D are not a clean test of the delay: steering limit, plans per step, warm-up and real time also differ. The
  timing-fix row changes only the timing.
- Stale gyro in the runs without short queues: compared with the recorded bag, the turning rate the planner used was 150
  to 170 ms old in learned steps and 20 to 60 ms old in warm-up steps (`step4`, `car-bike`, `car-bike-timing`). Sensor
  messages queued up while the planner computed. `simulation.car.imu_queue: 8` (newest pose, speed and scan, at most 8
  gyro messages) brings it to 20 ms. Section C was also run with the long queues and should be repeated.
- Short queues alone do not make the car finish. With the timing fix as well, the typical sideways prediction error
  after 0.5 s at 3.5 to 4.5 m/s falls from 23 to 12 cm, 8 of the 10 attempts get past 40 m (with short queues alone
  none did), and the one finished lap is faster than the warm-up (17.0 against 18.1 s).
- The remaining failures are in two corners (about 17 and 42 to 46 m), mostly with about 250 of 256 plans still legal
  until the last few steps. This setup allows the body up to 0.57 m from the centre line, the no-delay one 0.47 m.
- The planner error is "not enough local safe-set points for learned control", raised once the car has stopped; it
  ends the run, so the last two runs have fewer than 10 attempts.

### D2. What stops the car-like setup from working (bicycle)

All rows: car-like steering and acceleration limits, 256 plans per step, stored laps + correction, real walls, track limit
0.47 m, warm-up 18.1 s. The first two rows started from the third row's warm-up laps and do not stop between laps (the
others stop after every lap), so their lap times are not directly comparable with the others.

| Timing | Sensors | Run | Learned laps | Laps without wall contact | Lap times | No legal plan |
|---|---|---|---|---|---|---|
| no delay, sim waits for the planner | exact | `carset-nodelay2` | 13/13 | 13 | 13.4 to 12.2 s | 0% |
| 200 ms command delay, sim waits | exact | `carset-delay200` | 13/13 | 13 | 13.2 to 12.8 s | 0.1% |
| real time: 200 ms, planning time, pose age; short queues + timing fix | simulated noise and scale errors | `car-bike-limit` | 5/10 | 1 | 15.1 to 18.4 s | 25% |
| same as the row above | no noise or scale errors | `car-bike-clean` | 10/10 | 5 | 16.0 to 20.0 s | 5% |

- The track limit (0.57 to 0.47 m) took the run with normal sensors from 1/10 (`car-bike-queue-timing`) to 5/10.
- The steering limit, the slower steering and 256 plans are enough when timing and sensors are exact.
- Removing the sensor errors takes the real-time run from 5/10 to 10/10. Which error matters is not known yet (pose
  noise 2 cm and 0.01 rad, wheel speed 3% high, gyro scale, bias and noise).
- The laps of `car-bike-clean` get slower from lap to lap, also at the end of the lap (4.4 to 2.7 m/s over the last 6 m).
  Explained in D3.
- `carset-nodelay` is a failed try: its own warm-up hit the wall, the planner never drove.

### D3. Why the laps got slower (bicycle, exact sensors)

Both rows are `car-bike-clean` with one change.

| Change | Run | Learned laps | Laps without wall contact | Lap times |
|---|---|---|---|---|
| two laps per stop | `car-bike-pairs` | 11 of 12 attempts finished | not counted | second laps 16.3, 18.1, 19.9, 19.0, 18.7 s |
| speed command built from the predicted speed, separate braking factor | `car-bike-speedcmd` | 10/10 | 3 | 15.8 to 16.2 s, no slowdown |

- Stopping after every lap is not the cause: with two laps per stop the laps still get slower.
- The cause is the speed command. It was built from the current speed but acted 200 ms later, and the simulator brakes
  about 4 times as strongly as it accelerates. The car got about 60% of the planned acceleration; with the change, 92%.
- The laps are steady but do not improve from lap to lap, and 7 of 10 touch a wall. Open.
- Settings: `simulation.car.speed_from_prediction: true`, `speed_horizon: 0.26`, `brake_horizon: 0.12`. They are right only
  where the speed command is delayed, which the car's is not (D4), so they must not be used on the car.

### D4. What the real car does, and a simulator matched to it

Measured from the recorded car bags:

| | Real car | Simulator in D to D3 |
|---|---|---|
| Steering delay | about 190 ms | 200 ms |
| Speed command delay | about 0 ms (clear in 3 of 4 bags) | 200 ms |
| Speed response, speeding up / braking | 8 to 10 per second, both | 4.8 / about 19 per second |
| Wheel speed | 4 to 6% high (old particle filter as reference) | 3% high, exact in the runs with exact sensors |
| Gyro | scale within about 1.5%, drift about 0.002 rad/s | scale 1% high, bias 0.01 rad/s, or exact |
| Position noise | about 0.9 cm sideways, 2.0 cm along (new particle filter) | 2 cm, or none |
| Position age | 70 to 80 ms (old particle filter) | 50 ms |

Not measured yet: wheel speed against the new particle filter, and the RealSense gyro.

Matched simulator:
- Steering delayed by 200 ms, speed not (`SPEED_DELAY=0`).
- The same speed response of 9 per second for speeding up and braking (`SPEED_GAIN=9`, `scripts/car_speed_bridge.py`).
- Speed commands are followed in wheel speed, as the motor controller does. The normal bridge follows them in true speed, so
  with a wheel speed that reads high, "keep this speed" made the simulated car speed up.
- Wheel speed 5% high, position noise 1 cm and 0.01 rad, position 80 ms old, gyro bias 0.002 rad/s.

Planner side: `simulation.car.hold_acceleration: true` sends each planned acceleration 200 ms after its steering, so both act
together as the planner assumes; `speed_horizon: 0.17` fits the response of 9 per second.

Results (track limit 0.47 m, short queues, timing fix; one run each):

| Model | Run | Warm-up | Learned laps | Laps without wall contact | Lap times | No legal plan |
|---|---|---|---|---|---|---|
| bicycle | `car-bike-matched` | 18.7 s | 6/10 | 1 | 17.2, 18.2, 18.1, 17.1, 19.7, 19.1 s | 20% |
| bicycle, wheel speed corrected | `car-bike-wheel` | 17.9 s | 8/10 | 1 | 15.6, 15.2, 15.9, 16.6, 16.7, 17.3, 17.2, 17.2 s | 15% |
| v11, correction off below 3 m/s | `car-v11-matched` | 18.7 s | 0/1, planner error (run ended) | | | |
| v11, wheel speed corrected, planner error fixed | `car-v11-wheel` | 18.0 s | 0/10 | 0 | none | 27% |
| v11 as the row above, learned correction off (`rssm_low_speed: [50, 60]`) | `car-v11-nocorr` | 17.9 s | 10/10 | 3 | 14.7, 15.2, 16.9, 16.2, 16.8, 17.1, 17.0, 18.4, 17.3, 17.1 s | 8% |
| v11, correction on, memory timing fixed (`rssm_delay_steps: 3`, D5) | `car-v11-memfix` | 17.8 s | 9/10 | 3 | 15.7, 15.8, 16.7, 16.5, 16.2, 16.5, 15.8, 15.9, 17.1 s | 14% |

- Bicycle failures: 2 out of bounds just after the start (10 and 14 m, 4.6 m/s), 2 wall hits (40 and 48 m).
- v11: on its first learned attempt the car swayed more and more for about 2.5 s, hit the wall at 8 m and 4 m/s, and the
  planner error from D ended the run. One attempt says little about v11 itself.
- The held acceleration works: the car gets 108% of the planned acceleration (`car-bike-limit` 67%).
- Wheel speed correction (`simulation.car.wheel_speed_scale: 1.05`: measured speeds divided by it, speed commands multiplied
  by it): the prediction error along the track after 0.5 s at 3.5 to 4.5 m/s falls from 9 to 4 cm (1 cm with exact sensors),
  and every finished lap beats its warm-up. The sideways error hardly changes (12 to 11 cm; 9 cm with exact sensors).
- Still open with the correction: 2 attempts left the track at 14 and 18 m after growing side-to-side swings, only 1 lap had no
  wall contact, and the laps got slower from 15.2 to 17.3 s.
- v11 with the correction: all 10 attempts left the track after 2.4 to 4.1 s, at 9 to 14 m and 3.6 to 4.7 m/s, with the same
  growing side-to-side swings as the bicycle's failures.
- The assumed start state is not the cause: in both models it matches the measured position 280 ms later to about 2 cm
  sideways and 1 degree (median, first 4 s of learned driving).
- The plans are less accurate with v11: the path 0.5 s ahead is off sideways by 39 cm in the worst 10% of steps, against 21 cm
  for the bicycle (first 4 s), and the yaw rate by 0.18 against 0.08 rad/s (median). Later steps replan, so this also contains
  changes of plan, and a car that is already swinging is harder to predict. Cause of the swings: open.
- The planner error "not enough local safe-set points" now ends only the attempt (`no_safe_set`) instead of the run. Checked
  by forcing it once: the car stopped, restarted and drove on.

### D5. Why v11's correction fails on the car-like setup

**In simple words.** Imagine steering a car where the wheel reacts a third of a second late. v11 has a memory: it watches what
the car was told to do and what it did, and learns things like "this floor is slippery".

What was wrong:
1. It matched the wrong command to the wrong movement. We say "turn left", but the car only turns a third of a second later.
   v11 looked straight away, saw the car still going straight, and concluded that something was off with the car. So it
   corrected for a problem that was not there.
2. Its memory was about the wrong moment. The planner plans from where the car will be in about a third of a second, but the
   memory was about where the car is now.

The fix:
1. v11 compares the car's movement with the command from a third of a second ago, the one that caused it.
2. Before planning, it plays forward the commands that are sent but have not happened yet, so the memory matches the moment the
   plan starts.

**In detail.**

With the correction off v11 finishes 10/10 laps, with it on 0/10, so the correction causes the failures. Its memory (h, s) is
fed with the wrong timing when commands act late:
- each sensor reading is paired with the command just sent, which acts about 270 ms later, not with the one that caused it;
- the memory describes the car now, but the plans start about 280 ms ahead.

Offline test on the saved laps of `car-v11-nocorr` (1,521 starts, correction on everywhere, predictions with the driven commands
against the measured path, sideways error after 0.5 s, median / worst 10%):

| Memory | 1.5 to 3.5 m/s | above 3.5 m/s |
|---|---|---|
| correction off | 2.2 / 6 cm | 3.2 / 8 cm |
| correction on, as in the runs | 4.3 / 16 cm | 6.9 / 21 cm |
| commands shifted 3 steps | 4.7 / 16 cm | 7.1 / 21 cm |
| commands shifted 3 steps and memory moved forward to the start of the plan | 2.8 / 10 cm | 3.9 / 11 cm |

- Both changes together remove most of the extra error; shifting the commands alone does not help.

The fix: `planner.dynamics.rssm_delay_steps: 3` (0 = off, the default; car backend only). It feeds the memory the command that was
acting, 3 steps (0.3 s) back for 200 ms of delay plus about 72 ms of planning, and moves the memory forward through the commands
still waiting to act. With `rssm_parallel_filter` (on in the car configs) the memory is one more step old, which the fix also
makes up for. Same offline test, with the planner's own code and the parallel filter:

| `rssm_delay_steps` | 1.5 to 3.5 m/s | above 3.5 m/s |
|---|---|---|
| 0 (as in the runs) | 4.8 / 18 cm | 7.6 / 22 cm |
| 2 | 3.2 / 11 cm | 4.3 / 12 cm |
| **3** | 2.8 / 10 cm | 3.9 / 11 cm |
| 4 | 3.1 / 10 cm | 4.1 / 12 cm |

- Runs with the fix and the correction on (above 3 to 4 m/s), same driving settings each time: 9/10 (`car-v11-memfix`), 5/10
  (`car-v11-grip07`) and 0/17 (`car-v11-grip07b`) learned laps on normal grip, 14/37 in total. The fix is shown by the offline
  test above, not by the runs: see D6.
- **v11 on the car needs `rssm_delay_steps` on** (3 for 200 ms of delay plus about 75 ms of planning; it is off by default).
- The planner step gets a few ms longer with the fix (95th percentile 82 to 87 ms in the sim, both with the 57 ms added to
  mimic the Jetson). Not timed on the Jetson.
- The correction still does not beat the bicycle model here. With no change in grip or mass the simulator's car follows
  nearly the same equations as the bicycle model, so there is little to correct; the correction can only pay off after a change.

### D6. Why the same settings give 9/10 and 0/17

The attempts of a run are not independent. The stored laps and the value network only change after a finished lap, so until the
first learned lap finishes, every attempt starts from the same 3 warm-up laps. Matched simulator, wheel and no-wheel correction
together for the bicycle, normal grip:

| Model | Attempts before the first finished learned lap | Attempts after it |
|---|---|---|
| v11 with the memory fix (3 runs) | 2 of 21 finished | 12 of 16 |
| bicycle (3 runs, `car-bike-grip07b` up to its fourth learned attempt) | 3 of 8 finished | 12 of 16 |

- The hard step is the first learned lap. After it both models finish 12 of 16. A run that gets it early looks good, a run that
  does not repeats the same situation: the 0/17 is one bad start, not 17 separate failures.
- Not the cause: the planning time (82 to 84 ms in all three v11 runs), the start state (2 cm), the settings (same apart from
  the seed and a longer odometry timeout). The first value networks of seven runs mostly agree on which plans are better
  (median correlation 0.88) and their corrections are below about 0.1 s, so a random network is unlikely.
- Earlier comparisons must be read with this in mind: 0/10 for v11 without the fix and 10/10 without the correction are also one
  start each.
- The failures end at 9 to 18 m and around 40 m. D7 and D8 show why.

### D7. A speed limit on the first learned laps

Entry speed against crashes, all learned attempts of nine runs on the matched simulator (both models):

| Place | Slower entry | Faster entry |
|---|---|---|
| First corner, speed at 6 m | below 3.8 m/s: 5 of 38 crashed | above: 29 of 53 crashed |
| Later corner, speed at 38 m | below 4.3 m/s: 6 of 44 crashed | above: 8 of 13 crashed |

- Speed is not the only cause. The warm-up planner takes the first corner at about 4.0 m/s and finished all 27 laps, and before the
  first finished learned lap 5 of 8 slow entries still crashed.
- New planner setting `first_lap_speed: 3.7` (off by default): a cost on every plan faster than the limit until
  `first_lap_speed_laps: 2` learned laps have finished. Walls still count more. The 3.7 m/s plans still end near the stored laps.

v11 with the memory fix (`rssm_delay_steps: 3`), matched simulator, normal grip, otherwise the same settings:

| Run | Learned laps finished | Median lap | Best lap | Finished laps without a hard hit |
|---|---|---|---|---|
| no limit, `car-v11-memfix` | 9 of 10 | 16.2 s | 15.7 s | 5 |
| no limit, `car-v11-grip07` (grip never changed) | 5 of 10 | 15.7 s | 14.9 s | 2 |
| no limit, `car-v11-grip07b` (grip never changed) | 0 of 17 | none | none | 0 |
| limit, `car-v11-slowfirst` | 8 of 10 | 17.7 s | 16.7 s | 3 |
| limit, `car-v11-slowfirst2` | 10 of 10 | 17.1 s | 15.5 s | 5 |
| limit, `car-v11-slowfirst3` | 10 of 10 | 17.0 s | 16.0 s | 4 |

- With the limit 28 of 30 learned laps finished, without it 14 of 37. Every run with the limit finished a learned lap within two
  attempts. The limit stays on.
- It costs about 1 s on the median lap (warm-up laps: 17.9 s), and the laps still do not get faster over a run.
- Hard hit: the speed drops by more than 1.3 m/s in 0.1 s, more than the brakes can do. Light touches are not counted. Only 12 of
  the 28 finished laps have no hard hit, so a finished lap is not yet a good lap.

Grip drop to 0.7 after 8 finished laps, no speed limit: the bicycle (`car-bike-grip07b`) finished 5 of 11 learned laps before the
drop and 1 of 6 after it. v11 (`car-v11-grip07b`) never finished a learned lap, so its grip never dropped. There is no comparison of
the two models after a change yet.

### D8. Why the car hits the inside wall

- The hits are on the left side of the car against the inside wall, at about 9, 40 and 48 m, with both models. Most of the slow
  passes through the later corner are hits too.
- The planner's wall check is right: plans it calls legal almost never touch the wall. Replanning is not the cause either.
- The gap it keeps is 5 cm (`wall_limit_margin: 0.05`). Checked against the simulator's true pose, the position predicted 0.5 s ahead
  in left turns is off by 9 cm for the bicycle and 7 cm for v11 (median), and by 21 and 18 cm in the worst 10%.
- Read with care: comparing the plan with our own later state estimate gives a steady drift of 9 to 15 cm to the inside. Against the
  true pose the average drift is only 1 to 4 cm. Most of the error is scatter, not a constant offset.

Two errors in the state the plan starts from, both only while turning:

| | What we use | True (simulator) |
|---|---|---|
| Slip in left corners (turn rate 1.2 to 2.2 rad/s) | +0.09 rad | -0.02 rad |
| Time at which the steering acts | as the model assumes | 30 to 45 ms earlier (first estimate, D9 has the measured 75 to 80 ms) |

- Slip is the angle between where the car points and where it moves. We calculate it from the steering angle as if the tyres never
  slide. The position moved forward by 80 ms has the same mistake and ends 2 cm too far inside.
- Likely reason for the steering time: the angle for the end of each 0.1 s step is sent at its start, while the model turns the wheels
  gradually over the step. Confirmed in D9.
- Offline, approximate, worst 10% of the error 0.5 s ahead in left turns, bicycle / v11: 16 / 15 cm as it ran, 13 / 9 cm with the
  steering time corrected, 16 / 10 cm with the slip corrected, 16 / 10 cm with both. This is a different replay from the 21 and 18 cm
  above, so only compare the numbers within it. The errors stay larger than the 5 cm gap.

Next, agreed on 3 December:

1. Compare three slip values with the true one on saved runs: the current formula, a formula with the tyre grip (speed and turn rate),
   and v11's own estimate (`rssm_state`, off in the car configs).
2. Send the steering gradually over each step, use the best slip value, and leave 10 cm to the wall instead of 5.
3. Two v11 runs: one with the steering and slip changes, one with all three. Compare with the three runs with the limit above.
4. Check the steering time and the slip in the real car's recordings before using the changes on the car.

### D9. Steering sent gradually and slip with the tyre grip (3 December)

Slip compared with the true slip on a saved v11 run (`car-v11-memfix`, normal grip, above 3 m/s), average error:

| Slip from | Left corners | Right turns |
|---|---|---|
| Steering angle only (used until now) | 0.107 rad | 0.040 rad |
| Speed, turn rate and tyre grip | 0.018 rad | 0.018 rad |
| v11's own estimate | 0.021 rad | 0.033 rad |

v11's speed and turn rate are worse than the measured ones (0.14 against 0.08 m/s, 0.044 against 0.030 rad/s), so its own state estimate
stays off.

The steering error from D8 is confirmed and larger than first estimated: compared with the commands that were really sent, the assumed
steering was 75 to 80 ms late at the moment a plan starts.

Two changes, both off by default:

- `steering_ramp`: the steering is sent in small steps over each 0.1 s, as the model assumes.
- `tyre_slip`: slip from speed, turn rate and tyre grip, also when the old position is moved forward.

Same simulator matched to the car, v11, 3.7 m/s limit for the first learned laps, 5 cm to the wall:

| Run | Learned laps finished | Finished laps without a hard hit | Median lap | Best lap |
|---|---|---|---|---|
| Limit only, `car-v11-slowfirst` | 8 of 10 | 3 | 17.7 s | 16.7 s |
| Limit only, `car-v11-slowfirst2` | 10 of 10 | 5 | 17.1 s | 15.5 s |
| Limit only, `car-v11-slowfirst3` | 10 of 10 | 4 | 17.0 s | 16.0 s |
| **Both changes**, `car-v11-steerslip` | **10 of 10** | **10** | 17.0 s | 15.8 s |
| Both changes, repeat, `car-v11-steerslip2` | 10 of 10 | 10 | 17.9 s | 16.2 s |
| Both changes, bicycle, `car-bike-steerslip` | 10 of 10 | 10 | 16.3 s | 15.9 s |
| Both changes, v11 at the Jetson's planning time (p50 92, p95 96 ms), `car-v11-jetsontime` | 10 of 10 | 10 | 16.8 s | 14.7 s |

- The steering time error is now about 5 ms. The slip in left corners is -0.024 rad, the true value is -0.021 rad.
- All 30 learned laps of the three runs are clean. The smallest gap to a wall in the corners is 6 cm.
- At normal grip the bicycle is faster than v11. Median of the 8 laps after the limit is lifted: bicycle 16.3 s, v11 16.9 and 18.1 s.
  The warm-up laps take 17.9 s.
- Laps do not get faster over a run. In the v11 repeat they get slower: 16.2 and 16.6 s, then 17.9 to 19.0 s.
- v11's laps are slower when it believes the grip is lower. Over the finished laps after the limit, the rank correlation between lap time and
  the believed grip is -0.71 to -0.99 in all five v11 runs with the limit. The true grip never changed (1.05), v11 believed 0.79 to 0.95.
  This does not show which one causes the other: slow driving may also lower the estimate, the slow warm-up laps of `car-v11-steerslip` read 0.53.

The run with 10 cm to the wall (`car-v11-steerslip-wall10`) is **not valid**. The simulator of the run before it was not stopped, so two
simulators sent positions on the same topics and the planner saw the car jump by 4 m. The effect of the larger gap is not known. The
message rate in the recordings (250 positions per second, 500 in this run) shows that no other run since 2 December 18:00 had this problem.

### D10. Grip drop from 1.05 to 0.7 after 8 finished laps (3 December)

Settings of D9, 30 attempts per model. First pair: `car-v11-grip07c` and `car-bike-grip07c`. The planner is not told about the change.

| | v11 | Bicycle |
|---|---|---|
| Laps finished / with a hard wall hit | 30 of 30 / 0 | 30 of 30 / 0 |
| Last three laps before the drop, mean | 15.8 s | 16.6 s |
| First five laps after the drop, median | 16.9 s | 18.4 s |
| All 22 laps after the drop, median | 17.5 s | 19.0 s |
| Best / slowest lap after the drop | 16.1 / 24.2 s | 17.8 / 21.7 s |
| Last five laps, median | 19.0 s | 18.1 s |
| Average grip the model believes after the drop (true: 0.7) | 0.83 to 0.93 per lap | 1.05, fixed |

- v11 is faster on 18 of the 22 laps after the drop. Two v11 runs without a change already differ by 1.2 s in the median, so both runs were
  repeated, see below.
- **Laps to recover cannot be measured in the first pair.** Neither model settles on a new lap time. v11 gets slower from lap 25 on, the bicycle slows to 20 to
  21 s and speeds up again. Within 5% of a final lap time has no meaning as long as the lap time drifts.
- **v11's grip number misses the change.** It goes from about 0.92 to 0.85 and then back to 0.9. The planner does not use this number, it uses
  v11's memory and correction, and there the change does show up: see D11.
- The change is real: the rear slide seen in the true motion fits a grip of 1.10 and 1.09 before the drop and 0.73 and 0.72 after it.
- The tyre slip formula assumes normal grip. Its average error in turns rises from 0.012 to about 0.04 rad after the drop. With 0.7 in the formula
  it would be 0.016 to 0.020 rad.

**Repeat of both runs** (`car-v11-grip07c2`, `car-bike-grip07c2`, same settings, data in `results/grip-drop-repeat/`):

| | v11, first | v11, repeat | Bicycle, first | Bicycle, repeat |
|---|---|---|---|---|
| Laps finished | 30 of 30 | 30 of 30 | 30 of 30 | 30 of 30 |
| Hard wall hits | 0 | 0 | 0 | 1, first lap after the drop |
| Last three laps before the drop, mean | 15.8 s | 16.1 s | 16.6 s | 16.1 s |
| All 22 laps after the drop, median | 17.5 s | **16.0 s** | 19.0 s | 19.3 s |
| Best / slowest lap after the drop | 16.1 / 24.2 s | 15.4 / 16.7 s | 17.8 / 21.7 s | 17.5 / 20.4 s |
| Last five laps, median | 19.0 s | 15.9 s | 18.1 s | 19.9 s |

- **v11 is faster after the drop in both runs.** Both v11 medians are below both bicycle medians. Comparing lap by lap, v11 is faster on 18 and 19 of 22
  laps (first v11 run against each bicycle run) and on 22 of 22 (repeat against each).
- Before the drop the two models are about equal (15.8 and 16.1 s against 16.6 and 16.1 s), so the gap of 1.5 to 3.3 s comes after the change.
- The bicycle's one hard hit is in attempt 9, the first lap on the new grip: the front right corner touches the wall at 11 m and the speed falls from 3.2 to
  0.9 m/s. v11 has no hard hit in 44 laps after the drop.
- **The 5% criterion is met in one of the two v11 runs.** In the repeat v11 settles at 15.9 s and is within 5% of it from the first lap after the drop
  (16.6 s); only attempt 11 is just above. In the first run v11 gets slower from attempt 25 on, so there is no settled lap time to compare with.
- The slowdown is not there in the v11 repeat. The bicycle repeat gets slower over the laps (17.5 to 19.9 s).
- Two runs per model is still little, and why one v11 run slows down and the other does not is unknown.
- Planning time, v11 repeat: 31 steps over 100 ms (first run 9), no emergency stop by the watchdog.

Compared with the earlier grip-drop runs without the fixes (D7), where the bicycle finished 1 of 6 laps after the drop, the fixes are what makes
this test possible.

### D11. Where v11 adapts: in its memory (3 December)

Figure: `results/memory-adaptation/v11-memory-grip-drop.png`. Run `car-v11-grip07c`, compared with the true motion of the simulated car. Every
prediction starts from the true state and uses the commands that really acted; only moments above 3 m/s, where v11's correction is on.

1. **Prediction after the drop (graph 1).** Mean error of the position 1 s ahead, in turns:

| Model | Before the drop (grip 1.05) | After the drop (grip 0.7) |
|---|---|---|
| Bicycle, fixed grip 1.05 | 11.2 cm | 19.6 cm |
| v11 | 11.8 cm | 14.0 cm |
| Bicycle, told the grip is 0.7 | 16.7 cm | 10.0 cm |

   v11's error grows by 19%, the bicycle's by 75%. Nobody tells v11 about the change. It closes a bit more than half of the gap to a bicycle that
   knows the true grip. The gain is there from the first lap after the drop.

2. **Memory swap (graph 2).** Same start state and commands, but v11 gets the memory `(h, s)` of another lap at the same place and speed:

| | Memory of a lap from the same side of the drop | From the other side |
|---|---|---|
| After the drop | 14.9 cm | 16.4 cm (worse in 21 of 22 laps; difference 1.5 cm, 95% range 1.2 to 1.8) |
| Before the drop | 13.8 cm | 15.7 cm |
| Control, laps 9 to 13 of two runs with normal grip throughout | 13.1 and 9.6 cm | 13.1 and 9.6 cm |

   The swap hurts only when the grip was different. So the memory carries the grip.

3. **Reading the memory (graph 3).** The question: looking only at v11's memory, can you tell whether the grip is normal or low?

   - **What the memory is.** At every moment v11 holds 160 numbers, its `h` (128) and `s` (32). Nobody labelled what they mean.
   - **What was done.** The 160 numbers were taken at each moment of the grip-drop run above 3 m/s. Laps 4 to 8 were labelled "normal grip", laps 9
     to 30 "low grip". A very simple classifier, a weighted sum of the 160 numbers, was trained to answer "normal" or "low". It sees only the memory,
     not the lap number or the lap time. The graph shows for each lap the share of moments it called "low grip".
   - **"Trained on the other laps only".** It is like an exam: a student tested on the questions they practised may just have memorised the
     answers. So to judge lap 12, the classifier is trained on all the other laps and then tested on lap 12, and the same for every lap. A good score
     cannot come from memorising.
   - **Blue line, the grip-drop run.** It says "low grip" in 7% of the moments before the drop and in 92% after it. It jumps on lap 9, the first lap
     with low grip.
   - **Without the memory.** The same kind of classifier with only speed, steering, turn rate and slip is right 55% of the time, close to guessing.
     So the information is in the memory.
   - **Grey lines, two other runs where the grip never changed.** The classifier trained on the grip-drop run should say "low" close to 0% of the
     time. Over the whole runs it says so in 16 and 21% of the moments. Early laps are near 0%, but some late laps reach 55 to 67%.

   The grey lines are the weak spot, so graph 3 alone is not proof. The memory swap (graph 2) is the stronger test, because the swap makes no
   difference in the runs without a change.

**The same test on the v11 repeat** (`car-v11-grip07c2`, figure `results/memory-adaptation/v11-memory-grip-drop-repeat.png`):

| | First run | Repeat |
|---|---|---|
| v11, error 1 s ahead in turns, before and after the drop | 11.8 and 14.0 cm | 11.0 and 15.3 cm |
| Bicycle with fixed grip, the same | 11.2 and 19.6 cm | 11.2 and 21.9 cm |
| Bicycle told the true grip, after the drop | 10.0 cm | 11.0 cm |
| Memory swap after the drop: same side, other side | 14.9 and 16.4 cm, worse in 21 of 22 laps | 16.4 and 18.4 cm, worse in 22 of 22 laps |
| Classifier says "low grip", before and after the drop | 7% and 92% | 5% and 92% |
| The same classifier on the two runs with normal grip | 16 and 21% | 29 and 42% |

- **Graphs 1 and 2 hold in the second run too.** v11 again closes about 60% of the gap to a bicycle that knows the grip. The wrong memory costs 1.9 cm (95%
  range 1.6 to 2.3), and nothing in the two runs without a change.
- **Harder test of graph 3: train the classifier on one run, test it on the other** (`memcross.py`). It has never seen the run it is tested on:

| Trained on, tested on | Says "low grip" before the drop | After the drop | With only speed, steering, turn rate and slip instead of the memory |
|---|---|---|---|
| first run, repeat | 0% | 75% | 23% and 61% |
| repeat, first run | 19% | 97% | 28% and 51% |

  So the memory stores the low grip in a similar way in both runs, and the car's motion alone does not give it away nearly as well.
- **Graph 3 is still the weak one.** On the two runs with normal grip the false alarms rise with the laps, up to 78%. Something else that changes over a
  run also moves the memory in that direction. Use graphs 1 and 2 as the evidence and graph 3 only as an illustration.

This agrees with entry 32 in `EXPERIMENTS.md` (Spielberg, 26 November): predictions stayed accurate after the drop although the grip number
barely moved, so the adaptation is in `h` and the fast part of `s`, not in the condition part `c` that the grip number is read from.

What it does not show:

- The memory is a part of v11's advantage, not all of it. With the memory of the wrong side v11 is still better than the fixed bicycle (16.4 against
  19.6 cm). The correction also depends on the state, for example the slip.
- The classifier separates this drop, it is not a grip sensor. In the normal-grip runs its "low grip" share rises
  up to 67% in some late laps.
- The memory starts empty on every attempt, so v11 finds the grip again from the sensors within each lap. It does not carry it from lap to lap.
- It is two runs, one size of drop and the simulator. On the real car it has to be shown again.

### D12. A slippery patch from lap 9 on (3 December)

Settings of D9 and D10. From the 9th attempt on, grip 0.6 on the corner at 15.5 to 21.5 m (about 10% of the lap,
`configs/levine/scenario-patch06-lap8.yaml`), normal grip everywhere else. Two runs per model. The first bicycle run did not start (the
simulator's topics were missing after 10 s) and was run again as `car-bike-patch06b`. Data in `results/patch-test/`.

| Run | Laps finished, attempts 1 to 8 | Laps finished, attempts 9 to 30 (with the patch) |
|---|---|---|
| v11, first | 8 of 8 | 9 of 22 (11 of the first 12 failed) |
| v11, repeat | 8 of 8 | **0 of 22** |
| Bicycle, first (`car-bike-patch06b`) | 8 of 8 | 12 of 22 |
| Bicycle, repeat | 8 of 8 | 5 of 22 |

- **Every failure is the same:** the car enters the patch at 3 to 4.5 m/s, slides wide and crosses the track limit at 16.2 to 18.2 m. Neither model
  slows down before the patch, also after many failures in a row.
- **Both models fail here, and v11 does worse:** 9 and 0 of 22 laps with the patch, against 12 and 5 for the bicycle. The finished laps take
  about the same time (median 17.4 to 17.7 s).
- Why: v11's memory starts empty every attempt and the patch is only 6 m long, so the memory has about 1.5 s on the patch before the car is already
  sliding. The planner only learns from finished laps, and all of them were driven at normal-grip speed, so it keeps entering the corner just as
  fast. Slowing down for a change was the job of the speed reaction of entries 39 to 41 in `EXPERIMENTS.md`, which is off here.
- **Why v11 does not react in time.** The car leaves the track 0.6 to 1.0 s after it reaches the patch (median 0.7 s, all runs). Earlier detections took
  about 1 s: v11's grip readout fell "within a second" of a change (entry 31), and the hand-written change detection fired 0.5 to 1.1 s after the car
  entered a patch (entries 34 and 37 to 41). So even a perfect detection comes about when the car is already sliding. To get through, it has to be
  slow before the patch, which needs a memory of the place (the stored laps or a speed cap there), not of the last second.
- Detection alone never slowed the car on Spielberg either: it only worked with the speed caps of entries 37 to 41, and entry 43 found that the 256
  final candidates are within about 0.15 m/s of each other, so there is no slow plan to pick. Here the change detection and the caps are off.
- v11 enters the patch slower than the bicycle (median 3.5 to 3.6 against 4.0 to 4.1 m/s) and still fails more often. Why is not known.
- So the success criterion "back within 5% after a change" holds for a track-wide grip drop (D10) but not for a local patch at this speed.

### D13. Spielberg: grip drop, patch and no change, both models twice (3 December)

Lockstep simulator (no car delays), Spielberg, 10 m/s cap, 25 attempts (5 warm-up, 20 learned), change after 8 finished laps: grip 1.05 to 0.7
everywhere (`spielberg-grip-drop-lap8`) or grip 0.6 at 85 to 115 m (`spielberg-patch-lap8`, 30 m, about 3 s of driving). v11 with our settings
(`configs/demo/v11-cap10-laps-ours.yaml`: `rssm_state: false`, `rssm_low_speed: [3, 4]`), bicycle `configs/demo/bicycle-cap10-laps.yaml`; both with
`final_pick: value`, `value_source: stored_laps_plus_network`, wall margin 0.05 m. Seed 1 of the bicycle is the teammate's run (`demo-final-bicycle-laps-*`
on branch `demo-spielberg-results`, same settings and code); all other runs are ours (`results/Spielberg/sp-*`).

| Condition | Model | Laps finished, attempts 9 to 25 | Mean of those laps | Laps 6 to 8 (before) | Crashes after attempt 8, at s (m) |
|---|---|---|---|---|---|
| Patch | v11 | **16 of 17, 17 of 17** | 37.0, 37.2 s | 37.6 s | one at 36 (not on the patch) |
| Patch | bicycle | 5 of 17, 5 of 17 | 37.6, 37.5 s | 37.6 s | 12 and 12, at the end of the patch (112 to 115) |
| Grip drop | v11 | **17 of 17, 16 of 17** | 37.6, 37.8 s | 37.5 s | one at 321 |
| Grip drop | bicycle | 10 of 17, 4 of 17 | 38.6, 38.4 s | 37.6 s | 7 and 13, at 39 to 40, 114 to 115 and 220 to 244 |
| No change | v11 | 13 of 17, 15 of 17 | 37.3, 37.0 s | 37.5 s | 4 and 2, at 110 to 112 (5) and 36 (1) |
| No change | bicycle | **17 of 17, 17 of 17** | 37.2, 37.0 s | 37.6 s | none |

- **After a change v11 is much better:** 66 of 68 laps finished against 24 of 68 for the bicycle, in two runs each and on two machines. The bicycle
  crashes at the end of the patch in 24 attempts; v11 not once.
- **v11 keeps its lap time through the change:** 37.0 to 37.8 s after the change against 37.5 to 37.6 s before, so it is within 5% of its later lap time
  from the first lap after the change, in all four change runs. The bicycle's finished laps after the grip drop are about 1 s slower.
- **With no change v11 is worse:** 6 crashes in 34 attempts, 5 of them at s = 110 to 112 m, the spot the teammate also found (entries 41 to 43,
  `DEMO_SPIELBERG_NOTES.md`). The bicycle has none. That spot lies inside the patch, where v11 did not crash once: a guess, not checked, is that
  v11 drives that corner more carefully once it has felt low grip.
- Unlike Levine (D12) v11 survives the patch here. The patch is 30 m long (about 3 s) instead of 6 m (0.7 s), so the memory has time to notice it
  before the car slides. This fits D11 but was not tested directly.
- At normal grip both models settle at about 37 s, 1.3 s faster than the warm-up (38.3 s). The 10 m/s cap limits this (without a cap the bicycle
  reached 29.7 s in the teammate's runs).
**Why v11 crashes at s = 110 to 112 m with no change** (existing data, no new runs):

- All 6 crashes there are spins, not a slow drift into the wall: the slip angle reaches 1.2 to 1.6 rad (clean laps of either model 0.5 to 0.9 rad),
  after a fast entry (8.9 to 9.2 m/s at s = 105 m) on a wide line (e_y about -0.7 m at 110 m). The bicycle enters at the same speeds and never spins.
- The chosen plan's position 1 s ahead is off by a median 41 cm in this corner for v11 (both runs), against 22 cm for the bicycle. This includes
  replanning, so it is not a pure model error, but the gap is large.
- In this simulator the bicycle model is the true physics, so v11's learned correction can only add error. The teammate's runs show the
  correction is the cause: v11 with the correction off had 0 crashes in 30 attempts, v11 as configured 5 to 6 (`DEMO_SPIELBERG_NOTES.md`, stage B).
- In the patch runs v11 drives this corner on a different line, e_y about 0 instead of -0.7 m at 110 m, and does not spin. The patch covers this
  corner, so the memory has felt low grip there and the correction changes; that the line change comes from the memory is likely but not tested.
- On the real car the bicycle is not exact, so this does not carry over directly. Possible fix for the simulator, not tried: fade the correction
  out at high speed and slip, as `rssm_low_speed` does at low speed.
**Memory test (D11) on the two v11 patch runs** (`tools/car-matched-runs/memtest_sp.py`, output `results/Spielberg/sp-memtest.txt`). Lockstep
simulator, so the simulator's own states are the truth. Error of the position 1 s ahead, mean, from the true state with the commands that acted:

| | On the patch stretch (85-115 m), laps 9+ | Rest of the track, laps 9+ |
|---|---|---|
| Bicycle, grip 1.05 | 94 and 101 cm | 0.6 cm |
| Bicycle told the patch grip 0.6 | 3 and 5 cm | 49 and 50 cm |
| v11, own memory | **44 and 43 cm** | 22 cm |
| v11, memory of another lap with the patch | 50 and 51 cm | 43 and 42 cm |
| v11, memory of a lap before the patch | 65 and 66 cm | 52 and 54 cm |

- **On the patch v11's error is less than half the bicycle's** (44 against 94 and 101 cm), without being told. Away from the patch v11 adds about
  22 cm, because here the bicycle is the true physics (see the 110-112 m spins above).
- **The memory swap does not isolate the patch on Spielberg.** The memory of a lap before the patch predicts worse on the patch in 16 of 17 and
  16 of 16 laps, but also on the rest of the track in 17 of 17 laps, where the grip did not change. The penalty is only a little larger on the patch
  (14 and 15 cm against 9 and 12 cm). Likely reason: the "before" memories come from only 3 laps (6 to 8, the first learned laps), so the matches are
  worse. Unlike Levine (D11), there is no run here to check that a swap without any change costs nothing.
- So on Spielberg the evidence for adaptation is the prediction error on the patch and the laps finished, not the memory swap.

### D14. Prediction on the real car: v11 against the bicycle (4 December)

Figure `results/car-prediction/v11-vs-bicycle-real-car.png` (`make_figure.py` there), numbers in `results/car-prediction/*.json`, from
`scripts/bag_check.py --command-delay 2` on the 7 car recordings of 28 and 29 November (`~/sim_ws/keep/car-runs`, only on the laptop).

How it is measured:
- From every 10th step, both models predict 0.5, 1.0 and 1.5 s ahead from the same measured state (particle-filter pose, steering command, wheel
  speed, IMU yaw rate), with the commands the car received. A command acts about 0.2 s after it is sent on the car (D4), so the commands are
  shifted by 2 steps (`--command-delay 2`, new). v11's memory is filtered along the recording with the memory timing fix (`rssm_delay_steps: 3`, now
  passed to the filter; it was not before).
- The truth is what was measured later: the particle filter's position (shifted to the centre of gravity), the IMU yaw rate, the wheel speed. There
  is no better truth on the car. Limits: these recordings use the old particle filter, which gave the LiDAR's position (0.27 m ahead) as the rear axle;
  both models and the truth use the same point, so this mostly cancels. Its position also lags its heading by about 0.1 s (`HANDOFF.md`, step 4).
- Two v11 settings: correction on from 1 m/s (`rssm_low_speed [0.8, 1.2]`, shows the model) and the car config (`[3, 4]`). The car drove at about
  1.5 to 3 m/s, so with the car config v11's correction is off almost everywhere and its errors equal the bicycle's within 1 to 3 cm.

Median / 90th percentile of the position error, correction on, the five recordings with at least 50 starts:

| Recording | Starts | 1.0 s, v11 | 1.0 s, bicycle | 1.5 s, v11 | 1.5 s, bicycle |
|---|---|---|---|---|---|
| 29 Nov 01:17, learned laps | 598 | 29 / 57 cm | 29 / 65 cm | 48 / 95 cm | 49 / 105 cm |
| 29 Nov 00:54, centre-line warm-up | 189 | 28 / 56 cm | 36 / 88 cm | 49 / 103 cm | 62 / 166 cm |
| 29 Nov 00:23, jerky steering | 152 | 65 / 129 cm | 114 / 164 cm | 137 / 273 cm | 226 / 316 cm |
| 28 Nov 21:15 | 85 | 40 / 135 cm | 37 / 145 cm | 70 / 236 cm | 66 / 235 cm |
| 29 Nov 00:07 | 52 | 72 / 121 cm | 71 / 120 cm | 139 / 199 cm | 123 / 200 cm |

- v11's median error is smaller on 2 recordings (by 22% and 43% at 1.0 s), equal on 2, larger on 1 (00:07 at 1.5 s). Its worst 10% are smaller
  on 4 of 5. So the mid-term point "lower multi-step prediction error than the bicycle" holds on the real car only in part: clearly on the
  jerky-steering and warm-up recordings, not on the smooth learned laps, where both are equal.
- The two recordings with under 20 starts are left out of the table (20:48: 6 starts, equal; 22:00: 17 starts, v11 worse, 56 against 30 cm).
- The command shift matters for the jerky recording: without it (section 18 of the car log) the bicycle had 73 cm at 1.0 s, with it 114 cm.
  The 0.2 s comes from the measured steering delay, it was not tuned to this check.

### D15. v11 with its correction on from 1 m/s: all of D10, D12, D13 again (4 December)

Same runs as before, only v11's `rssm_low_speed` changed from `[3, 4]` to `[0.8, 1.2]` (C showed the December settings fixed the low-speed
problem). Bicycle runs are reused. Two runs per condition. Runs: Levine `car-v11-{noneon,grip07on,patch06on}` and `...2` (laptop only,
configs in `tools/car-matched-runs/`), Spielberg `sp-v11on-{patch,gripdrop,none}-s1/-s2` (config `configs/demo/v11-cap10-laps-on.yaml`, pushed
with recordings). Script `tools/car-matched-runs/suite_on.sh`.

Figures (new names; the older `v11-vs-bicycle-changes.png` stays to show the earlier state), all from `results/summary/make_progress.py`:
- `results/summary/progress-laps-finished-dec.png`: laps finished after the change, bicycle, v11 in November, v11 now.
- `results/summary/progress-lap-times-dec.png`: lap time per attempt for every run, crashes marked.
- `results/summary/progress-success-measures-dec.png`: wall contacts, laps to recover, speed held for 5 clean laps.

How the numbers are counted:
- The change comes after the 8th finished lap (the scheduler counts finished laps), so "after the change" starts at the attempt after that lap.
  The old summary figure started at attempt 9 for every run; a few totals differ by one or two for that reason. Levine no change counts from
  attempt 4 (the first learned lap).
- Wall contacts: attempts that ended at a wall, plus hard hits on finished laps (speed drop over 1.3 m/s in 0.1 s; Levine only, because on
  Spielberg any contact ends the attempt).
- Laps to recover: attempts after the change until the first finished lap within 5% of the median of the 3 laps before it. It does not see a
  run that recovers and then slows down again (Levine grip drop, first run).
- Speed held: lap length divided by the slowest of 5 finished, hit-free laps in a row; best such window in the run.

| Track | Change | Model | Runs | Laps finished after change | Median lap after [s] | Wall contacts | Laps to recover | Speed held 5 laps [m/s] |
|---|---|---|---|---|---|---|---|---|
| Spielberg | patch | bicycle model | 2 | 5 of 17 / 5 of 17 | 37.6 / 37.4 | 12 / 12 | 1 / 4 | 9.06 / 8.96 |
| Spielberg | patch | v11, Nov (correction from 3 m/s) | 2 | 16 of 17 / 17 of 17 | 37.0 / 37.2 | 1 / 0 | 1 / 1 | 9.28 / 9.23 |
| Spielberg | patch | v11, Dec (correction from 1 m/s) | 2 | 17 of 17 / 15 of 15 | 37.1 / 37.0 | 0 / 0 | 1 / 1 | 9.25 / 9.28 |
| Spielberg | grip drop | bicycle model | 2 | 10 of 17 / 4 of 17 | 38.5 / 38.5 | 7 / 13 | 1 / 2 | 8.96 / 8.96 |
| Spielberg | grip drop | v11, Nov (correction from 3 m/s) | 2 | 17 of 17 / 16 of 17 | 37.6 / 37.8 | 0 / 1 | 1 / 1 | 9.11 / 9.08 |
| Spielberg | grip drop | v11, Dec (correction from 1 m/s) | 2 | 17 of 17 / 17 of 17 | 37.5 / 37.7 | 0 / 0 | 1 / 1 | 9.13 / 9.11 |
| Spielberg | no change | bicycle model | 2 | 17 of 17 / 17 of 17 | 37.2 / 37.0 | 0 / 0 | - | 9.23 / 9.28 |
| Spielberg | no change | v11, Nov (correction from 3 m/s) | 2 | 13 of 17 / 15 of 17 | 37.2 / 37.0 | 4 / 2 | - | 9.23 / 9.28 |
| Spielberg | no change | v11, Dec (correction from 1 m/s) | 2 | 12 of 16 / 13 of 15 | 37.0 / 37.1 | 4 / 2 | - | 9.23 / 9.23 |
| Levine | patch | bicycle model | 2 | 12 of 22 / 5 of 22 | 17.8 / 17.8 | 10 / 17 | never / 16 | 3.45 / 3.36 |
| Levine | patch | v11, Nov (correction from 3 m/s) | 2 | 9 of 22 / 0 of 22 | 17.4 / nan | 13 / 22 | 14 / never | 3.45 / 3.38 |
| Levine | patch | v11, Dec (correction from 1 m/s) | 2 | 13 of 22 / 12 of 22 | 15.8 / 16.2 | 9 / 10 | 1 / 5 | 3.66 / 3.47 |
| Levine | grip drop | bicycle model | 2 | 22 of 22 / 22 of 22 | 19.0 / 19.3 | 0 / 1 | never / never | 3.41 / 3.45 |
| Levine | grip drop | v11, Nov (correction from 3 m/s) | 2 | 22 of 22 / 22 of 22 | 17.5 / 16.0 | 0 / 0 | never / 2 | 3.59 / 3.86 |
| Levine | grip drop | v11, Dec (correction from 1 m/s) | 2 | 22 of 22 / 22 of 22 | 17.6 / 15.2 | 0 / 1 | 1 / 1 | 3.61 / 4.12 |
| Levine | no change | bicycle model | 1 | 10 of 10 | 16.3 | 0 | - | 3.66 |
| Levine | no change | v11, Nov (correction from 3 m/s) | 2 | 10 of 10 / 10 of 10 | 17.0 / 17.9 | 0 / 0 | - | 3.57 / 3.43 |
| Levine | no change | v11, Dec (correction from 1 m/s) | 2 | 10 of 10 / 10 of 10 | 15.8 / 16.3 | 0 / 0 | - | 3.89 / 3.74 |

What it shows:
- **Levine patch: the clearest gain.** 25 of 44 laps after the patch against 9 of 44 for the November v11 and 17 of 44 for the bicycle; fewer
  wall contacts (9 and 10 against 13 and 22, bicycle 10 and 17); back within 5% after 1 and 5 laps, where the other two mostly never got there.
  Still about half the attempts fail, mostly late in the run. So D12's "v11 does worse than the bicycle on the patch" no longer holds; "v11
  adapts to the patch" is still too strong.
- **Levine grip drop:** all laps finished, as before. After the drop the medians are 17.6 and 15.2 s against 19.0 and 19.3 s for the bicycle.
  The first run slows down to about 19 to 21 s in its last laps (D10's open problem), the second gets faster to 14.0 s. One hard hit in 44 laps.
- **Levine no change:** 10 of 10 in both runs, medians 15.8 and 16.3 s, the fastest v11 so far (November 17.0 and 17.9 s, bicycle 16.3 s).
- **Spielberg after a change:** as before, v11 finishes almost every lap (66 of 66), the bicycle 24 of 68. Lap times equal the November v11.
- **Spielberg no change: unchanged weak spot.** 25 of 31 laps finished, crashes at 110 to 112 m (the spins of D13) and also at 35 to 36 m.
  Expected: the setting only acts below 1.2 m/s, these crashes are at 9 to 10 m/s.
- Laps to recover on Spielberg is 1 for every model: the patch and the drop cost less than 5% of a lap there, so this number does not
  separate the models on Spielberg; laps finished does.
- Consequence: the car v11 configs (`configs/car/levine-v11-fixed.yaml`, `levine-v11-fixed-fast.yaml`, and `-start` through them) now use
  `rssm_low_speed: [0.8, 1.2]`. The blend is inside the same compiled step, so the Jetson planning time should not change; the step 5 timing
  check of the runbook confirms it.

### D16. Can v11's memory tag the stored laps per place? (5 December, recordings only, no new runs)

Question: the patch is too short for a live reaction (0.7 s on it). Does v11's memory at least record *where* the grip changed, so the next pass
can use it? Script `tools/car-matched-runs/patchmem.py`, on the D15 runs `car-v11-patch06on`, `...2`, `car-v11-noneon`, `...2` (no change, the
control) and `car-v11-grip07on`. It uses the memory the planner really had (`rssm_memory.npy` and `encoder_z.npy`, saved every step).

Measure: at every moment, the distance between v11's memory `h` and the memory of a lap from before attempt 9 at the same place and speed
(nearest within 0.5 m and 0.4 m/s). Also tried: how differently the two memories predict the car's position 0.5 and 1.0 s ahead.

Median memory distance per pass, the 6 m just after the patch (21.5 to 27.5 m):

| Run | Passes before attempt 9 | Passes from attempt 9 on |
|---|---|---|
| patch, first run | 0.34 to 0.48 | 0.99 to 1.90 (13 passes) |
| patch, second run | 0.41 to 0.62 | 0.89 to 1.57 (12 passes) |
| no change, first run | 0.33 to 0.42 | 0.25 to 0.57 |
| no change, second run | 0.34 to 0.59 | 0.39 to 0.76 |

- **The memory records the patch, clearly, right after it.** With a threshold of 0.9: 100% and 92% of the passes after the patch appeared are
  flagged at that place; 0% of the other 6 m stretches in the patch runs (125 stretch passes) and 0% in the no-change runs.
- **It stays local.** Further along the lap the memory returns to normal (0.50 to 0.53 against 0.43 to 0.52 before). With the track-wide grip
  drop it rises everywhere (0.89 against 0.47 in the rest of the lap; 41% of all stretches above 0.9), as it should.
- **Too late for the first pass.** On the patch itself the distance rises only slowly (0.34 at entry to 0.79 after 0.5 s), inside the range of
  the no-change runs (0.45 to 0.78). So the memory cannot warn during a pass, only after it. The car leaves the track about 0.7 s after entry.
- **Failed passes write no tag:** they end at about 17 m, before the window after the patch. A crash at a place is a tag of its own (to add).
- **Predicted motion is a weaker tag:** on the patch the 1.0 s difference rises from 13 to 18 cm and 11 to 30 cm, in the no-change runs it stays
  12 to 15 cm; with the grip drop it hardly rises (9 to 11 cm). The raw memory distance separates much better.
- Limits: two patch runs, one grip-drop run, the car-matched simulator; the 0.9 threshold was picked on these same runs; the distance is in v11's
  own units, so the threshold has to be checked again on other runs and on the car.

### D17. Safe set tagged by v11's memory, in closed loop (7 December)

Built from D16: `planner.memory_tag` (off by default), committed with limit rule v1 (chosen by the owner: more patch laps finished):
`src/sit_lmpc/planners/memory_tags.py`, small hooks in `safe_set.py`, `lmppi.py`, `runner.py`, the config schema, and
`tests/unit/test_memory_tags.py`. v2 was removed from the code; its run is kept for the record.

How it works:
- **After each attempt** (finished or crashed), never during one: no extra work per step on the planner's side except one cost term.
- **The tag:** on each stretch of the track (15 stretches of 4.1 m on Levine), how far v11's memory, taken 1 s later because it reacts late
  (D16), is from the memory of the first 3 learned laps at the same place, speed, turn rate and slip. Above 1.0 = "changed".
  A first version compared with the plain average of the first 3 laps; on the saved recordings it marked stretches even with no change at all,
  so the matching by speed and turn rate is needed.
- **Which stored laps count:** on a changed stretch only stored laps that also saw it as changed; elsewhere only normal ones; if that would
  leave fewer than 6 stored points near the car, all laps count there. With `safe_set_size: 2` in these configs this matters only in the
  first passes after a change.
- **Speed limit on changed stretches:** no faster than the fastest valid lap drove there.
- **Crash limit:** a crash (off the track or into a wall; planner failures do not count) puts a limit of 95% of the entry speed on the crash
  stretch and the one before it. Two versions were run:
  - *v1:* every further crash lowers it again (95% of that crash's entry speed).
  - *v2:* lowered only once; after 3 clean passes it rises by 0.1 m/s; a crash after a raise takes it back and it is never raised past that.

Runs: Levine car-matched simulator, the same settings as D15 (`car-v11-*on`) plus `memory_tag: true`, one run each. Configs and scripts in
`~/sim_ws/keep/fix-runs/` (`car-v11-{patch06tag,grip07tag,nonetag}.yaml`, `run_snippets.sh`, `restart_helper.sh`).

| Run | Laps finished after the change | Median lap after (min to max) | Last 5 | Laps 6 to 8 | Failures (attempt) | Planner late |
|---|---|---|---|---|---|---|
| Patch, v1 (`car-v11-patch06tag-v1`) | **18 of 22**, last 13 in a row | 17.7 s (17.2 to 18.1) | 17.9 s | 15.9 s | 9, 10, 12, 17 | 241 of 4750 (5.1%) |
| Patch, v2 (`car-v11-patch06tag`) | 16 of 22 | 17.3 s (16.6 to 18.2) | 17.8 s | 16.5 s | 10, 11, 12, 19, 20, 29 | 210 of 4450 (4.7%) |
| Grip drop, v1 code (`car-v11-grip07tag`) | **22 of 22** | 16.7 s (15.8 to 18.8) | 18.1 s | 15.7 s | none | 226 of 5050 (4.5%) |
| No change, v1 code (`car-v11-nonetag`) | 10 of 10 learned laps | 16.5 s (15.5 to 17.7) | 16.5 s | 15.6 s | none | 69 of 2150 (3.2%) |

For comparison (D15): v11 without tagging, patch 13 and 12 of 22 (about 16 s), grip drop 22 of 22 (17.6 and 15.2 s), no change 15.8 and
16.3 s; bicycle patch 12 and 5 of 22 (about 17.8 s), grip drop 19.0 and 19.3 s, no change 16.3 s. No hard wall hit on any finished lap in
the four tagging runs.

What it shows:
- **Patch: more laps finished than v11 without tagging and the bicycle,** with both rule versions (18 and 16 against 13, 12 and 12, 5), but
  about 10% slower there than before the patch (17.3 to 17.7 s against 15.9 to 16.5 s), outside the 5% target.
- **Speed alone does not solve the patch.** Crashes happened at 3.2 to 3.9 m/s entry speed (v1) and 3.4 to 3.8 m/s (v2), often under the
  limit; the runs without tagging only crashed from about 4.3 m/s. v1 stopped crashing once its limit was down to 3.04 m/s; v2 held 3.63 to
  3.73 m/s and kept crashing now and then. The line or steering through that corner is the likely other part (not checked yet).
- **Grip drop: every lap finished, median 16.7 s,** 6% over the laps before the drop and faster than the bicycle (19.0 and 19.3 s). It slows
  down again at the end (last 5: 18.1 s), the open problem of D10. The tag marked 3 stretches on the first low-grip lap and most of the
  track later. In the run that crashed (below) it marked almost nothing for 4 laps, so how fast it sees a track-wide drop varies.
- **No change: 10 of 10, median 16.5 s,** within the range of the D15 runs. 5 false marks on 7 tagged laps (stretches 1 and 7, tags 1.06 to
  1.22), each limiting one stretch for one lap.
- **Planner time:** late on 3 to 5% of steps against under 1% without tagging, and rising late in long runs. Not yet explained; check before
  any car use.

Problems met on the way (runs kept, not used):
- `car-v11-patch06tag-bug1`: the lap filter together with the per-stretch lap cap left too few stored points (`no_safe_set` failures), and
  those planner failures were counted as crashes, so the limit fell to 1.4 m/s. Both fixed.
- `car-v11-patch06tag-bug2`: live Foxglove (browser about 3.5 cores, bridge about 1) starved the planner: late on 35% of steps. Also made a
  one-shot reset message get lost at a 2-lap stop. Car-matched runs now run without live Foxglove; watch the recorded bag afterwards.
- `car-v11-patch06tag-cut3`: clean, stopped at attempt 16 (laptop shut down).
- `car-v11-grip07tag-crash1`: stopped at attempt 16 on a bug: a speed limit appearing in the middle of a planning step made the sampled and
  final cost lists differ (`KeyError: 'memory_cap'`). Fixed: the cost is always present while tagging is on.

Open:
- Why the car slides off the patch under the limit (crash recordings of both patch runs).
- The planner-time rise.
- Second runs of each; Spielberg.

Videos (`results/videos-setups/`): 24 patch v1, 25 patch v2, 26 grip drop, 27 no change.

**Why the car slides off the patch, and the sideways limit (7 December, evening).** On all six patch runs (v11 with and without tags,
bicycle), passes that slid off asked for more sideways acceleration (speed times turn rate, from the measured values) than grip 0.6 gives
(about 5.9 m/s2): median 10.3 m/s2 on crashed passes, 6.7 on clean ones, 98% of crashed passes above 5.9. On normal grip the learned line
through that corner already asks 7.7 m/s2. Crashed passes came in nearer the centre (4.5 against 14 cm off it) and steered harder (0.61
against 0.41 rad); before the patch both asked the same (about 3.4 m/s2). A speed limit only caps one factor: the car could still turn in
too hard, which is why the speed-limit runs crashed under their limit. Most of their lost time (1.5 of 1.9 s) was in the approach and exit
stretches, where the car hardly turns.

So the limits on changed stretches became **sideways-acceleration limits** (replaces the speed limits): on a changed stretch, at most what
the valid laps after the change asked there (90th percentile within the stretch, the measured turn rate is noisy); after a crash, 95% of
the limit that was in force (or of what the crash pass asked, without its last 0.5 s), lowered again on every crash. Fixed on the way: the
lap filter's fallback ran before the safe set's body-to-wall check, so on the patch stretch too few stored points could remain
(`no_safe_set`, run `car-v11-patch06lat-bug1`, stopped).

| Patch run | Laps finished after the patch | Median lap after (min to max) | Against laps 6 to 8 | Failures | Planner late |
|---|---|---|---|---|---|
| Speed limit, v1 (`car-v11-patch06tag-v1`) | 18 of 22 | 17.7 s (17.2 to 18.1) | +12% | 9, 10, 12, 17 | 241 of 4750 (5.1%) |
| **Sideways limit (`car-v11-patch06lat`)** | **18 of 22** | **16.4 s (15.8 to 17.1)** | **+2%** | 19, 20, 21, 29 | **445 of 4550 (9.8%)** |

- Same laps finished, 1.3 s faster per lap, inside the 5% target. No hard wall hit on any finished lap.
- The limit started too loose (clean laps measured up to about 7.3 m/s2) and came down by the crashes to 5.97 m/s2 on the patch stretch,
  close to the physical 5.9.
- **The planner fell behind more and more** in this run: late on about 24% of the steps near the end. Not explained yet; it must be fixed
  before the car (the Jetson is slower) and before more runs, because late plans change the car-matched timing.
- Not rerun yet: grip drop and no change with the sideways limit (both runs above used speed limits).

**Planner time fixed** (`808c667a`): the lap filter is now cached between attempts and the sideways-limit cost is one compiled call (per
step about 4.5 ms down to 0.2 ms on the laptop). Rerun of the patch (`car-v11-patch06lat2`): **19 of 22** laps after the patch (failures
at attempts 15, 16, 27), median 16.4 s before and 17.0 s after (+8%; laps 6 to 8 median 15.7 s), no hard wall hit; planner late on 35 of
4750 steps (0.7%), planning time 83 to 84 ms over the whole run, the same as without tags. Lap time after the patch varies between the
two sideways-limit runs (16.4 and 17.0 s). The crash at attempt 27 happened with the limit at 4.46 m/s2, well under the patch's grip: the
measured sideways demand (80 ms old values) does not catch every crash.


### D18. The real car, 7 and 8 December

Levine (`tracks/levine_self_straight`), speed cap 2.5 m/s, stop and train after every lap. Bags and run folders in
`~/sim_ws/keep/car-runs/2026-12-07/` (labelled, README) and `results/levine_self_straight/car-levine-*-laptop-*` (8 December). Videos in
`results/videos-car/`, figure `results/summary/car-laptop-v11-vs-bicycle.png`.

**7 December, planner on the Jetson.**
- Bicycle: with 10 cm kept to the walls it hit the inside wall corner at 15 m twice; with 20 cm it drove 10 learned laps in a row without a hit
  (26.6 to 29.3 s; the cap allows about 25 s).
- v11: warm-up laps fine, every learned attempt off the track. Planning in a real run took 91 to 98 ms per 100 ms step (95th percentile up to
  136 ms), so 75 to 90% of the commands came late and the car cut corners. Tried and not enough: memory filter on the GPU, 128 samples, the
  merged step. The timing check without the bag recorder and with the filter on the CPU showed 81 ms median, a real run is slower because the
  particle filter (GPU ray marching), the memory filter and the recorder share the Jetson.
- The VESC USB connection dropped out three times (wheel odometry, VESC status and particle-filter pose stop together; battery steady 11.7 V).
- Sensor check: wheel speed ratio 1.00 with the new particle filter (was 1.05); the IMU yaw scale is right (IMU and particle-filter turn rates
  agree within 3%), the suggested scale of 1.66 was a bad fit.

**8 December, planner on the laptop, car stack (bringup, particle filter, camera) on the Jetson.** Configs `configs/car/levine-*-laptop.yaml`.
- Planning on the laptop: bicycle 10.8 ms, v11 15.6 ms on wall power; 60 and 66 ms on battery at 77%; about 140 to 160 ms near 25% battery
  (the laptop throttles the CPU hard). Keep it plugged in or charged.
- Link: through a phone hotspot the position arrived with gaps up to 250 ms (phones relay and bunch the traffic). With the laptop as the
  access point and the phone tethered over USB for internet: ping about 2 ms, largest position gap 123 ms with the car standing still. Pushing the
  car around the loop with the laptop standing at one place gave gaps of 1.4 to 3.4 s behind the walls, so the laptop has to stay near the car.
- Drive mux timeout 0.2 s and VESC input timeout 0.5 s: if the laptop's commands stop, the car stops.
- **The car steers more than the planner's model expects.** `/drive` steering against the turning measured by the IMU (and by the particle
  filter heading): actual / commanded 1.33 to 1.41 (IMU) and 1.18 to 1.27 (particle filter, smoother), the same on the Jetson bags of 7 December.
  The command reaches the car's turning in 150 to 160 ms (the planner assumes 200 ms; the setting only takes whole 0.1 s steps). This explains the
  cut corners and the inside wall hits of both days. Fixed in the planner, not in the car's servo calibration (tuned for driving straight):
  `simulation.car.steering_scale` divides the angle sent to the car (`f24930b9`).
- Bicycle with steering scale 1.3: 4 learned laps in a row (29.0, 30.2, 28.6, 25.2 s) after the correction, then one off the track and one
  safety stop from a link gap.
- v11 with steering scale 1.3: in left turns v11 predicts only about two thirds of the heading change of the first 0.5 s (0.34 rad against 0.50
  actual; the corrected bicycle model 0.48), as if steering acted later than on the car (it learned the simulator's slower response). It cut the
  same corners with planning on time. With steering scale 1.5 for v11 only: 3 learned laps in a row, 27.7, 27.6, 27.5 s, after one stop for an
  obstacle 10 cm ahead in the first learned attempt.

| Real car, laptop, 8 December | Warm-up average | Learned laps finished | Learned median | Against its warm-up | Spread |
|---|---|---|---|---|---|
| bicycle (steering scale 1.3) | 30.3 s | 4 of 6 | 28.8 s | 5% faster | 5.0 s |
| v11 (steering scale 1.5) | 30.8 s | 3 of 4 | 27.6 s | 10% faster | 0.2 s |

Few laps: the steadier v11 laps are the clearest difference, the median needs more laps. The bicycle drove the fastest single lap (25.2 s).

Open: more laps of both; whether the 1.5 for v11 holds at higher speed; fine-tuning v11 on the car recordings (about 5 to 7 hours of work, a bag
to training-data converter does not exist yet); a change test on the car.

### D19. The real car at a 4 m/s cap, both models from the same warm-up (9 December)

Levine, planner on the laptop, speed cap 4 m/s, warm-up laps at 2 m/s (`warmup.max_speed: 2.0`, `max_lat_accel: 1.5`). Configs
`configs/car/levine-bicycle-laptop-4.yaml` (planner grip fixed at 0.6) and `levine-v11-laptop-4.yaml` (no fixed grip; memory tagging off).
The bicycle run started from scratch (`car-levine-bicycle-laptop-4-20261209-123340`, continued in `...-124715`); v11 resumed from the
bicycle's checkpoint after its 3 warm-up laps (`...-123340/checkpoints/trial-000003`; v11 runs `car-levine-v11-laptop-4-20261209-132656`
and `...-133625`), so both models learn from the same 3 warm-up laps (33.8, 33.9, 33.9 s). Onboard camera recorded on the Jetson
(`~/camera_bags/`), frames in `~/sim_ws/keep/car-runs/2026-12-09/camera/`.

Not counted: attempts stopped by a person or object near the car (bicycle 8 and 10, a person on camera in 10; v11 6), and bicycle 15 (did
not start). The bicycle's last two attempts (19, 20) slid wide with planning slowed by the low laptop battery (95th percentile 137 ms).
Otherwise planning was on time: median 62 ms (bicycle) and 70 ms (v11) per 100 ms step, laptop on power. Earlier tries that day: a
software stop in the first warm-up lap (`...-122528`, "Out of range float values are not JSON compliant: inf", not looked into), a VESC
dropout (`...-124117`), and two v11 starts stopped by an obstacle on the drive back to the start line.

| Real car, 4 m/s cap, 9 December | Learned attempts finished | Learned laps | Median | Against the 33.9 s warm-up |
|---|---|---|---|---|
| bicycle (fixed grip 0.6) | 6 of 14 | 22.8, 25.8, 30.7, 24.1, 24.1, 23.4 s | 24.1 s | 29% faster (best 33%) |
| v11 | 5 of 17 | 25.4, 25.3, 27.8, 26.5, 25.2 s | 25.4 s | 25% faster (best 26%) |

- Both slide off the outside of a turn, 0.6 to 0.8 m from the centre line. The bicycle: 6 of 8 slides end in the first left corner
  (5 to 9 m into the lap), none of its attempts after 11 finished. v11: 6 of 12 in that corner, 3 at the top (16 to 19 m), 3 in the bottom
  corners (40 to 48 m).
- Speed in the first left corner (average from 3 to 9 m): the bicycle went from about 2.7 to 3.0 to 3.4 m/s and stayed there. After four
  slides in a row in that corner (attempts 9 to 12), v11 slowed there from about 3.0 to 2.4 to 2.5 m/s for three attempts (13 to 15, lap 15
  finished), then went back to 2.4 to 2.9 m/s. So v11 does react to crashing at a place, the bicycle with its fixed grip does not, but the
  reaction did not last and v11 did not finish more laps.
- v11's laps are steadier (spread 2.6 s against 7.9 s) and about 1 s slower in median.

Figures: `results/summary/car-bicycle-fixed-grip-4ms.png`, `car-v11-4ms.png`, `car-corner-speed-v11-vs-bicycle.png`. Videos 6 to 11 in
`results/videos-car/` (map view, camera, both side by side; map and camera on one timeline).

Next: the same v11 run with the safe set tagged by its memory (`configs/car/levine-v11-laptop-4-tag.yaml`, `memory_tag: true`, D16/D17),
whose crash limits should keep the slowdown at a crash place. The tag state is not saved in checkpoints, so that run must not be resumed in
the middle. Then the 2.5 m/s runs of 8 December again with the camera recording and a shared warm-up, for videos.

**Memory tags on the car, later the same night.** Two fixes came out of the first try: a slide right after entering a stretch gave a
missing value that stopped the run, and the tag state was not saved in checkpoints, so a resume lost it (`82e5201c`); crash limits now
apply from the first crash instead of waiting for three finished learned laps (`fe307cc3`). Both tagged runs on Levine are marked invalid
(`INVALID.txt` in the run folders): the first lost its tags after a restart, the second ran with the laptop at 8% battery (planning 160 ms
per 100 ms step). In the second the crash limits worked from the first crash and v11 finished 5 more laps, but much slower: after the
reference laps the memory comparison flagged 10 to 14 of 15 stretches as changed and kept only the slowest laps in the safe set.
Nobody changed the car or the floor, so these flags cannot be checked against a known change. The comparison already matches place, speed,
turn rate and slip, so what is left is the car's recent history, slow planning, and small real drift (tyres, dust, battery); the reference
laps of that run were driven with late commands, so most flags are probably noise there. A run with a deliberate change (taped tyres) is
the test that would tell. Videos 12 to 17 in `results/videos-car/`.

### D20. A new track: a tight 21 m loop (10 December)

`tracks/newtrack` (new SLAM map of a loop of low tube barriers, 21.0 m, walls 0.52 to 0.66 m from the centre line, `planner.half_width`
0.54; path from one slow lap with `~/sim_ws/keep/fix-runs/bag_to_path.py`, kept within 0.2 m of the centre with `scripts/margin_raceline.py`,
then `scripts/make_track.py`). Configs `configs/car/newtrack-{bicycle,v11}-{25,35}.yaml` and `newtrack-v11-{25,35}-tag.yaml`: warm-up
1 m/s, caps 2.5 and 3.5 m/s; the bicycle at 3.5 m/s with the fixed grip 0.6 as in D19. All six runs learn from the same 3 warm-up laps
(the bicycle 2.5 run, `trial-000003`; 21.3 s each). Planner on the laptop, on power: 18 to 26 ms per step, no late steps.

Steering scale: v11 with Levine's 1.5 went out on the outside of the first left turn, with 1.15 it cut inside (both runs marked invalid);
1.3, the bicycle's value, is used for both models here. On this floor the car turns about 1.0 to 1.2 times the sent angle (Levine 1.3 to 1.4).

| New track | Learned attempts finished | Median lap |
|---|---|---|
| bicycle, 2.5 m/s | 17 of 17 | 9.9 s |
| v11, 2.5 m/s | 7 of 15 | 12.4 s |
| v11 with memory tags, 2.5 m/s | 11 of 17 (the last 6 in a row) | 14.7 s |
| bicycle, 3.5 m/s | 16 of 18 | 10.3 s |
| v11, 3.5 m/s | 5 of 16 | 15.5 s |
| v11 with memory tags, 3.5 m/s | 9 of 16 (2 ended with no safe stored states) | 14.3 s |

The cars never went above about 3 m/s, so the two caps behave much alike on this loop.

- Why v11 does worse here than on Levine: v11 spends 53 to 56% of its planning steps below 1.2 m/s (Levine 0 to 5%, the bicycle here 9 to
  23%). That is below its training (1.2 to 10 m/s, under 1% of the data below 1.5 m/s), where its learned correction fades out
  (`rssm_low_speed [0.8, 1.2]`). The steering also sits at the planner's limit (0.24 rad, about a 1.35 m turning circle, for turns of about
  1 m) on 11 to 18% of steps for both models (Levine 3%); the inside cuts at 4 to 12 m are there. Not the cause: prediction quality (v11's
  position error 1 s ahead 0.22 to 0.26 m, the same as on Levine; about 0.1 m bias to the inside), the LiDAR wall-clearance cost (the scan is
  under 0.35 m about as often as on Levine), planning time.
- Memory tags: crash limits from the first crash stopped repeats at the crash places (2.5 m/s: no failure at a limited place after the
  limit was set). Cost: slower laps; crashes while crawling give very low limits (0.2 to 0.3 m/s^2 sideways at the start). The memory
  comparison flagged 3 to 7 of 11 stretches per lap with no deliberate change (see above).
- After a crash the car hands over at 1.5 m/s (`planner.initial_speed`) and v11 often brakes hard and crawls out of the first turn; the
  bicycle never crashed at 2.5 m/s, so it never showed this.

Figure `results/summary/car-newtrack.png` (`make_newtrack_figure.py`). Videos 18 to 35 in `results/videos-car/`.

Open: a steering limit above 0.24 rad on this track (check that v11 was trained with larger angles first); a deliberate change in the middle of
a run (taped tyres) to test the memory comparison.

## E. Final pick, Spielberg, no change, no speed cap, 3 seeds

Mean of the last 3 learned laps; details in `IMPROVEMENT_PLAN.md`, section 1.

| Model | lambda pick | value pick |
|---|---|---|
| bicycle | 37.86 s | 33.13 s |
| v11 | 38.97 s (2 of 30 crashed) | 35.87 s (1 of 30 crashed) |

## Still to do

Open:

- On the real car: a deliberate change in the middle of a run (taped tyres) to test the memory comparison (D19, D20); the 2.5 m/s Levine runs again with the camera.
- D19: the "inf" logging error of the first 9 December run.
- D14: the prediction check on recordings with the new particle filter and at higher speed, after the next car session.
- D12/D15: the slippery patch. With the correction on from 1 m/s v11 does better than the bicycle (25 against 17 of 44), but still fails about half the laps.
- D13/D15: whether fading v11's correction at high speed removes the 110 to 112 m spins (still there in D15). Videos of the D15 runs.
- D10: why laps get slower in some runs (first v11 run, both bicycle runs) and not in the v11 repeat. A weight change and a slippery patch.
- D11: why the memory also drifts towards "low grip" over the laps when the grip never changes.
- D9: why v11 is slower than the bicycle at normal grip and what its grip readout has to do with it. 10 cm to the wall with v11, if hits come back.
- If there is time: A and B with 3 seeds, A on Spielberg at a 10 m/s cap, C with short queues, which sensor error matters most in D2.

Done since it was first listed here:

- C/D15: v11's correction on from 1 m/s on both tracks and all changes; now in the car configs.
- D11: the memory test on the v11 repeat. Prediction and memory swap hold in the second run.
- D10: the repeat of both runs. v11 is faster after the drop in both.
- Why v11 does not see the grip drop: only its grip readout misses most of it, its memory does carry the change (D11).
- D9: the check in the real car's recordings. They can neither confirm nor reject the tyre slip number (`HANDOFF.md`, step 4).
- D7: the speed limit on the first learned laps with the bicycle (D9, 10 of 10 laps).
- D3 and D4: wall contacts and laps that ended in growing swings. With the settings of D9 all learned laps of the seven later runs finished, with one
  hard wall hit (bicycle, first lap after the grip drop).
