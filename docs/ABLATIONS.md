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

## E. Final pick, Spielberg, no change, no speed cap, 3 seeds

Mean of the last 3 learned laps; details in `IMPROVEMENT_PLAN.md`, section 1.

| Model | lambda pick | value pick |
|---|---|---|
| bicycle | 37.86 s | 33.13 s |
| v11 | 38.97 s (2 of 30 crashed) | 35.87 s (1 of 30 crashed) |

## Still to do

- A and B with 3 seeds.
- A on Spielberg at a 10 m/s cap.
- D with short queues and the timing fix: one setup difference at a time, the track limit first. C with short queues.
