# Stage B (v11 `laps` variants) and stage C (speed cap), Spielberg, no change

Written 2026-12-03 from `python scripts/demo_report.py <runs>`. 15 attempts per run (5 warm-up + 10 learned), LiDAR
bridge, lockstep, retry mode. Warm-up laps in every run: 38.4, 38.3, 38.3, 38.2, 38.3 s (mean 38.30 s).
"Stops" = finished learned attempts with a speed under 3 m/s after the first 20 steps.

Code: `demo-none-v11-laps-s<seed>` and `demo-none-bicycle-laps-s1` ran on `431c5c38`; every other run here ran with
`src/` as in `10359c10` (HEAD `64661ffb` for the stage B seed 1 runs, `e7c02acd` for the rest; these commits differ
from `10359c10` only in `configs/demo/`, `scripts/` and `results/`).

## Stage B: v11 `laps` variants

Each variant extends `configs/demo/v11-cap10-laps.yaml` and changes one thing:

- `base`: nothing (rerun of the original config on the current code).
- `nocorr`: `planner.dynamics.rssm_low_speed: [50.0, 60.0]` (learned correction weight 0 at all driven speeds).
- `measstate`: `planner.dynamics.rssm_state: false`.
- `nocorr-measstate`: both.
- `noclear` (`rssm_clearance_weight: 0.0`) was not run: the condition for it was that variants 2, 3 and 4 all still
  crash or stop, and in seed 1 none of them did.

Seeds 2 and 3 were run for all three variants because each had 0 crashes and last 3 laps under 38.30 s in seed 1.

| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) | Crashes (learned) | Stops |
|---|---|---|---|---|---|---|---|
| `demo-none-v11-laps-s1` | X, X, 38.9, 38.7, 38.2, 38.4, 38.4, 38.0, 38.3, 38.7 | 38.33 | +0.03 | 38.0 | 10.14 | 2/10 | 0 |
| `demo-none-v11-laps-s2` | 38.8, 39.2, 38.3, 38.5, 38.3, X, X, 38.3, 38.3, 38.0 | 38.20 | -0.10 | 38.0 | 10.03 | 2/10 | 0 |
| `demo-none-v11-laps-s3` | X, 38.5, 38.7, 38.4, 38.4, 38.9, 38.6, 38.1, 38.3, 38.3 | 38.23 | -0.07 | 38.1 | 9.99 | 1/10 | 0 |
| `demo-none-v11-laps-base-s1` | 38.8, 38.7, 38.3, 37.9, 38.4, X, X, X, 38.1, 38.2 | 38.23 | -0.07 | 37.9 | 10.02 | 3/10 | 0 |
| `demo-none-v11-laps-nocorr-s1` | 39.1, 39.1, 38.5, 38.3, 38.1, 38.2, 38.2, 38.1, 38.1, 38.4 | 38.20 | -0.10 | 38.1 | 10.07 | 0/10 | 0 |
| `demo-none-v11-laps-nocorr-s2` | 39.1, 38.8, 38.6, 38.6, 38.3, 38.7, 38.4, 38.5, 38.2, 38.5 | 38.40 | +0.10 | 38.2 | 10.00 | 0/10 | 0 |
| `demo-none-v11-laps-nocorr-s3` | 39.2, 38.9, 38.5, 38.8, 38.6, 38.5, 38.3, 38.9, 38.6, 38.6 | 38.70 | +0.40 | 38.3 | 10.21 | 0/10 | 0 |
| `demo-none-v11-laps-measstate-s1` | 37.8, 37.8, 36.9, 36.8, 37.2, 37.0, 37.0, 37.3, 36.9, 37.1 | 37.10 | -1.20 | 36.8 | 10.19 | 0/10 | 0 |
| `demo-none-v11-laps-measstate-s2` | 37.9, 37.8, 37.8, 37.3, 37.2, X, 37.5, X, 37.0, 37.2 | 37.23 | -1.07 | 37.0 | 10.21 | 2/10 | 0 |
| `demo-none-v11-laps-measstate-s3` | 37.8, 38.0, 36.9, 37.2, 37.0, 36.9, 37.6, 37.1, 36.9, 36.9 | 36.97 | -1.33 | 36.9 | 10.11 | 0/10 | 0 |
| `demo-none-v11-laps-nocorr-measstate-s1` | 38.1, 37.7, 37.1, 37.4, 37.4, 37.1, 37.2, 37.5, 37.1, 37.0 | 37.20 | -1.10 | 37.0 | 9.87 | 0/10 | 0 |
| `demo-none-v11-laps-nocorr-measstate-s2` | 37.7, X, 38.2, 37.5, 37.4, X, 37.3, 37.2, 36.8, 37.3 | 37.10 | -1.20 | 36.8 | 10.00 | 2/10 | 0 |
| `demo-none-v11-laps-nocorr-measstate-s3` | 38.2, 37.8, 37.2, 37.1, 37.6, 37.0, 37.3, 37.1, 37.0, 36.9 | 37.00 | -1.30 | 36.9 | 9.98 | 0/10 | 0 |

- `demo-none-v11-laps-s1` crash: #6 collision after 124 steps at s = 112.0 m, e_y = -0.86 m, 7.78 m/s
- `demo-none-v11-laps-s1` crash: #7 collision after 39 steps at s = 36.3 m, e_y = -0.73 m, 8.53 m/s
- `demo-none-v11-laps-s2` crash: #11 collision after 199 steps at s = 175.7 m, e_y = -0.74 m, 7.71 m/s
- `demo-none-v11-laps-s2` crash: #12 collision after 38 steps at s = 35.6 m, e_y = -0.80 m, 8.33 m/s
- `demo-none-v11-laps-s3` crash: #6 collision after 123 steps at s = 109.4 m, e_y = -0.52 m, 6.47 m/s
- `demo-none-v11-laps-base-s1` crash: #11 collision after 40 steps at s = 35.6 m, e_y = -0.80 m, 8.20 m/s
- `demo-none-v11-laps-base-s1` crash: #12 collision after 124 steps at s = 112.1 m, e_y = -0.77 m, 8.42 m/s
- `demo-none-v11-laps-base-s1` crash: #13 collision after 38 steps at s = 35.2 m, e_y = -0.88 m, 9.37 m/s
- `demo-none-v11-laps-measstate-s2` crash: #11 collision after 39 steps at s = 36.0 m, e_y = -0.73 m, 5.85 m/s
- `demo-none-v11-laps-measstate-s2` crash: #13 collision after 119 steps at s = 110.0 m, e_y = -0.86 m, 4.43 m/s
- `demo-none-v11-laps-nocorr-measstate-s2` crash: #7 collision after 124 steps at s = 112.0 m, e_y = -0.82 m, 5.81 m/s
- `demo-none-v11-laps-nocorr-measstate-s2` crash: #11 collision after 39 steps at s = 36.0 m, e_y = -0.74 m, 5.47 m/s

Per variant (mean ± sample standard deviation over the seeds of "last 3 finished"):

| Variant | Code | Seeds | Last 3 finished (s) | Minus warm-up (s) | Crashes (learned) | Crashes at s 105–112 m | Crashes at s ≈ 36 m | Stops |
|---|---|---|---|---|---|---|---|---|
| original v11 `laps` | `431c5c38` | 1, 2, 3 | 38.26 ± 0.07 | −0.04 | 5/30 | 2 (s1 #6, s3 #6) | 2 (s1 #7, s2 #12) | 0 |
| `base` | current | 1 | 38.23 | −0.07 | 3/10 | 1 (#12) | 2 (#11, #13) | 0 |
| `nocorr` | current | 1, 2, 3 | 38.43 ± 0.25 | +0.13 | 0/30 | 0 | 0 | 0 |
| `measstate` | current | 1, 2, 3 | 37.10 ± 0.13 | −1.20 | 2/30 | 1 (s2 #13) | 1 (s2 #11) | 0 |
| `nocorr-measstate` | current | 1, 2, 3 | 37.10 ± 0.10 | −1.20 | 2/30 | 1 (s2 #7) | 1 (s2 #11) | 0 |

- `nocorr`: no crash in 30 learned attempts; last 3 laps slower than the warm-up in seeds 2 (+0.10 s) and 3 (+0.40 s).
- `measstate` and `nocorr-measstate`: no crash in seeds 1 and 3, two collisions each in seed 2, at the same two
  places as the original runs (s ≈ 110–112 m and s ≈ 36 m). Lap times are close to the bicycle `laps` runs
  (37.11 ± 0.05 s on `431c5c38`).
- The fifth original collision (s2 #11, s = 175.7 m) has no counterpart in the new runs.
- One run per variant and seed.

## Stage C: speed cap, bicycle `laps`, seed 1

`nocap`: `planner.safety_speed_cap: null`. `cap12`: `planner.safety_speed_cap: 12.0`. One run each.

| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) | Crashes (learned) | Stops |
|---|---|---|---|---|---|---|---|
| `demo-none-bicycle-laps-s1` | 38.0, 38.0, 37.0, 37.5, 37.4, 37.5, 37.2, 37.1, 37.1, 37.3 | 37.17 | -1.13 | 37.0 | 9.93 | 0/10 | 0 |
| `demo-none-bicycle-laps-s1-newcode` | 37.7, 38.1, 37.1, 37.0, 37.3, 37.2, 37.2, 37.5, 37.2, 37.2 | 37.30 | -1.00 | 37.0 | 10.12 | 0/10 | 0 |
| `demo-none-bicycle-laps-nocap-s1` | 36.7, 37.3, 33.9, 33.8, 31.8, 31.5, 30.4, 30.1, 29.7, 29.3 | 29.70 | -8.60 | 29.3 | 13.32 | 0/10 | 0 |
| `demo-none-bicycle-laps-cap12-s1` | 37.0, 37.0, 34.5, 34.0, 33.1, 32.4, 33.0, 32.4, 32.3, 32.4 | 32.37 | -5.93 | 32.3 | 11.68 | 0/10 | 0 |


| Cap | Last 3 finished (s) | Relative to 10 m/s, current code (37.30 s) | Relative to 10 m/s, `431c5c38` (37.17 s) | Top speed (m/s) | Crashes |
|---|---|---|---|---|---|
| 10 m/s (`-s1-newcode`) | 37.30 | – | +0.13 | 10.12 | 0/10 |
| 12 m/s | 32.37 | −4.93 | −4.80 | 11.68 | 0/10 |
| none | 29.70 | −7.60 | −7.47 | 13.32 | 0/10 |

- Without a cap the lap time is still falling at the end of the run (30.1, 29.7, 29.3 s); 15 attempts do not show
  where it levels off.
- With the 12 m/s cap the last five laps are 32.3–33.0 s.
