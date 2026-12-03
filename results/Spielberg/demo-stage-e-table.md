# Stage E: v11 `laps` with `rssm_clearance_weight: 0.0`, and bicycle `net` under the lap-8 changes

Written 2026-12-03 from `python scripts/demo_report.py [--change-lap 8] <runs>`. Spielberg, LiDAR bridge, lockstep,
retry mode, one run per config and seed. HEAD `6a2a8f4b`, `src/` as in `10359c10` (same as stages A–D). Warm-up laps
in every run: 38.4, 38.3, 38.3, 38.2, 38.3 s (mean 38.30 s). No bag and no video for these runs.

## 1. v11 `laps`, `noclear` (`configs/demo/v11-cap10-laps-noclear.yaml`), 15 attempts, seeds 1–3

| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) | Crashes (learned) | Stops |
|---|---|---|---|---|---|---|---|
| `demo-none-v11-laps-noclear-s1` | 38.6, 39.0, 38.2, 39.0, X, X, 38.3, X, X, X | 38.50 | +0.20 | 38.2 | 10.02 | 5/10 | 0 |
| `demo-none-v11-laps-noclear-s2` | 38.6, X, 38.8, 38.3, 38.1, 38.3, 38.3, 38.3, 38.2, 38.3 | 38.27 | -0.03 | 38.1 | 10.56 | 1/10 | 0 |
| `demo-none-v11-laps-noclear-s3` | 38.6, 38.5, X, 38.0, 38.2, 38.2, 38.3, 38.0, 38.1, 38.1 | 38.07 | -0.23 | 38.0 | 10.03 | 1/10 | 0 |

- `demo-none-v11-laps-noclear-s1` crash: #10 collision after 125 steps at s = 112.1 m, e_y = -0.74 m, 7.65 m/s
- `demo-none-v11-laps-noclear-s1` crash: #11 collision after 38 steps at s = 36.3 m, e_y = -0.88 m, 8.68 m/s
- `demo-none-v11-laps-noclear-s1` crash: #13 collision after 126 steps at s = 112.0 m, e_y = -0.81 m, 7.72 m/s
- `demo-none-v11-laps-noclear-s1` crash: #14 collision after 39 steps at s = 36.7 m, e_y = -0.80 m, 8.66 m/s
- `demo-none-v11-laps-noclear-s1` crash: #15 collision after 38 steps at s = 35.6 m, e_y = -0.79 m, 8.75 m/s
- `demo-none-v11-laps-noclear-s2` crash: #7 collision after 125 steps at s = 112.1 m, e_y = -0.68 m, 8.10 m/s
- `demo-none-v11-laps-noclear-s3` crash: #8 collision after 123 steps at s = 112.0 m, e_y = -0.87 m, 7.25 m/s

Next to the earlier v11 `laps` runs (per-run rows in `demo-stage-bc-table.md`; mean ± sample standard deviation over
the seeds of "last 3 finished"):

| Variant | Code | Seeds | Last 3 finished (s) | Minus warm-up (s) | Crashes (learned) | Crashes at s 105–112 m | Crashes at s ≈ 36 m | Stops |
|---|---|---|---|---|---|---|---|---|
| original v11 `laps` | `431c5c38` | 1, 2, 3 | 38.26 ± 0.07 | −0.04 | 5/30 | 2 | 2 | 0 |
| `base` | current | 1 | 38.23 | −0.07 | 3/10 | 1 | 2 | 0 |
| `nocorr` | current | 1, 2, 3 | 38.43 ± 0.25 | +0.13 | 0/30 | 0 | 0 | 0 |
| `measstate` | current | 1, 2, 3 | 37.10 ± 0.13 | −1.20 | 2/30 | 1 | 1 | 0 |
| `nocorr-measstate` | current | 1, 2, 3 | 37.10 ± 0.10 | −1.20 | 2/30 | 1 | 1 | 0 |
| `noclear` | current | 1, 2, 3 | 38.28 ± 0.22 | −0.02 | 7/30 | 4 (s1 #10, s1 #13, s2 #7, s3 #8) | 3 (s1 #11, #14, #15) | 0 |

- `noclear` crashes in every seed, at the same two places as before (s ≈ 112.0–112.1 m and s ≈ 35.6–36.7 m), all
  on the negative e_y side.
- Seed 1 ends with three crashes in the last three attempts (#13, #14, #15); its "last 3 finished" (38.2, 39.0,
  38.3 s) are attempts 8, 9 and 12.

## 2. Bicycle `net` (`configs/demo/bicycle-cap10-net.yaml`) under the two changes, seed 1, 25 attempts

| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) | Crashes (learned) | Stops |
|---|---|---|---|---|---|---|---|
| `demo-final-bicycle-net-gripdrop-s1` | 38.0, 38.8, 38.8, 41.1, 41.1, X, 39.9, 39.4, 39.7, X, X, X, X, 39.8, X, X, X, X, X, X | 39.63 | +1.33 | 38.0 | 9.99 | 11/20 | 0 |
| `demo-final-bicycle-net-patch-s1` | 38.3, 38.3, 38.9, 40.8, 39.7, X, X, X, X, X, X, X, X, X, X, X, X, X, X, X | 39.80 | +1.50 | 38.3 | 9.92 | 15/20 | 0 |

- `demo-final-bicycle-net-gripdrop-s1` crash: #11 collision after 281 steps at s = 244.0 m, e_y = -0.89 m, 8.34 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #15 collision after 131 steps at s = 114.4 m, e_y = +0.87 m, 2.75 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #16 collision after 44 steps at s = 39.5 m, e_y = +0.87 m, 3.60 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #17 collision after 44 steps at s = 39.1 m, e_y = +0.95 m, 7.10 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #18 collision after 45 steps at s = 39.8 m, e_y = +0.92 m, 8.68 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #20 collision after 43 steps at s = 39.0 m, e_y = +0.88 m, 2.99 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #21 collision after 42 steps at s = 38.4 m, e_y = +0.91 m, 3.76 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #22 collision after 43 steps at s = 39.0 m, e_y = +0.92 m, 8.42 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #23 collision after 43 steps at s = 39.6 m, e_y = +0.91 m, 8.24 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #24 collision after 41 steps at s = 38.2 m, e_y = +0.93 m, 2.57 m/s
- `demo-final-bicycle-net-gripdrop-s1` crash: #25 collision after 42 steps at s = 39.2 m, e_y = +0.80 m, 5.35 m/s
- `demo-final-bicycle-net-patch-s1` crash: #11 collision after 129 steps at s = 112.8 m, e_y = +0.95 m, 2.39 m/s
- `demo-final-bicycle-net-patch-s1` crash: #12 collision after 126 steps at s = 112.8 m, e_y = +0.91 m, 2.49 m/s
- `demo-final-bicycle-net-patch-s1` crash: #13 collision after 128 steps at s = 114.1 m, e_y = +0.94 m, 7.03 m/s
- `demo-final-bicycle-net-patch-s1` crash: #14 collision after 127 steps at s = 112.4 m, e_y = +0.90 m, 1.89 m/s
- `demo-final-bicycle-net-patch-s1` crash: #15 collision after 127 steps at s = 112.8 m, e_y = +0.89 m, 2.08 m/s
- `demo-final-bicycle-net-patch-s1` crash: #16 collision after 126 steps at s = 112.7 m, e_y = +0.92 m, 6.76 m/s
- `demo-final-bicycle-net-patch-s1` crash: #17 collision after 126 steps at s = 112.7 m, e_y = +0.96 m, 1.87 m/s
- `demo-final-bicycle-net-patch-s1` crash: #18 collision after 127 steps at s = 113.2 m, e_y = +0.88 m, 2.59 m/s
- `demo-final-bicycle-net-patch-s1` crash: #19 collision after 126 steps at s = 113.2 m, e_y = +0.96 m, 2.46 m/s
- `demo-final-bicycle-net-patch-s1` crash: #20 collision after 125 steps at s = 112.5 m, e_y = +0.91 m, 6.93 m/s
- `demo-final-bicycle-net-patch-s1` crash: #21 collision after 126 steps at s = 113.2 m, e_y = +0.93 m, 3.49 m/s
- `demo-final-bicycle-net-patch-s1` crash: #22 collision after 126 steps at s = 113.0 m, e_y = +0.90 m, 2.17 m/s
- `demo-final-bicycle-net-patch-s1` crash: #23 collision after 124 steps at s = 112.5 m, e_y = +0.92 m, 6.89 m/s
- `demo-final-bicycle-net-patch-s1` crash: #24 collision after 124 steps at s = 113.0 m, e_y = +0.95 m, 7.08 m/s
- `demo-final-bicycle-net-patch-s1` crash: #25 collision after 124 steps at s = 112.6 m, e_y = +0.90 m, 1.85 m/s

| Run | Learned laps before the change (s) | Mean (s) | Crashes | Laps after the change (s) | Mean (s) | Last 3 finished (s) | Crashes |
|---|---|---|---|---|---|---|---|
| `demo-final-bicycle-net-gripdrop-s1` | 38.0, 38.8, 38.8 | 38.53 | 0/3 | 41.1, 41.1, X, 39.9, 39.4, 39.7, X, X, X, X, 39.8, X, X, X, X, X, X | 40.17 | 39.63 | 11/17 |
| `demo-final-bicycle-net-patch-s1` | 38.3, 38.3, 38.9 | 38.50 | 0/3 | 40.8, 39.7, X, X, X, X, X, X, X, X, X, X, X, X, X, X, X | 40.25 | n/a | 15/17 |

In the first table "last 3 finished" is over the whole run; for the patch run that is 38.9, 40.8, 39.7 s, of which
38.9 s is from before the change (only two laps finish after it).

The change was applied after 8 finished laps in both runs: `conditions.jsonl` has the `lap: 8` event and the bridge
log has `vehicle condition set to {'mu': 0.7, 'mass_ratio': 1.0}` / `60 friction zones set` at the same time.

Next to the `laps` runs of stage D (same seed, same scenarios; before = learned attempts 6–8, after = 9–25):

| Scenario | Config | Laps before (s) | Mean before (s) | Finished laps after (s) | Mean after (s) | Last 3 finished after (s) | Crashes before | Crashes after | Last finished lap |
|---|---|---|---|---|---|---|---|---|---|
| grip drop | `laps` | 37.8, 37.9, 37.3 | 37.67 | 38.3, 38.5, 38.3, 38.3, 38.4, 38.7, 38.5, 38.9, 39.0, 39.0 | 38.59 | 38.97 | 0/3 | 7/17 | attempt 25 |
| grip drop | `net` | 38.0, 38.8, 38.8 | 38.53 | 41.1, 41.1, 39.9, 39.4, 39.7, 39.8 | 40.17 | 39.63 | 0/3 | 11/17 | attempt 19 |
| patch | `laps` | 37.8, 37.9, 37.3 | 37.67 | 37.6, 37.7, 37.6, 37.7, 37.3 | 37.58 | 37.53 | 0/3 | 12/17 | attempt 15 |
| patch | `net` | 38.3, 38.3, 38.9 | 38.50 | 40.8, 39.7 | 40.25 | n/a (2 laps) | 0/3 | 15/17 | attempt 10 |

Where the crashes after the change are:

| Scenario | Config | s = 112–116 m | s = 38–41 m | Elsewhere |
|---|---|---|---|---|
| grip drop | `laps` | 3 (#18, #19, #20) | 3 (#17, #22, #24) | 1 (#11, s = 222.4 m) |
| grip drop | `net` | 1 (#15) | 9 (#16, #17, #18, #20–#25) | 1 (#11, s = 244.0 m) |
| patch | `laps` | 12 (#11, #12, #16–#25) | 0 | 0 |
| patch | `net` | 15 (#11–#25) | 0 | 0 |

- In all four runs the first two attempts after the change (9 and 10) finish; the first crash is attempt 11.
- Patch: both configs end in an unbroken series of crashes at the end of the patch (s = 112.4–115.3 m), `laps` from
  attempt 16, `net` from attempt 11.
- Grip drop, `net`: the last six attempts (#20–#25) all crash at s = 38–40 m after 41–43 steps.
- All crashes after the change are on the positive e_y side except attempt 11 of the two grip-drop runs.
- One run each; 17 attempts after the change.
