# v11 with rssm_low_speed [3.0, 4.0] (Spielberg, no change, 10 m/s cap, 15 attempts, seeds 1-3)

Runs `demo-none-v11-<net|laps>-ls-s<seed>` and the control run `demo-none-bicycle-laps-s1-newcode`: code `cec5a592` (`src/` as in `10359c10`).
Runs `demo-none-v11-<net|laps>-s<seed>` and `demo-none-bicycle-laps-s1`: code `431c5c38`.

## The six low-speed runs

| Run | Attempts | Warm-up mean (s) | Learned attempts (s, X = no lap) | Last 3 learned (s) | Best learned (s) | Crashes |
|---|---|---|---|---|---|---|
| `demo-none-v11-net-ls-s1` | 15 | 38.30 | 40.0, 40.2, 40.8, 40.9, 40.1, 39.7, 39.8, 40.2, 51.0, 40.3 | 43.83 | 39.7 | 0/15 |
| `demo-none-v11-net-ls-s2` | 15 | 38.30 | 39.4, 39.6, 39.3, 39.6, 39.5, 40.1, 40.0, 39.9, 39.4, 39.4 | 39.57 | 39.3 | 0/15 |
| `demo-none-v11-net-ls-s3` | 15 | 38.30 | 39.9, 41.5, 42.2, 40.4, 39.4, X, 39.3, 39.2, 39.5, 39.4 | 39.37 | 39.2 | 1/15 (collision) |
| `demo-none-v11-laps-ls-s1` | 15 | 38.30 | X, 38.5, 38.9, 38.0, 38.4, X, 38.5, 38.2, 38.4, 38.4 | 38.33 | 38.0 | 2/15 (collision) |
| `demo-none-v11-laps-ls-s2` | 15 | 38.30 | X, 38.5, 38.4, 38.4, 38.3, 38.1, X, 38.0, 38.1, 38.2 | 38.10 | 38.0 | 2/15 (collision) |
| `demo-none-v11-laps-ls-s3` | 15 | 38.30 | 38.4, X, X, 38.6, 38.1, 38.3, 38.7, 38.6, 38.3, 38.5 | 38.47 | 38.1 | 2/15 (collision) |

| Config | Seeds | Warm-up mean (s) | Last 3 finished learned laps, per seed (s) | Mean ± std over seeds (s) | Minus warm-up (s) | Best lap, mean ± std (s) | Learned crashes per seed | Learned laps faster than warm-up mean |
|---|---|---|---|---|---|---|---|---|
| `demo-none-v11-net-ls` | 1, 2, 3 | 38.30 | 43.83, 39.57, 39.37 | 40.92 ± 2.52 | +2.62 | 39.40 ± 0.26 | 0, 0, 1 (1/30) | 0/29 |
| `demo-none-v11-laps-ls` | 1, 2, 3 | 38.30 | 38.33, 38.10, 38.47 | 38.30 ± 0.19 | +0.00 | 38.03 ± 0.06 | 2, 2, 2 (6/30) | 7/24 |

| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) | Crashes (learned) | Stops |
|---|---|---|---|---|---|---|---|
| `demo-none-v11-net-ls-s1` | 40.0, 40.2, 40.8, 40.9, 40.1, 39.7, 39.8, 40.2, 51.0, 40.3 | 43.83 | +5.53 | 39.7 | 10.15 | 0/10 | 1 |
| `demo-none-v11-net-ls-s2` | 39.4, 39.6, 39.3, 39.6, 39.5, 40.1, 40.0, 39.9, 39.4, 39.4 | 39.57 | +1.27 | 39.3 | 9.96 | 0/10 | 1 |
| `demo-none-v11-net-ls-s3` | 39.9, 41.5, 42.2, 40.4, 39.4, X, 39.3, 39.2, 39.5, 39.4 | 39.37 | +1.07 | 39.2 | 10.04 | 1/10 | 0 |
| `demo-none-v11-laps-ls-s1` | X, 38.5, 38.9, 38.0, 38.4, X, 38.5, 38.2, 38.4, 38.4 | 38.33 | +0.03 | 38.0 | 10.23 | 2/10 | 0 |
| `demo-none-v11-laps-ls-s2` | X, 38.5, 38.4, 38.4, 38.3, 38.1, X, 38.0, 38.1, 38.2 | 38.10 | -0.20 | 38.0 | 10.54 | 2/10 | 0 |
| `demo-none-v11-laps-ls-s3` | 38.4, X, X, 38.6, 38.1, 38.3, 38.7, 38.6, 38.3, 38.5 | 38.47 | +0.17 | 38.1 | 10.07 | 2/10 | 0 |

- `demo-none-v11-net-ls-s1` stop: #14 (51.0 s lap) 0.41 m/s at s = 105.8 m, 108 steps under 3 m/s
- `demo-none-v11-net-ls-s2` stop: #13 (39.9 s lap) 2.83 m/s at s = 105.2 m, 1 steps under 3 m/s
- `demo-none-v11-net-ls-s3` crash: #11 collision after 168 steps at s = 106.3 m, e_y = +0.90 m, 1.90 m/s
- `demo-none-v11-laps-ls-s1` crash: #6 collision after 126 steps at s = 112.0 m, e_y = -0.80 m, 7.39 m/s
- `demo-none-v11-laps-ls-s1` crash: #11 collision after 40 steps at s = 35.6 m, e_y = -0.82 m, 8.46 m/s
- `demo-none-v11-laps-ls-s2` crash: #6 collision after 126 steps at s = 112.0 m, e_y = -0.89 m, 8.08 m/s
- `demo-none-v11-laps-ls-s2` crash: #12 collision after 124 steps at s = 112.0 m, e_y = -0.81 m, 7.96 m/s
- `demo-none-v11-laps-ls-s3` crash: #7 collision after 125 steps at s = 112.0 m, e_y = -0.81 m, 7.82 m/s
- `demo-none-v11-laps-ls-s3` crash: #8 collision after 125 steps at s = 112.1 m, e_y = -0.78 m, 7.49 m/s

## Side by side with the runs without rssm_low_speed

Last 3 = mean ± sample std over the 3 seeds of each seed's last three finished learned laps. Warm-up mean 38.30 s in
every run. "Near-stops" = finished learned laps whose speed drops under 3 m/s at s = 105-111 m.

| Config | Code | Last 3 (s) | Minus warm-up (s) | Not finished, per seed (of 30 learned attempts) | Near-stops at s = 105-111 m | Collisions at s = 105-112 m | Collisions at s ≈ 36 m |
|---|---|---|---|---|---|---|---|
| v11 `net` | `431c5c38` | 41.52 ± 1.46 | +3.22 | 0, 0, 0 (0/30) | 3 laps (s1 #14, s2 #12, s2 #14) | 0 | 0 |
| v11 `net` + low speed | `cec5a592` | 40.92 ± 2.52 | +2.62 | 0, 0, 1 (1/30) | 2 laps (s1 #14, s2 #13) | 1 (s3 #11, at 1.90 m/s) | 0 |
| v11 `laps` | `431c5c38` | 38.26 ± 0.07 | -0.04 | 2, 2, 1 (5/30) | 0 | 2 (s1 #6, s3 #6) | 2 (s1 #7, s2 #12) |
| v11 `laps` + low speed | `cec5a592` | 38.30 ± 0.19 | +0.00 | 2, 2, 2 (6/30) | 0 | 5 (s1 #6, s2 #6, s2 #12, s3 #7, s3 #8) | 1 (s1 #11) |

The fifth collision of the old v11 `laps` runs is s2 #11 at s = 175.7 m.

## Control: bicycle "laps", seed 1, old and current code

| Run | Learned attempts (s, X = no lap) | Last 3 finished (s) | Minus warm-up (s) | Best (s) | Top speed (m/s) | Crashes (learned) | Stops |
|---|---|---|---|---|---|---|---|
| `demo-none-bicycle-laps-s1` | 38.0, 38.0, 37.0, 37.5, 37.4, 37.5, 37.2, 37.1, 37.1, 37.3 | 37.17 | -1.13 | 37.0 | 9.93 | 0/10 | 0 |
| `demo-none-bicycle-laps-s1-newcode` | 37.7, 38.1, 37.1, 37.0, 37.3, 37.2, 37.2, 37.5, 37.2, 37.2 | 37.30 | -1.00 | 37.0 | 10.12 | 0/10 | 0 |


## Share of learned steps at low speed in the runs without rssm_low_speed (code `431c5c38`)

| Run | Learned steps | Under 3 m/s | Under 4 m/s |
|---|---|---|---|
| `demo-none-v11-net-s1` | 4052 | 78 (1.92%) | 83 (2.05%) |
| `demo-none-v11-net-s2` | 4093 | 76 (1.86%) | 83 (2.03%) |
| `demo-none-v11-net-s3` | 4004 | 0 | 0 |
| `demo-none-v11-laps-s1` | 3239 | 0 | 0 |
| `demo-none-v11-laps-s2` | 3314 | 0 | 0 |
| `demo-none-v11-laps-s3` | 3585 | 0 | 0 |
| v11 `net`, 3 seeds | 12149 | 154 (1.27%) | 166 (1.37%) |
| v11 `laps`, 3 seeds | 10138 | 0 | 0 |

All of these steps are in the three near-stop laps at s = 105-111 m (`net` s1 #14, s2 #12, s2 #14).
