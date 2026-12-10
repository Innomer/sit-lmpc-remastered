# Videos of the real car, Levine, 7 December 2026

Made from the car runs in `~/sim_ws/keep/car-runs/2026-12-07/` (bags and run folders, see the README there) with
`scripts/render_setup_video.py` on the map `tracks/levine_self_straight`. 3x speed. Planner on the Jetson in all of them.

| File | Run | Content |
|---|---|---|
| `0-car-day-2026-12-07.mp4` | 02, then 05, 08, 11 | the whole day: bicycle, then all v11 runs |
| `1-car-bicycle.mp4` | 02 (contains the attempts of 01) | bicycle: wall corner hit at attempt 6 with 10 cm to the walls; from attempt 7 on 20 cm, 10 learned laps in a row without a hit |
| `2-car-v11-jetson-all.mp4` | 05, 08, 11 | the three v11 videos below, joined |
| `2a-car-v11-cpu-filter.mp4` | 05 | v11, memory filter on the CPU: warm-up fine, learned laps off the track, about 80% of the commands late |
| `2b-car-v11-gpu-filter.mp4` | 08 | v11, filter on the GPU, 128 samples: about 90% late, off the track |
| `2c-car-v11-merged-step.mp4` | 11 | v11, merged planner step: about 75% late, off the track |

| `3-car-laptop-bicycle.mp4` | `car-levine-bicycle-laptop-20261208-190048` | 8 December, planner on the laptop: bicycle. Attempts 4-9 are from an earlier session; the laps compared start at attempt 10: 29.0, 30.2, 28.6, 25.2 s |
| `4-car-laptop-v11.mp4` | `car-levine-v11-laptop-20261208-195921` | 8 December, planner on the laptop: v11, learned laps 27.7, 27.6, 27.5 s |
| `5-car-laptop-bicycle-then-v11.mp4` | both | the two above, joined |

Comparison figure: `results/summary/car-laptop-v11-vs-bicycle.png` (`make_car_laptop_figure.py`): warm-up 30.3 s (bicycle) and 30.8 s (v11);
learned median 28.8 s (5% faster than its warm-up, spread 5.0 s) against 27.6 s (10% faster, spread 0.2 s); few laps.

Not rendered: runs 04, 07, 10 (VESC dropouts after a lap or less), 06 (one attempt), 03 and 09 (no bag).

## 9 December: bicycle model with a fixed grip, speed cap 4 m/s

Run `car-levine-bicycle-laptop-4-20261209-124715` (it holds every attempt, 1-7 first driven in `...-123340`). Planner on the laptop, warm-up at 2 m/s.
Videos 6 and 7 share one timeline (3x speed, 20 fps, 2159 frames each), so they can be played side by side.

| File | Content |
|---|---|
| `6-car-bicycle-fixed-grip-4ms.mp4` | map view with the lap times filling in |
| `7-car-bicycle-fixed-grip-4ms-camera.mp4` | onboard RealSense camera for the same attempts (frames from the Jetson image bags in `~/sim_ws/keep/car-runs/2026-12-09/camera/`, made with `keep/fix-runs/camera_video.py`) |
| `8-car-bicycle-fixed-grip-4ms-side-by-side.mp4` | 6 and 7 in one video |

Warm-up 33.9 s average; learned laps 22.8, 25.8, 30.7, 24.1, 24.1, 23.4 s. Attempt 8: something 0.24 m from the car (not on camera);
attempt 10: a person in the hallway (on camera); attempt 15: did not start; 12-14 and 16-20 slid wide, mostly in the first left corner
(19 and 20 with planning slowed by the low laptop battery). Figure: `results/summary/car-bicycle-fixed-grip-4ms.png`.

## 9 December: world model v11, speed cap 4 m/s

Run `car-levine-v11-laptop-4-20261209-133625` (attempts 4-8 first driven in `...-132656`), resumed from the bicycle run's warm-up
checkpoint, so both models share warm-up laps 1-3. Planner on the laptop. Memory tagging off. Videos 9 and 10 share one timeline
(3x speed, 20 fps, 2424 frames each); the camera frames for v11 come from the Jetson bag `levine-20261209-132653`.

| File | Content |
|---|---|
| `9-car-v11-4ms.mp4` | map view with the lap times filling in |
| `10-car-v11-4ms-camera.mp4` | onboard camera for the same attempts |
| `11-car-v11-4ms-side-by-side.mp4` | 9 and 10 in one video |

Learned laps 25.4, 25.3, 27.8, 26.5, 25.2 s (5 of 17 finished; attempt 6, an object near the car at the start, left out). The other 12
slid wide: 6 in the first left corner, 3 at the top, 3 in the bottom corners. After four slides in a row (9-12) v11 slowed down in the
first left corner for three attempts (about 3.0 to 2.4 m/s); the bicycle model never did. Figures: `results/summary/car-v11-4ms.png`,
`results/summary/car-corner-speed-v11-vs-bicycle.png`.

## 9 December: v11 with memory tags (safe set tagged by v11's memory), speed cap 4 m/s

| Files | Run | Content |
|---|---|---|
| `12-…tag-4ms.mp4`, `13-…-camera.mp4`, `14-…-side-by-side.mp4` | `car-levine-v11-laptop-4-tag-20261209-225512` | tags active for attempts 4-7 only: a nan logging bug stopped the run at the first slide and the restart lost the tag state, so 8-20 ran without tags (both fixed in 82e5201c) |
| `15-…tag2-4ms.mp4`, `16-…-camera.mp4`, `17-…-side-by-side.mp4` | `car-levine-v11-laptop-4-tag-20261209-233502` | crash limits from the first crash (fe307cc3) plus the memory comparison from attempt 11; more laps finished, much slower. Laptop at 8% battery: planning 0.16 s per 0.1 s step, so the map video's lap times count steps (about 1.6x too short); the camera video takes real step times from the run's `car_log.npz` and shows real lap times. The memory comparison flagged 10-14 of 15 stretches as changed with no real change (reference laps not comparable), which kept only the slowest laps in the safe set. Marked INVALID as a result. |

## 10 December: new track (`tracks/newtrack`, 21 m loop with yellow tube barriers), speed cap 2.5 m/s

All three runs learn from the same 3 warm-up laps at 1 m/s (bicycle run, `trial-000003`). Map and camera videos share one timeline.

| Files | Run | Result |
|---|---|---|
| `18`/`19`/`20-newtrack-bicycle-25*` | `car-newtrack-bicycle-25-20261210-004546` | 17 of 17 learned laps, median 9.9 s (warm-up 21.3 s) |
| `21`/`22`/`23-newtrack-v11-25*` | `car-newtrack-v11-25-20261210-010805` | 7 of 15, median 12.4 s; camera starts after attempt 4 (grey screen) |
| `24`/`25`/`26-newtrack-v11-tag-25*` | `car-newtrack-v11-25-tag-20261210-011545` | memory tags on: 11 of 17, median 14.7 s, the last 6 in a row |

## 10 December: new track, speed cap 3.5 m/s (same shared warm-up)

| Files | Run | Result |
|---|---|---|
| `27`/`28`/`29-newtrack-bicycle-35*` | `car-newtrack-bicycle-35-20261210-014014` | 16 of 18, median 10.3 s |
| `30`/`31`/`32-newtrack-v11-35*` | `car-newtrack-v11-35-20261210-014609` | 5 of 16, median 15.5 s |
| `33`/`34`/`35-newtrack-v11-tag-35*` | `car-newtrack-v11-35-tag-20261210-015223` | memory tags on: 9 of 16, median 14.3 s |

Summary figure for the new track: `results/summary/car-newtrack.png`; details in `docs/ABLATIONS.md`, D20.
