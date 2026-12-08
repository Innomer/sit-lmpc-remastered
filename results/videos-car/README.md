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

Not rendered: runs 04, 07, 10 (VESC dropouts after a lap or less), 06 (one attempt), 03 and 09 (no bag).
