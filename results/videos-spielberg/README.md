# Videos of the Spielberg runs (simulator, 3 and 4 December 2026)

Each video is one whole run at about 2x speed, drawn from the saved data with `scripts/render_setup_video.py`: the car on the map
(colour = speed), the lap time of every attempt (red x = did not finish), and for v11 its grip readout against the true grip. Lockstep
simulator, 10 m/s cap, 25 attempts: 5 warm-up laps, then the learned planner. The change comes after 8 finished laps and the planner
is not told. Settings and results: `docs/ABLATIONS.md`, D13. Run 1 of the bicycle is the teammate's run (`demo-final-bicycle-laps-*-s1`).

| File | Model | Condition | Learned laps finished |
|---|---|---|---|
| `1-patch-v11-run1` | v11 | patch, grip 0.6 at 85-115 m | 19 of 20 (one crash at 36 m, not on the patch) |
| `2-patch-bicycle-run1` | bicycle | patch | 8 of 20 |
| `3-grip-v11-run1` | v11 | grip drops to 0.7 | 20 of 20 |
| `4-grip-bicycle-run1` | bicycle | grip drops to 0.7 | 13 of 20 |
| `5-patch-v11-run2` | v11 | patch | 20 of 20 |
| `6-patch-bicycle-run2` | bicycle | patch | 8 of 20 |
| `7-grip-v11-run2` | v11 | grip drops to 0.7 | 19 of 20 |
| `8-grip-bicycle-run2` | bicycle | grip drops to 0.7 | 7 of 20 |
| `9-none-v11-run1` | v11 | no change | 16 of 20 |
| `10-none-bicycle-run1` | bicycle | no change | 20 of 20 |
| `11-none-v11-run2` | v11 | no change | 18 of 20 |
| `12-none-bicycle-run2` | bicycle | no change | 20 of 20 |

Best pair to show: 5 and 6 (the patch, v11 against the bicycle), then 3 and 4 (the grip drop). The v11 grip line stays near 1.0 on the patch
runs because it is the average over a whole lap, and the patch is about 10% of the lap; the planner uses v11's memory, not this number.
