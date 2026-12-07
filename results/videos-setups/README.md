# Videos of the setup tests on Levine (simulation, 2 and 3 December 2026)

Each video is one run at about 2x speed, drawn from the saved data. The first 3 laps of videos 3 to 16 are warm-up laps from a simple
planner that follows the middle of the hallway; the learned planner starts with attempt 4. Videos 1 and 2 reuse saved warm-up laps.
In videos 3 to 16 the car is drawn at the planner's start state, about 0.28 s ahead of where it was measured. Details and numbers:
`docs/ABLATIONS.md`, sections D2 to D8. One run each, except 14 to 16, which are the same settings run three times, so small differences between setups mean nothing.

| File | Model | Setup | Learned laps finished |
|---|---|---|---|
| `1-no-delay` | bicycle | no delay, exact sensors, the simulator waits for the planner | 13/13 |
| `2-delay-200ms` | bicycle | as 1, commands act 200 ms late | 13/13 |
| `3-realtime-exact` | bicycle | real time (200 ms plus planning time), exact sensors | 10/10 |
| `4-realtime-noise` | bicycle | as 3, with sensor noise | 5/10 |
| `5-speed-command-fix` | bicycle | as 3, speed command built from the predicted speed | 10/10 |
| `6-matched-bicycle` | bicycle | simulator matched to the real car | 6/10 |
| `7-matched-wheel-bicycle` | bicycle | as 6, 5% wheel speed error corrected | 8/10 |
| `8-matched-v11` | v11 | as 6; the run ended with a planner error | 0/1 |
| `9-matched-wheel-v11` | v11 | as 7, planner error fixed | 0/10 |
| `10-v11-no-correction` | v11 | as 9, learned correction off | 10/10 |
| `11-v11-memory-fix` | v11 | as 9, memory timing fixed (`rssm_delay_steps: 3`) | 9/10; two more runs with the same settings: 5/10 and 0/17 (see D6) |
| `12-grip-drop-v11` | v11 | as 11, grip set to drop to 0.7 after 8 finished laps; it never dropped, because no learned lap finished | 0/17 |
| `13-grip-drop-bicycle` | bicycle | as 7, grip drops to 0.7 after 8 finished laps (after attempt 14) | 5/11 before the drop, 1/6 after |
| `14-v11-slow-first-laps` | v11 | as 11, speed limit of 3.7 m/s until two learned laps have finished | 8/10 |
| `15-v11-slow-first-laps-repeat1` | v11 | as 14, run again | 10/10 |
| `16-v11-slow-first-laps-repeat2` | v11 | as 14, run again | 10/10 |
| `17-v11-steering-slip` | v11 | as 14, steering sent gradually and slip with the tyre grip (see D9) | 10/10, none with a hard wall hit |
| `18-v11-steering-slip-repeat` | v11 | as 17, run again | 10/10, none with a hard wall hit |
| `19-bicycle-steering-slip` | bicycle | as 17, with the bicycle model | 10/10, none with a hard wall hit |
| `20-grip-drop-v11-fixed` | v11 | as 17, grip drops to 0.7 after 8 finished laps | 27/27, 22 of them after the drop |
| `21-grip-drop-bicycle-fixed` | bicycle | as 19, grip drops to 0.7 after 8 finished laps | 27/27, 22 of them after the drop |
| `22-grip-drop-v11-repeat` | v11 | as 20, run again | 27/27, 22 of them after the drop, none with a hard wall hit |
| `23-grip-drop-bicycle-repeat` | bicycle | as 21, run again | 27/27, 22 of them after the drop, one with a hard wall hit (attempt 9) |
| `24-patch-v11-memory-tags` | v11 | as 17, slippery patch (grip 0.6, 6 m) from attempt 9, safe set tagged by v11's memory, speed limit lowered after every crash (D17, v1) | 26/30, 18 of 22 after the patch, none with a hard wall hit |
| `25-patch-v11-memory-tags-raise` | v11 | as 24, limit lowered only once and raised 0.1 m/s after 3 clean passes (D17, v2, not kept) | 24/30, 16 of 22 after the patch, none with a hard wall hit |
| `26-grip-drop-v11-memory-tags` | v11 | as 20, with the memory tags | 30/30, 22 of them after the drop, none with a hard wall hit |
| `27-no-change-v11-memory-tags` | v11 | as 17, with the memory tags | 13/13, none with a hard wall hit |

A finished lap can include a wall hit (D7). Videos with a grip change also show the actual grip and the grip of the model. In videos 20 and 22 the orange line is the grip readout, one small output of v11; the planner uses v11's whole memory, not this number (`docs/ABLATIONS.md`, D11). The lap-time graph of videos 20 to 23 goes up to 25 s, of videos 24 to 27 from 13 to 22 s, in the others it ends at 21 s.
