# Videos of the setup tests on Levine (simulation, 2 December 2026)

Each video is one run at about 2x speed, drawn from the saved data. The first 3 laps of videos 3 to 11 are warm-up laps from a simple
planner that follows the middle of the hallway; the learned planner starts with attempt 4. Videos 1 and 2 reuse saved warm-up laps.
In videos 3 to 11 the car is drawn at the planner's start state, about 0.28 s ahead of where it was measured. Details and numbers:
`docs/ABLATIONS.md`, sections D2 to D6. One run each, so small differences between setups mean nothing.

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
