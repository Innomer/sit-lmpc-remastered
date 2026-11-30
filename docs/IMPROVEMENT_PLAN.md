# Improvement plan: lap improvement, then risk-aware world-model planning

Branch `world-model`. Started 2026-11-30 from a review of the branch (README, `docs/WORLD_MODEL_RSSM.md`,
`EXPERIMENTS.md` entries 1–46, planner and safe-set code, rssm-v12–v14 logs). Each item below is updated when it is
worked on: files changed, runs, outcome. Entry numbers refer to `EXPERIMENTS.md`.

## Status

| # | Item | Status | Outcome |
|---|---|---|---|
| 1 | Restore lap-on-lap improvement (planner final pick) | 1a works; grip-change reruns next | last 3 learned laps: bicycle 37.86 ± 0.12 → 33.13 ± 0.99 s; v11 38.97 ± 1.30 → 35.87 ± 2.32 s |
| 2 | Multi-seed evaluation for retry-mode comparisons | open | – |
| 3 | Sample the condition latent c in the planner, score the bad tail | open (after 1) | – |
| 4 | Calibrate the spread of c's posterior (only if 3's check fails) | open (conditional) | – |
| 5 | Flow-matching posterior over c (only if the Gaussian belief is clearly wrong) | open (conditional) | – |
| 6 | Loss spikes in rssm-v14 that the bad-batch guard did not catch | open | – |
| 7 | Closed-loop test of rssm-v12–v14 | deferred (after 1–3) | – |
| 8 | Planning time vs the 100 ms budget, Jetson timing | open | – |

## 1. Restore lap-on-lap improvement

**Problem.** Since entry 42 (safe set moved into the hard tier of the final pick) learned laps no longer get faster,
with the exact bicycle model too, so the cause is the planner, not the world model. Lap times, Spielberg, no change,
one run each:

| Run | Model | Planner | Learned laps 6–15 |
|---|---|---|---|
| `known-varied-slipoff` | bicycle | before entry 42 | 37.9, 39.2, 36.6, 37.4, 36.2, 37.3, 36.7, 36.7, 36.0, 36.1 s |
| `rt-none-bicycle` | bicycle | after entry 42 | 38.2, 38.9, 38.3, 38.9, 38.6, 38.2, 38.5, 38.5, 38.8, 38.3 s |
| `rt2-none-v11` | v11 | after entry 42 | 39.6, 39.1, 39.6, 39.2, 38.5, 39.2, 38.6, 39.1, 38.9, 38.6 s |

**Likely mechanism.**
- The hull is built over (s, e_y, steering, speed, heading error), so a plan that ends faster than the stored laps at
  that s is outside it and gets the 1e7 penalty.
- The final pick (`select_candidate`, `src/sit_lmpc/planners/lmppi.py`) never ranks by the value: among candidates
  with no violation it takes the lowest λ index.
- From `planner_steps.npy`: the pure-value candidate (λ = 0, 0) is chosen on only 32–34% of steps
  (`rt-none-bicycle`, `rt2-none-v11`); the chosen candidate has λ_hull > 0 on 51–52% of steps. λ_hull pulls the
  weighted plan toward the hull interior, i.e. slower than the fastest stored lap.
- Exact-optimiser LMPC lands on the hull boundary; a sampling planner almost never does, so a hard hull biases every
  lap inward. On Levine, slow restart laps plus the newest-4 cap turn this into laps that get slower every lap
  (entry 45).

**Plan.** Test on the bicycle model with no change first (isolates the planner), then v11.
- 1a. Final pick: among candidates with zero hard-tier violation, choose the best terminal value (time-to-go) instead
  of the lowest λ index. Keep the hard tier itself.
- 1b. Separately: a small hull relaxation in the speed direction only (optimistic expansion of the frontier).
- Keep "last step's plan is always a candidate" (entry 42 fix a), which is what removed the boxed-in stop.
- Pass criterion: learned laps improve again (bicycle back toward 36.0 s by lap 15), no new crashes or boxed-in stops,
  over 3 seeds.

**Files changed (1a, not committed).**

| File | Change |
|---|---|
| `src/sit_lmpc/planners/lmppi.py` | `select_value_candidate`: least violation as before, then the best value among the candidates tied at the lowest score; `finish_candidates(..., rank_values=)`; `LMPPI.candidate_values`: value of each final-pick candidate with the sampling objective's query (mean over the plan's states when `mean_value`, else terminal; terminal Q in `state_action` mode) |
| `src/sit_lmpc/config/schema.py` | `planner.final_pick: lambda` (default, unchanged behaviour) or `value`, validated |
| `src/sit_lmpc/config/default.yaml` | documents `final_pick` |
| `configs/retry/bicycle-valuepick.yaml`, `configs/retry/v11-valuepick.yaml` | the retry configs with `final_pick: value` |
| `tests/unit/test_planner_structure.py` | `test_value_pick_takes_best_value_among_feasible_only` |

Tests: `tests/unit/test_planner_structure.py` all pass. `tests/unit/test_rssm.py` has 5 failures that are the same
without this change (they need a trained world-encoder run folder that is not in the repo).

**Setup used for these runs.** Headless ROS 2 Jazzy in Docker on allegro (Debian 11 has no ROS): f1tenth_gym_ros
`1fef653` + `patches/f1tenth_gym_ros-sit-lmpc.patch`, f1tenth_gym `dev-jax` head (`ec3b1a4`; the commit used on
the laptop is not recorded), JAX 0.11 with CUDA 12 on the planner, one container per run. Same script as always:
`scripts/run_change_experiment.sh <config> configs/scenarios/spielberg-no-change.yaml <name> 15`, `SEED` 1–3.

**Runs (bicycle, Spielberg, no change, retry mode, 15 attempts = 5 warm-up + 10 learned).**

| Run | Final pick | Seed | Learned laps 6–15 (s) | Crashes | Laps under 0.2 m | Planning p50 / p95 |
|---|---|---|---|---|---|---|
| `ip-rp-none-bicycle` | lambda | 1 | 37.7, 38.4, 37.6, 38.1, 38.1, 37.5, 38.3, 37.7, 37.5, 38.4 | 0/15 | 1/10 | 34.1 / 53.8 ms |
| `ip-none-bicycle-s2` | lambda | 2 | 38.0, 38.3, 38.0, 38.2, 37.5, 37.9, 37.7, 37.6, 37.6, 38.0 | 0/15 | 3/10 | 36.0 / 59.0 ms |
| `ip-none-bicycle-s3` | lambda | 3 | 38.2, 37.7, 38.3, 38.5, 38.1, 38.2, 38.2, 37.9, 38.2, 37.8 | 0/15 | 4/10 | 36.2 / 57.2 ms |
| `ip-none-bicycle-vp-s1` | value | 1 | 37.6, 37.0, 34.8, 36.0, 35.4, 34.0, 33.8, 32.8, 32.4, 32.1 | 0/15 | 1/10 | 37.5 / 59.6 ms |
| `ip-none-bicycle-vp-s2` | value | 2 | 37.8, 38.2, 37.3, 37.0, 36.3, 36.1, 35.9, 34.7, 34.3, 33.8 | 0/15 | 3/10 | 35.0 / 56.0 ms |
| `ip-none-bicycle-vp-s3` | value | 3 | 37.8, 37.1, 36.4, 35.5, 34.9, 35.0, 33.8, 33.2, 32.9, 32.0 | 0/15 | 2/10 | 35.4 / 56.2 ms |

Warm-up laps are identical in all six runs (38.4, 38.3, 38.3, 38.2, 38.3 s).

| Mean ± std over 3 seeds | lambda (old) | value (1a) |
|---|---|---|
| First 3 learned laps | 38.02 ± 0.11 s | 37.11 ± 0.65 s |
| **Last 3 learned laps** | **37.86 ± 0.12 s** | **33.13 ± 0.99 s** |
| Best lap | 37.57 ± 0.12 s | 32.63 ± 1.01 s |
| Largest \|e_y\| on learned laps | 0.78 ± 0.01 m | 0.75 ± 0.02 m |
| Pure-value candidate (λ = 0, 0) chosen | 30–32% of steps | 4% of steps |
| Max speed | 10.5–11.7 m/s | 12.4–13.2 m/s |

**Outcome (bicycle).**
- The stall is reproduced on this setup: with the old pick, learned laps stay flat at 37.5–38.5 s on all 3 seeds.
  (The numbers differ a little from `rt-none-bicycle` of entry 42: the code has changed since, e.g. the safe-set cap
  of entry 45, and the gym commit may differ. The flat shape is the same.)
- With the value pick, learned laps get faster almost every lap on all 3 seeds, 4.7 s faster over the last 3 laps,
  and still improving at lap 15 (32.0–33.8 s). This is also faster than the pre-entry-42 planner (36.0 s by lap 15,
  `known-varied-slipoff`), with the hard safe-set tier kept.
- No crashes, no boxed-in stops, no wider offsets, and the 0.2 m clearance count is in the same range. Planning time
  is unchanged within noise (the extra value query is small).
- The hypothesis holds: the hard hull was not the problem on its own; ranking feasible candidates by λ order threw
  away the progress the value function measures. 1b (speed-direction relaxation) is not needed for now.
**Runs (v11, same setup, bridge `configs/ros-bridge-lockstep-sensors-lidar.yaml`).** A first v11 batch used the
default bridge config (LiDAR off), saw no walls and crashed every learned attempt with both picks; it was deleted
and rerun.

| Run | Final pick | Learned attempts 6–15 (s, X = crash) |
|---|---|---|
| `ip-none-v11-s1` | lambda | 38.0, 38.6, 38.3, 38.3, 38.6, 38.6, X, 38.3, 38.6, X |
| `ip-none-v11-s2` | lambda | 38.2, 38.7, 38.1, 38.2, 38.2, 38.9, 43.8, 44.8, 38.2, 38.3 |
| `ip-none-v11-s3` | lambda | 39.2, 40.3, 39.4, 38.9, 38.6, 38.5, 37.9, 38.4, 37.8, 37.7 |
| `ip-none-v11-vp-s1` | value | 37.8, 38.7, 37.1, 37.7, 36.4, 36.7, 36.4, 35.3, 33.9, 33.2 |
| `ip-none-v11-vp-s2` | value | 39.0, 38.5, 38.4, 38.1, 39.5, 39.4, 39.1, 37.6, 38.8, X |
| `ip-none-v11-vp-s3` | value | 39.8, 40.2, 39.5, 38.2, 36.7, 36.8, 35.8, 35.9, 34.8, 34.2 |

| Mean ± std over 3 seeds (completed laps) | lambda | value |
|---|---|---|
| Crashes in 10 learned attempts | 2, 0, 0 | 0, 1, 0 |
| Last 3 completed laps | 38.97 ± 1.30 s | 35.87 ± 2.32 s |
| Best lap | 37.93 ± 0.21 s | 35.00 ± 2.31 s |
| Largest \|e_y\| | 0.89 ± 0.02 m | 0.80 ± 0.03 m |
| Planning p50 / p95 | 57–59 / 80–84 ms | 58 / 81 ms (s1) |

**Outcome (v11).** Two of three seeds improve clearly (to 33.2 and 34.2 s at lap 15); seed 2 stays near 38–39 s
and crashes on its last attempt. Crashes are about the same as the old pick (1 vs 2 of 30). v11 improves less and
less evenly than the bicycle model, as expected from its rollout error at speed.

**Known issue.** The "clearance check changed the pick" counter (`no_clearance_index`) still uses the lambda pick,
so with `final_pick: value` it reports a change whenever the two picks differ (76.7% in `vp-s1`); it is not
meaningful there. `scripts/rt_report.py` also hangs on some runs (s2 of each group).

- Not yet tested: grip changes (faster laps may leave less margin when grip drops; entry-44 scenarios
  to rerun with 1a), Levine.

## 2. Multi-seed evaluation

**Problem.** Entries 43–46 compare controllers with one run per scenario (e.g. 8/17 vs 14/17 crashes); several
entries note that one run cannot separate an effect from chance.

**Plan.** At least 3 seeds per controller × scenario for every comparison from item 1 on. Report mean ± std (sample
std) of crashes after the change, laps completed after the change, and lap times. A small batch script over
`scripts/run_change_experiment.sh` and a summary in `scripts/rt_report.py`.

**Files changed.** – **Runs.** – **Outcome.** –

## 3. Sample the condition latent c in the planner

**Problem.** In closed loop the model is fully deterministic: the filter uses the posterior mean, the rollout uses
`sample=False` (prior mean for d, c held), and the correction R is a deterministic MLP. The learned variance never
reaches the planner. Before the harsh-change crashes v11 predicts the same slip for fast and slow plans (entry 43),
so the cost has no reason to prefer the slower plan.

**Idea.** The two-way outcome (holds the corner or spins) comes from not knowing the grip, not from a multimodal
0.1 s step. Draw K samples of c from the posterior, roll every plan out under each, and score the bad tail (e.g.
CVaR of predicted |slip| / clearance over the K samples). Low-grip samples of a fast plan spin; the slow plan
survives them.

**Plan.**
- 3a. Check first: does the posterior std of c widen after a grip change (logged runs, entry 44 scenarios)? If not,
  go to item 4 before continuing.
- 3b. K ≈ 8–16 samples of c per control step (once per step, not per rollout step); reuse the scenario/member
  machinery of the BNN preset (`scenarios`, chance constraints, friction bank) where it fits.
- 3c. Tail-risk term in the safety tier of the final pick.
- 3d. Cost: K × 1,024 rollouts; measure planning time, reduce plan count if needed.
- Pass criterion: in the entry-43 analysis (last 5 s before each crash) the chosen plan is slower than before and
  crashes after the change drop, over 3 seeds, without hand-written speed rules.

**Files changed.** – **Runs.** – **Outcome.** –

## 4. Calibrate c's spread (conditional on 3a)

If c's posterior is too narrow or does not widen after a change: train the spread directly (e.g. NLL of true grip
under a Gaussian read-out from c's samples, or a calibration term on the condition head), then repeat 3a.

**Files changed.** – **Runs.** – **Outcome.** –

## 5. Flow-matching posterior over c (conditional)

Only if the Gaussian belief over c is clearly wrong, for example single-peaked where it should be two-way at patch
edges. A conditional flow-matching model over the 8-dim c given (h, e), sampled once per control step, so the
planner's per-step cost stays the same as item 3. Not a flow-matching transition model: 5–10 network evaluations
× 15 steps × 1,024 plans does not fit in 100 ms.

**Files changed.** – **Runs.** – **Outcome.** –

## 6. rssm-v14 loss spikes

`results/rssm-v14.log`: total loss 17,257 (step 27,500), 158,367 (28,000), 3,745 (29,500), 4,085 (30,000) while
"skipped 0". Either the guard compares against a running average already raised by earlier spikes, or the logged
total is taken before the guard. Check `src/sit_lmpc/world/rssm_train.py`.

Also: v14 (from scratch, nearest-wall loss) is worse than v12 on validation: anchor 0.30 vs 0.22, condition head
0.77 vs 0.60.

**Files changed.** – **Outcome.** –

## 7. Closed-loop test of rssm-v12–v14 (deferred)

The nearest-wall loss targets wall proximity, but the harsh-change crashes are almost all spins and the clearance
check changes the pick on 0.6–0.8% of steps. Test after items 1–3, when the planner can show a difference.

**Outcome.** –

## 8. Planning time

Laptop p95 79–97 ms (Spielberg, entries 44–45) against a 100 ms budget; Jetson untimed. Item 3 multiplies rollouts
by K. Measure on the Jetson (`scripts/jetson_check.sh`) before choosing K and the plan count.

**Outcome.** –

## Change log

| Date | Item | Change | Files | Outcome |
|---|---|---|---|---|
| 2026-11-30 | – | plan written | `docs/IMPROVEMENT_PLAN.md` | – |
| 2026-11-30 | 1a | value-ranked final pick behind `planner.final_pick` | `lmppi.py`, `schema.py`, `default.yaml`, 2 configs, 1 test | bicycle no-change, 3 seeds: last 3 laps 37.86 ± 0.12 → 33.13 ± 0.99 s, 0 crashes |
| 2026-11-30 | 1a | v11 no-change, 3 seeds (LiDAR bridge) | – | last 3 laps 38.97 ± 1.30 → 35.87 ± 2.32 s; crashes 2/30 → 1/30 |
| 2026-12-01 | 1a | ported to `irl-v11-speed` (one conflict in `schema.py`, both checks kept); new pick also compiled in the controller warm-up | `lmppi.py` warm-up call | bicycle smoke run, 3 learned laps 37.6 → 37.3 → 35.2 s, 0 crashes |
