#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs
bash $K/patch_chain.sh 'car-bike-patch06b 0.052'
cd /home/mann-bhanushali/sim_ws/wt-v11-speed
export PYTHONPATH=src JAX_PLATFORMS=cpu
P=/home/mann-bhanushali/sim_ws/.venv/bin/python
R="car-v11-patch06 car-v11-patch062 car-bike-patch06b car-bike-patch062"
$P $K/griptable.py $R
$P $K/touch.py $R
echo "zone messages: $(grep -c 'friction zones set' results/dryrun/car-bike-patch06b.bridge.log)"; grep control_timing_summary results/dryrun/car-bike-patch06b.log
echo analysis-finished
O=results/patch-test; n=car-bike-patch06b; mkdir -p $O/$n; cp $K/patch_rerun.out $O/analysis-rerun.txt
for f in config.yaml summary.json lap_metrics.json control_timing.json lap_time_speed.png; do [ -f results/dryrun/$n/$f ] && cp results/dryrun/$n/$f $O/$n/; done; cp results/dryrun/$n.conditions.jsonl $O/$n/conditions.jsonl 2>/dev/null
git add $O && git commit -q -m "Slippery patch: rerun of the first bicycle run (car-bike-patch06b; car-bike-patch06 did not start)" -- $O
for i in 1 2 3 4 5; do GIT_TERMINAL_PROMPT=0 git push && break; sleep 60; done
git log -1 --oneline
