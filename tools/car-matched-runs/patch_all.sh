#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs
bash $K/patch_chain.sh 'car-v11-patch06 0.057' 'car-bike-patch06 0.052' 'car-v11-patch062 0.057' 'car-bike-patch062 0.052'
cd /home/mann-bhanushali/sim_ws/wt-v11-speed
export PYTHONPATH=src JAX_PLATFORMS=cpu
P=/home/mann-bhanushali/sim_ws/.venv/bin/python
R="car-v11-patch06 car-bike-patch06 car-v11-patch062 car-bike-patch062"
$P $K/griptable.py $R
$P $K/touch.py $R
$P $K/corner2wall.py $R
for n in $R; do echo "$n: $(grep -c 'friction zones set' results/dryrun/$n.bridge.log) zone messages in the bridge log"; grep -A4 -E "name: /ego_racecar/pf_odom" results/dryrun/$n/bag/metadata.yaml | grep count; grep control_timing_summary results/dryrun/$n.log; done
echo analysis-finished
O=results/patch-test; mkdir -p $O; cp $K/patch.out $O/analysis.txt
for n in $R; do mkdir -p $O/$n; for f in config.yaml summary.json lap_metrics.json control_timing.json lap_time_speed.png; do [ -f results/dryrun/$n/$f ] && cp results/dryrun/$n/$f $O/$n/; done; cp results/dryrun/$n.conditions.jsonl $O/$n/conditions.jsonl 2>/dev/null; done
git add $O && git commit -q -m "Slippery patch (grip 0.6, 15.5-21.5 m, from lap 8), both models twice: lap times, settings and automatic analysis (not reviewed yet)" -- $O
for i in 1 2 3 4 5; do GIT_TERMINAL_PROMPT=0 git push && break; sleep 60; done
git log -1 --oneline
