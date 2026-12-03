#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs
while systemctl --user is-active -q render2021; do sleep 5; done
bash $K/change_chain.sh 'car-v11-grip07c2 0.057' 'car-bike-grip07c2 0.052'
cd ~/sim_ws/wt-v11-speed
export PYTHONPATH=src JAX_PLATFORMS=cpu
R="car-v11-grip07c car-bike-grip07c car-v11-grip07c2 car-bike-grip07c2"
~/sim_ws/.venv/bin/python $K/griptable.py $R
~/sim_ws/.venv/bin/python $K/touch.py $R
for n in car-v11-grip07c2 car-bike-grip07c2; do grep -A4 -E "name: /ego_racecar/pf_odom" results/dryrun/$n/bag/metadata.yaml | head -1; grep control_timing_summary results/dryrun/$n.log; done
echo analysis-finished
