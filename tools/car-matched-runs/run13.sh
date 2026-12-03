#!/usr/bin/env bash
cd /home/mann-bhanushali/sim_ws/wt-v11-speed
for n in "$@"; do
PYTHONPATH=$PWD/src BRIDGE_CONFIG=configs/levine/ros-bridge-levine.yaml RESULTS_MAP=Levine SEED=1 timeout -s INT -k 20 900 bash scripts/run_change_experiment.sh /home/mann-bhanushali/sim_ws/keep/fix-runs/$n.yaml configs/levine/scenario-no-change.yaml $n 13 > /home/mann-bhanushali/sim_ws/keep/fix-runs/$n.out 2>&1
echo "$n exit $?: $(grep -c '^\[attempt\]' results/Levine/$n.log) attempts, $(grep -c '^\[attempt\].*success' results/Levine/$n.log) laps"
done
echo fix-finished
