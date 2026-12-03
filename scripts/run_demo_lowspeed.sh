#!/usr/bin/env bash
# Demo runs, second batch: a bicycle "laps" control run on the current code, then v11 with planner.dynamics.rssm_low_speed
# (configs/demo/v11-cap10-<net|laps>-lowspeed.yaml), seeds 1-3, one run at a time.
#   bash scripts/run_demo_lowspeed.sh [attempts]
# A finished run (its log has a [finish] line) is skipped; an unfinished run folder is kept and the script stops.
set -uo pipefail
cd "$(dirname "$0")/.."
attempts=${1:-15}
export PYTHONPATH=$PWD/src
export BRIDGE_CONFIG=configs/ros-bridge-lockstep-sensors-lidar.yaml
scenario=configs/scenarios/spielberg-no-change.yaml
dir=results/Spielberg
runs=("bicycle-cap10-laps demo-none-bicycle-laps-s1-newcode 1")
for kind in net laps; do
  for seed in 1 2 3; do
    runs+=("v11-cap10-$kind-lowspeed demo-none-v11-$kind-ls-s$seed $seed")
  done
done
echo "$(date '+%F %T') code $(git rev-parse --short HEAD)"
for entry in "${runs[@]}"; do
  read -r config name seed <<< "$entry"
  if grep -q "^\[finish\]" "$dir/$name.log" 2>/dev/null; then
    echo "$(date '+%F %T') skip $name (finished)"
    continue
  fi
  if [ -e "$dir/$name" ] || [ -e "$dir/$name.log" ]; then
    echo "$(date '+%F %T') STOP: $name exists without a [finish] line; kept as it is"
    exit 1
  fi
  echo "$(date '+%F %T') start $name"
  start=$(date +%s)
  SEED=$seed bash scripts/run_change_experiment.sh configs/demo/$config.yaml "$scenario" "$name" "$attempts"
  code=$?
  echo "$(date '+%F %T') end $name | exit=$code | wall=$(( $(date +%s) - start )) s"
  if [ $code -ne 0 ] || ! grep -q "^\[finish\]" "$dir/$name.log"; then
    echo "$(date '+%F %T') STOP: $name did not finish (exit=$code)"
    exit 1
  fi
done
echo "$(date '+%F %T') lowspeed batch done"
