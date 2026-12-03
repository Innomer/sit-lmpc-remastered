#!/usr/bin/env bash
# Demo runs (Spielberg, no change, 10 m/s cap): all four configs for one seed, one at a time.
#   bash scripts/run_demo_seed.sh <seed> [attempts]
# Run names: demo-none-<bicycle|v11>-<net|laps>-s<seed>. A finished run (its log has a [finish] line) is skipped.
# A run folder without a [finish] line is kept as it is and the script stops, so failed runs are never overwritten.
set -uo pipefail
cd "$(dirname "$0")/.."
seed=${1:?usage: run_demo_seed.sh <seed> [attempts]}
attempts=${2:-15}
export PYTHONPATH=$PWD/src
export BRIDGE_CONFIG=configs/ros-bridge-lockstep-sensors-lidar.yaml
scenario=configs/scenarios/spielberg-no-change.yaml
dir=results/Spielberg
for model in bicycle v11; do
  for kind in net laps; do
    name=demo-none-$model-$kind-s$seed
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
    SEED=$seed bash scripts/run_change_experiment.sh configs/demo/$model-cap10-$kind.yaml "$scenario" "$name" "$attempts"
    code=$?
    echo "$(date '+%F %T') end $name | exit=$code | wall=$(( $(date +%s) - start )) s"
    if [ $code -ne 0 ] || ! grep -q "^\[finish\]" "$dir/$name.log"; then
      echo "$(date '+%F %T') STOP: $name did not finish (exit=$code)"
      exit 1
    fi
  done
done
echo "$(date '+%F %T') seed $seed done"
