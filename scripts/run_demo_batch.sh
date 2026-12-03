#!/usr/bin/env bash
# Demo runs from a list, one at a time.
#   bash scripts/run_demo_batch.sh <list file>
# List lines: <config name in configs/demo> <scenario name in configs/scenarios> <run name> <seed> <attempts> [bag] [video]
#   bag:   record all topics next to the run (results/Spielberg/<run name>.bag, mcap; not for git)
#   video: render results/Spielberg/<run name>.mp4 after the run (scripts/render_run_video.py --speedup 2 --max-speed 10)
# A finished run (its log has a [finish] line) is skipped. A run folder without a [finish] line is kept and skipped.
# A failed run is kept and the next one starts; two failed runs in a row stop the batch.
# Before every run: stops if nvidia-smi fails or less than 2000 MiB of memory is available.
set -uo pipefail
cd "$(dirname "$0")/.."
list=${1:?usage: run_demo_batch.sh <list file>}
set +u
source /opt/ros/jazzy/setup.bash
set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77}
export PYTHONPATH=$PWD/src
export BRIDGE_CONFIG=configs/ros-bridge-lockstep-sensors-lidar.yaml
dir=results/Spielberg
stamp() { date '+%F %T'; }
failed=0
echo "$(stamp) batch $list | code $(git rev-parse --short HEAD)"
while read -r config scenario name seed attempts flags; do
  [ -z "${config:-}" ] && continue
  case $config in \#*) continue ;; esac
  if grep -q "^\[finish\]" "$dir/$name.log" 2>/dev/null; then
    echo "$(stamp) skip $name (finished)"
    continue
  fi
  if [ -e "$dir/$name" ] || [ -e "$dir/$name.log" ]; then
    echo "$(stamp) skip $name (exists without a [finish] line; kept as it is)"
    continue
  fi
  echo "$(stamp) start $name | config $config | scenario $scenario | seed $seed | attempts $attempts | ${flags:-no flags}"
  available=$(free -m | awk 'NR==2{print $7}')
  gpu=$(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader 2>&1) || { echo "$(stamp) STOP: nvidia-smi failed: $gpu"; exit 1; }
  echo "$(stamp) memory: $available MiB available | gpu: $gpu"
  if [ "$available" -lt 2000 ]; then
    echo "$(stamp) STOP: under 2000 MiB of memory available"
    exit 1
  fi
  bag=
  case " ${flags:-} " in *" bag "*)
    # ros2 needs the ROS Python path, which the PYTHONPATH export above replaces: give the recorder its own environment
    ( set +u; unset PYTHONPATH; source /opt/ros/jazzy/setup.bash; source ~/sim_ws/install/setup.bash
      exec ros2 bag record -s mcap -a -o "$dir/$name.bag" ) > "$dir/$name.bag.log" 2>&1 &
    bag=$!
    sleep 3 ;;
  esac
  start=$(date +%s)
  SEED=$seed bash scripts/run_change_experiment.sh "configs/demo/$config.yaml" "configs/scenarios/$scenario.yaml" "$name" "$attempts" < /dev/null
  code=$?
  if [ -n "$bag" ]; then
    kill -INT "$bag" 2>/dev/null
    wait "$bag" 2>/dev/null
    echo "$(stamp) bag $dir/$name.bag | $(du -sh "$dir/$name.bag" 2>/dev/null | cut -f1)"
  fi
  echo "$(stamp) end $name | exit=$code | wall=$(( $(date +%s) - start )) s"
  if [ $code -ne 0 ] || ! grep -q "^\[finish\]" "$dir/$name.log"; then
    failed=$((failed + 1))
    echo "$(stamp) FAILED $name (exit=$code): $(grep -v Warn "$dir/$name.log" 2>/dev/null | tail -1 | cut -c1-200)"
    if [ $failed -ge 2 ]; then
      echo "$(stamp) STOP: two failed runs in a row"
      exit 1
    fi
    continue
  fi
  failed=0
  case " ${flags:-} " in *" video "*)
    ~/sim_ws/.venv/bin/python scripts/render_run_video.py "$dir/$name" --speedup 2 --max-speed 10 --out "$dir/$name.mp4" \
      > "$dir/$name.video.log" 2>&1 < /dev/null
    echo "$(stamp) video $dir/$name.mp4 | exit=$? | $(du -h "$dir/$name.mp4" 2>/dev/null | cut -f1)" ;;
  esac
done < "$list"
echo "$(stamp) batch $list done"
