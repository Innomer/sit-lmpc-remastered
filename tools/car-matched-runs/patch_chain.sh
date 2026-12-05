#!/usr/bin/env bash
K=~/sim_ws/keep/fix-runs; JOBS=("$@")
PAT='condition_scheduler|car_speed_bridge|gym_bridge|slow_planner_racecar|drive_delay_relay|car_dryrun.sh|sit_lmpc.cli.racecar|ros2 topic pub'
pids() { ps -eo pid,args | grep -E "$PAT" | grep -v grep | awk '{print $1}'; }
stop_all() { pids | xargs -r kill -INT 2>/dev/null; sleep 15; pids | xargs -r kill -9 2>/dev/null; sleep 3; }
cd ~/sim_ws/wt-v11-speed
for job in "${JOBS[@]}"; do
  [ -n "$(pids)" ] && { echo "old simulator processes still running, not starting"; exit 1; }
  set -- $job; n=$1; log=results/dryrun/$n.log
  SCENARIO=configs/levine/scenario-patch06-lap8.yaml SPEED_DELAY=0 SPEED_GAIN=9 BRIDGE_CONFIG=/home/mann-bhanushali/sim_ws/keep/fix-runs/bridge-car.yaml EXTRA_PLAN_DELAY=$2 DRIVE_DELAY=0.2 bash scripts/car_dryrun.sh "$K/$n.yaml" "$n" 999 70 > "$K/$n.out" 2>&1 &
  run=$!; r=TIME-LIMIT
  for _ in $(seq 420); do
    sleep 5
    c=$(grep -c '^\[attempt\]' "$log" 2>/dev/null); [ "${c:-0}" -ge 30 ] && { r=done; break; }
    kill -0 $run 2>/dev/null || { r=ENDED-EARLY; break; }
  done
  stop_all
  echo "$n $r: $(grep -c '^\[attempt\]' "$log") attempts, $(grep '^\[attempt\]' "$log" | grep -c success) laps"
done
echo all-finished
