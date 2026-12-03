#!/usr/bin/env bash
# Dry run of a car config against the ROS sim (car backend, real time) on the Levine sim map, with a scripted
# operator: at every car_waiting it puts the sim car 2 m behind the start line and presses go; after
# <laps_before_offtrack> laps it teleports the car off the track once (off-track stop and restart test).
#   bash scripts/car_dryrun.sh <config> <name> [laps_before_offtrack] [restarts]
#   bash scripts/car_dryrun.sh configs/car/dryrun-levine-v11.yaml dry-v11 6 9
# Results: results/dryrun/<name>/, logs results/dryrun/<name>.log and <name>.bridge.log. Needs ~/sim_ws/install
# (f1tenth_gym_ros) and ~/sim_ws/.venv. DRIVE_DELAY=0.2 adds a real actuation delay (with a config whose drive_topic is
# /drive_raw, e.g. dryrun-levine-bicycle-varied-delay.yaml); EXTRA_PLAN_DELAY=0.12 slows every planner update.
# SCENARIO=configs/levine/scenario-grip07-lap8.yaml changes the grip or weight mid-run (scripts/condition_scheduler.py).
# SPEED_DELAY=0 delays only the steering; SPEED_GAIN=9 makes the sim follow speed commands like the real car (scripts/car_speed_bridge.py).
set -u
cfg=$1
name=$2
laps=${3:-99}
total=${4:-3}
W=$(cd "$(dirname "$0")/.." && pwd)
cd "$W"
set +u
source /opt/ros/jazzy/setup.bash
source ~/sim_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77} PYTHONPATH=$W/src:${PYTHONPATH:-} XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
out=$W/results/dryrun/$name
mkdir -p "$(dirname "$out")"
bridge_cmd=(-m f1tenth_gym_ros.gym_bridge)
[ -n "${SPEED_GAIN:-}" ] && bridge_cmd=(scripts/car_speed_bridge.py)
PYTHONPATH=~/sim_ws/src/f1tenth_gym_ros:$PYTHONPATH ~/sim_ws/.venv/bin/python "${bridge_cmd[@]}" \
  --ros-args -r __node:=bridge --params-file "${BRIDGE_CONFIG:-configs/car/ros-bridge-dryrun-levine.yaml}" > "$out.bridge.log" 2>&1 &
bridge=$!
relay=
if [ -n "${DRIVE_DELAY:-}" ]; then
  ~/sim_ws/.venv/bin/python scripts/drive_delay_relay.py "$DRIVE_DELAY" "${SPEED_DELAY:-$DRIVE_DELAY}" > "$out.relay.log" 2>&1 &
  relay=$!
fi
scheduler=
racer_cmd=(-m sit_lmpc.cli.racecar)
[ -n "${EXTRA_PLAN_DELAY:-}" ] && racer_cmd=(scripts/slow_planner_racecar.py)
for _ in $(seq 60); do grep -q "simulated sensors on" "$out.bridge.log" && break; sleep 1; done
if [ -n "${SCENARIO:-}" ]; then
  rm -f "$out.conditions.jsonl"
  ~/sim_ws/.venv/bin/python scripts/condition_scheduler.py "$SCENARIO" --log "$out.conditions.jsonl" > "$out.scheduler.log" 2>&1 &
  scheduler=$!
fi
~/sim_ws/.venv/bin/python "${racer_cmd[@]}" --config "$cfg" --save-dir "$out" --headless > "$out.log" 2>&1 &
racer=$!
pose() { for _ in $(seq 30); do timeout 20 ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped "{header: {frame_id: map}, pose: {pose: {position: {x: $1, y: $2}, orientation: {z: $3, w: $4}}}}" > /dev/null 2>&1 && return; echo "[dry] pose message timed out, retrying"; done; }
go() { for _ in $(seq 30); do timeout 20 ros2 topic pub --once /sit_lmpc/go std_msgs/msg/Empty > /dev/null 2>&1 && return; echo "[dry] go message timed out, retrying"; done; }
count() { c=$(grep -c "$1" "$out.log" 2>/dev/null); echo "${c:-0}"; }
teleported=0
for k in $(seq "$total"); do
  for _ in $(seq 600); do [ "$(count "^\[car_waiting\]")" -ge "$k" ] && break; kill -0 $racer 2>/dev/null || break; sleep 1; done
  kill -0 $racer 2>/dev/null || { echo "[dry] racer ended"; break; }
  [ "$(count "^\[car_waiting\]")" -ge "$k" ] || { echo "[dry] timeout waiting for car_waiting #$k"; break; }
  done_laps=$(count "^\[lap\]")
  echo "[dry] car_waiting #$k after $done_laps laps: behind the line, go"
  sleep 2; pose -2.0 -0.07 0.0037 1.0; sleep 2; go
  if [ "$teleported" -eq 0 ] && [ "$done_laps" -ge "$laps" ]; then
    for _ in $(seq 30); do [ "$(count "^\[car_launch\]")" -ge "$k" ] && break; sleep 1; done
    sleep 6; echo "[dry] teleport off the track"; pose 5.0 3.0 0.0037 1.0
    teleported=1
  fi
done
sleep 5
echo "[dry] Ctrl-C"
kill -INT $racer 2>/dev/null
for _ in $(seq 60); do kill -0 $racer 2>/dev/null || break; sleep 1; done
kill -0 $racer 2>/dev/null && echo "[dry] racer still running" || echo "[dry] racer exited"
kill -INT $bridge $relay $scheduler 2>/dev/null; sleep 2; kill $bridge $relay $scheduler 2>/dev/null
grep -E "^\[(lap|attempt|car_stop|car_lap_stop|imu_leveled|imu_level_skipped|finish|error|control_timing_summary)\]|Traceback" "$out.log" | cut -c1-160
