#!/usr/bin/env bash
cd ~/sim_ws/wt-v11-speed
export PYTHONPATH=src OMP_NUM_THREADS=1
O=results/videos-setups; mkdir -p $O
r() { [ -f "$O/$1.mp4" ] && return; ~/sim_ws/.venv/bin/python scripts/render_setup_video.py "$2" --out "$O/part.mp4" --title "$3" --subtitle "$4" "${@:5}" 2>&1 | grep -E "saved|Error" && mv "$O/part.mp4" "$O/$1.mp4"; }
r 1-no-delay results/Levine/carset-nodelay2 "1. No delay, exact sensors" "Bicycle model. The simulator waits for the planner." --warmup 18.1
r 2-delay-200ms results/Levine/carset-delay200 "2. Commands act 200 ms late, exact sensors" "Bicycle model. The simulator waits for the planner." --warmup 18.1
r 3-realtime-exact results/dryrun/car-bike-clean "3. Real time, exact sensors" "Bicycle model. 200 ms delay plus about 72 ms planning time."
r 4-realtime-noise results/dryrun/car-bike-limit "4. Real time, sensor noise" "Bicycle model. As 3, with 2 cm position noise and wheel speed 3% high."
r 5-speed-command-fix results/dryrun/car-bike-speedcmd "5. Real time, exact sensors, speed command fixed" "Bicycle model. As 3, with the speed command built from the predicted speed."
r 6-matched-bicycle results/dryrun/car-bike-matched "6. Simulator matched to the real car" "Bicycle model. Only steering is late; speed response and sensor errors from the car's recordings."
r 7-matched-wheel-bicycle results/dryrun/car-bike-wheel "7. Matched simulator, wheel speed corrected" "Bicycle model. As 6, with the 5% wheel speed error divided out."
r 8-matched-v11 results/dryrun/car-v11-matched "8. Matched simulator, world model v11" "Same setup as 6. The run ended with a planner error on the first learned attempt."
r 9-matched-wheel-v11 results/dryrun/car-v11-wheel "9. World model v11, wheel speed corrected" "Same setup as 7. A planner error now ends only the attempt, not the run."

r 10-v11-no-correction results/dryrun/car-v11-nocorr "10. World model v11, learned correction off" "Same setup as 9, with v11's learned correction set to zero."
[ -f results/dryrun/car-v11-memfix/summary.json ] && r 11-v11-memory-fix results/dryrun/car-v11-memfix "11. World model v11, memory timing fixed" "Same setup as 9, correction on, with the memory timing fixed."
r 12-grip-drop-v11 results/dryrun/car-v11-grip07b "12. Grip drops to 0.7 after 8 laps, world model v11" "Simulator matched to the real car. The planner is not told about the change."
r 13-grip-drop-bicycle results/dryrun/car-bike-grip07b "13. Grip drops to 0.7 after 8 laps, bicycle model" "Simulator matched to the real car. The planner is not told about the change."
[ -f results/dryrun/car-v11-slowfirst/summary.json ] && r 14-v11-slow-first-laps results/dryrun/car-v11-slowfirst "14. World model v11, first learned laps limited to 3.7 m/s" "Same setup as 11. The limit is lifted after two finished learned laps."
[ -f results/dryrun/car-v11-slowfirst2/summary.json ] && r 15-v11-slow-first-laps-repeat1 results/dryrun/car-v11-slowfirst2 "15. World model v11, first learned laps limited to 3.7 m/s, repeat 1" "Same settings as 14, run again."
[ -f results/dryrun/car-v11-slowfirst3/summary.json ] && r 16-v11-slow-first-laps-repeat2 results/dryrun/car-v11-slowfirst3 "16. World model v11, first learned laps limited to 3.7 m/s, repeat 2" "Same settings as 14, run again."
[ -f results/dryrun/car-v11-steerslip/summary.json ] && r 17-v11-steering-slip results/dryrun/car-v11-steerslip "17. World model v11, steering timing and slip corrected" "Same setup as 14, with the steering sent gradually and slip that includes the tyre grip."
[ -f results/dryrun/car-v11-steerslip2/summary.json ] && r 18-v11-steering-slip-repeat results/dryrun/car-v11-steerslip2 "18. World model v11, steering timing and slip corrected, repeat" "Same settings as 17, run again."
[ -f results/dryrun/car-bike-steerslip/summary.json ] && r 19-bicycle-steering-slip results/dryrun/car-bike-steerslip "19. Bicycle model, steering timing and slip corrected" "Same settings as 17, with the bicycle model instead of v11."
[ -f results/dryrun/car-v11-grip07c/summary.json ] && r 20-grip-drop-v11-fixed results/dryrun/car-v11-grip07c "20. Grip drops to 0.7 after 8 laps, world model v11" "Same settings as 17. The planner is not told about the change."
[ -f results/dryrun/car-bike-grip07c/summary.json ] && r 21-grip-drop-bicycle-fixed results/dryrun/car-bike-grip07c "21. Grip drops to 0.7 after 8 laps, bicycle model" "Same settings as 19. The planner is not told about the change."
echo all-rendered
