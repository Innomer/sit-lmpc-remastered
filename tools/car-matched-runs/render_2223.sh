#!/usr/bin/env bash
cd ~/sim_ws/wt-v11-speed
export PYTHONPATH=src OMP_NUM_THREADS=1
O=results/videos-setups
r() { ~/sim_ws/.venv/bin/python scripts/render_setup_video.py "$2" --out "$O/part.mp4" --title "$3" --subtitle "$4" --time-range 11 25 && mv "$O/part.mp4" "$O/$1.mp4"; }
r 22-grip-drop-v11-repeat results/dryrun/car-v11-grip07c2 "22. Grip drops to 0.7 after 8 laps, world model v11, repeat" "Same settings as 20, run again. The planner is not told about the change."
r 23-grip-drop-bicycle-repeat results/dryrun/car-bike-grip07c2 "23. Grip drops to 0.7 after 8 laps, bicycle model, repeat" "Same settings as 21, run again. The planner is not told about the change."
echo finished
