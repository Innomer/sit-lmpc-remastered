#!/usr/bin/env bash
cd ~/sim_ws/wt-v11-speed
export PYTHONPATH=src OMP_NUM_THREADS=1
O=results/videos-setups
r() { ~/sim_ws/.venv/bin/python scripts/render_setup_video.py "$2" --out "$O/part.mp4" --title "$3" --subtitle "$4" --time-range 11 25 && mv "$O/part.mp4" "$O/$1.mp4"; }
r 20-grip-drop-v11-fixed results/dryrun/car-v11-grip07c "20. Grip drops to 0.7 after 8 laps, world model v11" "Same settings as 17. The planner is not told about the change."
r 21-grip-drop-bicycle-fixed results/dryrun/car-bike-grip07c "21. Grip drops to 0.7 after 8 laps, bicycle model" "Same settings as 19. The planner is not told about the change."
echo finished
