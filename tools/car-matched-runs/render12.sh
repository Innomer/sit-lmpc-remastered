#!/usr/bin/env bash
while systemctl --user is-active -q render-setups; do sleep 3; done
cd ~/sim_ws/wt-v11-speed; export PYTHONPATH=src OMP_NUM_THREADS=1; O=results/videos-setups
~/sim_ws/.venv/bin/python scripts/render_setup_video.py results/dryrun/car-v11-grip07b --out $O/part.mp4 --title "12. World model v11, no lap finished, so the grip never dropped" --subtitle "Planned: grip drops to 0.7 after 8 finished laps. The grip stayed normal for the whole run." && mv $O/part.mp4 $O/12-grip-drop-v11.mp4
