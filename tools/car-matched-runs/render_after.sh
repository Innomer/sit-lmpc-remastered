#!/usr/bin/env bash
while systemctl --user is-active -q repeats; do sleep 3; done
bash /home/mann-bhanushali/sim_ws/keep/fix-runs/render_all.sh > /home/mann-bhanushali/sim_ws/keep/fix-runs/render.out 2>&1
