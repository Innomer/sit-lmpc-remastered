#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs
while systemctl --user is-active -q bagcheck; do sleep 15; done
cd /home/mann-bhanushali/sim_ws/wt-v11-speed
export PYTHONPATH=$PWD/src JAX_PLATFORMS=cpu
for n in sp-v11-patch-s2 sp-v11-patch-s1; do echo "== $n"; /home/mann-bhanushali/sim_ws/.venv/bin/python $K/memtest_sp.py $K $n 85 115 2>&1 | grep -v -i warn; done
echo memtest-finished
