#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs; n=car-v11-grip07c2
while systemctl --user is-active -q render2223; do sleep 5; done
cd /home/mann-bhanushali/sim_ws/wt-v11-speed
( source /opt/ros/jazzy/setup.bash; python3 $K/extract_sim.py results/dryrun/$n/bag --out $K/$n-sig.npz )
export PYTHONPATH=src JAX_PLATFORMS=cpu
P=/home/mann-bhanushali/sim_ws/.venv/bin/python
echo "== gripcheck"; $P $K/gripcheck.py $K $n
echo "== memtest"; $P $K/memtest.py $K $n
echo "== memfig"; $P $K/memfig.py $K $K/$n-memfig.png $n
echo "== memcross"; $P $K/memcross.py $K car-v11-grip07c $n
echo memtest-finished
