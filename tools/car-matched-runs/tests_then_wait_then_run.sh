#!/usr/bin/env bash
cd ~/sim_ws/wt-v11-speed
JAX_PLATFORMS=cpu PYTHONPATH=src ~/sim_ws/.venv/bin/python -m pytest tests -q > /home/mann-bhanushali/sim_ws/keep/fix-runs/tests3.txt 2>&1 || { echo tests-failed > /home/mann-bhanushali/sim_ws/keep/fix-runs/memfix-chain.out; exit 1; }
echo tests-passed > /home/mann-bhanushali/sim_ws/keep/fix-runs/memfix-chain.out
while systemctl --user is-active -q render-setups; do sleep 5; done
bash /home/mann-bhanushali/sim_ws/keep/fix-runs/matched_chain.sh "car-v11-memfix 0.057" >> /home/mann-bhanushali/sim_ws/keep/fix-runs/memfix-chain.out 2>&1
