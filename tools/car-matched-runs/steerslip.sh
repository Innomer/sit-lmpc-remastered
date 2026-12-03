#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs; cd ~/sim_ws/wt-v11-speed
JAX_PLATFORMS=cpu PYTHONPATH=src ~/sim_ws/.venv/bin/python -m pytest tests -q > $K/tests5.txt 2>&1 || { echo tests-failed > $K/steerslip.out; exit 1; }
echo tests-passed > $K/steerslip.out
bash $K/matched_chain.sh "car-v11-steerslip 0.057" "car-v11-steerslip-wall10 0.057" >> $K/steerslip.out 2>&1
systemd-run --user --unit=render-setups --collect -p MemoryMax=3G -p MemorySwapMax=0 bash -c "bash $K/render_all.sh > $K/render.out 2>&1"
