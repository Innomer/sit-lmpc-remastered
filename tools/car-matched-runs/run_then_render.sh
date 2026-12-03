#!/usr/bin/env bash
bash /home/mann-bhanushali/sim_ws/keep/fix-runs/matched_chain.sh "car-v11-nocorr 0.057" > /home/mann-bhanushali/sim_ws/keep/fix-runs/nocorr-chain.out 2>&1
systemd-run --user --unit=render-setups --collect -p MemoryMax=3G -p MemorySwapMax=0 -p Nice=10 -p StandardOutput=truncate:/home/mann-bhanushali/sim_ws/keep/fix-runs/render.out -p StandardError=inherit /bin/bash /home/mann-bhanushali/sim_ws/keep/fix-runs/render_all.sh
