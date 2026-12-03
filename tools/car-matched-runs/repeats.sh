#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs
while systemctl --user is-active -q render-setups; do sleep 5; done
bash $K/matched_chain.sh "car-v11-slowfirst2 0.057" "car-v11-slowfirst3 0.057" > $K/repeats.out 2>&1
