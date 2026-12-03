#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs
cd /home/mann-bhanushali/sim_ws/wt-v11-speed
while read -r line; do
  [ -z "$line" ] && continue
  name=$(echo $line | awk '{print $3}')
  echo "$line" > $K/sp_one.txt
  bash scripts/run_demo_batch.sh $K/sp_one.txt
  d=results/Spielberg
  files="$d/$name.log"
  for f in $d/$name.conditions.jsonl $d/$name.scheduler.log $d/$name/config.yaml $d/$name/summary.json $d/$name/lap_metrics.json $d/$name/control_timing.json $d/$name/trajectories/index.jsonl $d/$name/*.png; do [ -f "$f" ] && files="$files $f"; done
  git add $files && git commit -q -m "Spielberg $name: log, lap times, settings (25 attempts, 10 m/s cap)" -- $files
  for i in 1 2 3; do GIT_TERMINAL_PROMPT=0 git push -q && break; sleep 30; done
  echo "committed $name: $(git log -1 --format=%h)"
done < $K/spielberg_list.txt
echo all-finished
