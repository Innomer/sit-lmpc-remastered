#!/usr/bin/env bash
K=/home/mann-bhanushali/sim_ws/keep/fix-runs
cd /home/mann-bhanushali/sim_ws/wt-v11-speed
sp() {
  echo "v11-cap10-laps-on $1 $2 $3 25" > $K/sp_one.txt
  bash scripts/run_demo_batch.sh $K/sp_one.txt
  d=results/Spielberg; f="$d/$2.log"
  for x in $d/$2.conditions.jsonl $d/$2/config.yaml $d/$2/summary.json $d/$2/lap_metrics.json $d/$2/control_timing.json $d/$2/trajectories/index.jsonl; do [ -f $x ] && f="$f $x"; done
  f="$f $(find $d/$2/trajectories -name 'attempt-*.npz' | tr '\n' ' ') $(ls $d/$2/encoder_grip.npy $d/$2/encoder_true_states.npy 2>/dev/null | tr '\n' ' ')"
  git add -f $f && git commit -q -m "Spielberg $2: v11 with its correction on from 1 m/s (log, lap times, recordings for videos)" -- $f
  for i in 1 2 3; do GIT_TERMINAL_PROMPT=0 git pull -q --rebase origin irl-v11-speed-value-function && GIT_TERMINAL_PROMPT=0 git push -q && break; sleep 30; done
  echo "committed $2: $(git log -1 --format=%h)"
}
bash $K/matched_chain.sh 'car-v11-noneon 0.057'
bash $K/change_chain.sh 'car-v11-grip07on 0.057'
bash $K/patch_chain.sh 'car-v11-patch06on 0.057'
sp spielberg-patch-lap8 sp-v11on-patch-s1 1
sp spielberg-grip-drop-lap8 sp-v11on-gripdrop-s1 1
sp spielberg-no-change sp-v11on-none-s1 1
bash $K/change_chain.sh 'car-v11-grip07on2 0.057'
bash $K/patch_chain.sh 'car-v11-patch06on2 0.057'
bash $K/matched_chain.sh 'car-v11-noneon2 0.057'
sp spielberg-patch-lap8 sp-v11on-patch-s2 2
sp spielberg-grip-drop-lap8 sp-v11on-gripdrop-s2 2
sp spielberg-no-change sp-v11on-none-s2 2
echo suite-finished
