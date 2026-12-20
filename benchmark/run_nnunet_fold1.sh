#!/bin/bash
# nnU-Net on the shared split (fold 1 of splits_final.json: 111 train / 30 test patients).
# Usage: run_nnunet_fold1.sh 3d_fullres|2d [--c]
# Resumes from the checkpoint (--c) up to 20 times if training dies or hangs: a watchdog kills the run when
# the training log has not changed for 15 min (dataloader workers occasionally segfault and leave it hanging).
source "$(dirname "$0")/../nnunet/env.sh"
PY=~/.venvs/thesis_seg/bin
CFG=$1
R=$nnUNet_results/Dataset501_PelvisCBCT/nnUNetTrainer_250epochs__nnUNetPlans__$CFG/fold_1
FLAG=${2:-}
export BLOSC_NTHREADS=1
for try in $(seq 1 60); do
  echo "start $CFG fold 1 (try $try) $(date)"
  $PY/nnUNetv2_train 501 $CFG 1 -tr nnUNetTrainer_250epochs $FLAG &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    last=$(ls -t $R/training_log_*.txt 2>/dev/null | head -1)
    if [ -n "$last" ] && [ $(( $(date +%s) - $(stat -c %Y "$last") )) -gt 900 ] && [ ! -d $R/validation ]; then
      echo "no progress for 15 min, killing $(date)"; pkill -9 -P $pid; kill -9 $pid; pkill -9 -f "nnUNetv2_train 501 $CFG 1"
    fi
  done
  if ls $R/checkpoint_final.* >/dev/null 2>&1; then echo "done $CFG fold 1 $(date)"; exit 0; fi
  echo "training stopped without final checkpoint, resuming $(date)"; FLAG=--c; sleep 30
done
exit 1
