#!/bin/bash
# Resume nnU-Net 3d_fullres fold 1 on the desktop, then evaluate all three models on the shared test split.
# Waits until thesis_tools/power_limits.sh has been applied (GPU power limit <= 220 W), since the desktop
# crashes under full load without it. Fewer dataloader workers (6 instead of 12) to reduce worker crashes.
#   systemd-run --user --unit=nnunet3d bash benchmark/resume_3d_and_eval.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/../nnunet/env.sh"
PY=~/.venvs/thesis_seg/bin
R=$nnUNet_results/Dataset501_PelvisCBCT/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/fold_1
export nnUNet_n_proc_DA=6

until [ "$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | cut -d. -f1)" -le 220 ]; do
  echo "waiting for power limits $(date)"; sleep 60
done
echo "power limits active: $(nvidia-smi --query-gpu=power.limit --format=csv,noheader), CPU max $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) kHz"

bash "$HERE/run_nnunet_fold1.sh" 3d_fullres --c || { echo "training failed $(date)"; exit 1; }

# training can end with checkpoint_final but an incomplete validation (= test) prediction
for try in 1 2 3; do
  n=$(ls $R/validation/*.nii.gz 2>/dev/null | wc -l)
  [ "$n" -ge 176 ] && break
  echo "validation has $n/176 cases, re-running --val $(date)"
  $PY/nnUNetv2_train 501 3d_fullres 1 -tr nnUNetTrainer_250epochs --val
done
echo "test predictions: $(ls $R/validation/*.nii.gz | wc -l) $(date)"

cd "$HERE" && $PY/python evaluate_shared.py && echo "evaluation done $(date)"
