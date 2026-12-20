#!/bin/bash
# Retrains both 2D U-Nets (runs alongside nnU-Net's own final validation, which already
# predicts the 329 val cases with checkpoint_final; those files serve as the nnunet_3d predictions).
cd "$(dirname "$0")"
PY=~/.venvs/thesis_seg/bin
for o in bladder rectum; do $PY/python train_unet2d.py --organ $o > ~/Datasets/unet2d_v2_train_$o.log 2>&1; echo "$o done $(date)"; done
echo "unet retrain done $(date)"
