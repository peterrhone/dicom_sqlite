#!/bin/bash
# Waits for the nnU-Net 3d_fullres run, then predicts the val cases and retrains the 2D U-Nets.
source "$(dirname "$0")/../nnunet/env.sh"
PY=~/.venvs/thesis_seg/bin
R=$nnUNet_results/Dataset501_PelvisCBCT/nnUNetTrainer_250epochs__nnUNetPlans__3d_fullres/fold_0
while [ ! -f $R/checkpoint_final.pth ] && [ ! -f $R/checkpoint_final.safetensors ] || pgrep -f "nnUNetv2_train 501 3d_fullres" >/dev/null; do sleep 60; done
echo "3d training done $(date)"
mkdir -p ~/Datasets/predictions/val_input ~/Datasets/predictions/nnunet_3d
python3 - <<'PYEOF'
import json, os
v = json.load(open(os.path.expanduser("~/Datasets/nnUNet_preprocessed/Dataset501_PelvisCBCT/splits_final.json")))[0]["val"]
for c in v:
    dst = os.path.expanduser(f"~/Datasets/predictions/val_input/{c}_0000.nii.gz")
    if not os.path.exists(dst):
        os.symlink(os.path.expanduser(f"~/Datasets/nnUNet_raw/Dataset501_PelvisCBCT/imagesTr/{c}_0000.nii.gz"), dst)
PYEOF
$PY/nnUNetv2_predict -i ~/Datasets/predictions/val_input -o ~/Datasets/predictions/nnunet_3d -d 501 -c 3d_fullres -f 0 -tr nnUNetTrainer_250epochs
echo "3d predict done $(date)"
cd "$(dirname "$0")"
for o in bladder rectum; do $PY/python train_unet2d.py --organ $o > ~/Datasets/unet2d_v2_train_$o.log 2>&1; done
echo "unet retrain done $(date)"
