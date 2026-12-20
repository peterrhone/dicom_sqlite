#!/bin/bash
# All inference timing runs, sequentially on an otherwise idle machine.
cd "$(dirname "$0")"
source ../nnunet/env.sh
PY=~/.venvs/thesis_seg/bin/python
M=~/Datasets/unet2d_v2
$PY time_custom_2d.py --device cuda --n 20 --full_volume --bladder_model $M/model_bladder.pth --rectum_model $M/model_rectum.pth
for c in 3d_fullres 2d; do
  $PY time_nnunet.py --config $c --device cuda --n 20
  $PY time_nnunet.py --config $c --device cuda --n 20 --no_mirroring
done
$PY time_custom_2d.py --device cpu --n 10 --full_volume --bladder_model $M/model_bladder.pth --rectum_model $M/model_rectum.pth
for c in 2d 3d_fullres; do
  $PY time_nnunet.py --config $c --device cpu --n 3 --no_mirroring
  $PY time_nnunet.py --config $c --device cpu --n 3
done
echo "timing done $(date)"
