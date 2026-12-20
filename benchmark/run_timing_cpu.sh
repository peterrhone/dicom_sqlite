#!/bin/bash
# CPU part of the nnU-Net timing (U-Net CPU timing from 18 Dec is reused: weights do not change compute).
cd "$(dirname "$0")"
source ../nnunet/env.sh
PY=~/.venvs/thesis_seg/bin/python
for c in 2d 3d_fullres; do
  $PY time_nnunet.py --config $c --device cpu --n 3 --no_mirroring
done
echo "timing done $(date)"
