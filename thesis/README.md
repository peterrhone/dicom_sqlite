# Thesis sources (Dr. med., Universität Leipzig)

LaTeX sources of the thesis "AI-based 2D Image-Guided Evaluation of Bladder and Rectum in
kV-CBCT for Definitive Radiotherapy in Prostate Cancer", in English (`thesis_en`) and German
(`thesis_de`). Build with `latexmk -pdf main.tex` in either folder.

Figures that show patient CBCT images (slices, overlays, the 3D rendering) and a figure
reproduced from a publication are **not** included, for data protection and copyright
reasons; the build reports them as missing. All charts and schematics are included. The
code that produced every figure and number is in `benchmark/` (see the docstring at the top
of each script); `nnunet/` holds the data conversion and split for nnU-Net, and
`joint_unet_training.ipynb` the training of the joint bladder + rectum 2D U-Net.

No patient data, images or derived volumes are part of this repository.
