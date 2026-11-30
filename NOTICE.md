# NOTICE

This repository is licensed under the Apache License, Version 2.0.

Parts of it are ported from, or follow, work published by others:

- sadamtorres, "Soil PSD - Physics, Not Deep Learning" (Kaggle notebook, Apache 2.0): the multi-scale watershed
  segmentation in `src/stereo.py` and the extrapolation over two resolutions in `src/final.py` are ported from it; the
  same notebook contains the logit-PCA(3) ridge with alpha = 30 and the clean-sand fines rule that this pipeline also uses.
- takahitomizunobyts, "soil-texture-model-sam-cobble-measurement" (Kaggle notebook): the Segment Anything
  mask-generation settings (pred_iou_thresh 0.86, stability_score_thresh 0.90, 64 points per batch) and the idea of
  measuring stones with it. No code of it is copied.

Data and models used by the code (none is redistributed here):

- SandSnap: McFall, B., Buscombe, D., Whitmeyer, S., Young, D., Stever, S. (2022). The SandSnap Project: 2020 -- 2021
  sieved grain-size data and associated sediment imagery (v0.0.1). Zenodo. https://doi.org/10.5281/zenodo.7063226
  (CC BY 4.0).
- DINOv2 (Meta AI), code and weights, Apache 2.0. Segment Anything ViT-H (Meta AI), Apache 2.0.
- torchvision ResNet-18 / 34 / 50 with ImageNet weights (BSD-3-Clause code).
- Competition data: (c) the competition host; used under the competition rules, not included.
