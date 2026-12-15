# Event-privileged knowledge distillation for RGB object detection

SOFT3888 capstone project, University of Sydney, 2026 (team TU14-01).

RGB cameras degrade in low light and under overexposure, while event cameras remain informative in both conditions. Event cameras are rarely available at deployment, however. This project studies whether a detector trained with access to events can transfer that advantage to a model that sees RGB alone. A YOLO teacher is trained on paired RGB frames and event histograms from DSEC-Detection [1]. RGB-only students are then trained against the teacher with three distillation objectives, and every model is evaluated on clean and synthetically degraded frames.

![Detections from each model as the lighting changes from clean to strongly dark and overexposed](docs/media/detections-lighting.gif)

## Method

All models share the YOLO26n architecture and are trained under the same frozen configuration (25 epochs, batch size 6, seed 0, identical data-loader worker count). Each configuration in `configs/` corresponds to one row of the comparison.

| Configuration | Description |
| --- | --- |
| `teacher` | RGB with a two-channel event histogram, `min(log1p(n) / log1p(44), 1)` |
| `rgb_baseline` | RGB only, no teacher |
| `rgb_augmented` | RGB only, trained on randomly darkened and overexposed frames |
| `naive_distillation` | Feature distillation from the teacher's neck, applied uniformly |
| `object_distillation` | Distillation restricted to enlarged ground-truth object regions |
| `proposed_event` | Object-aware distillation, weighted per image by event density and teacher confidence |

The degraded-lighting benchmark applies darkening (brightness scaling with additive Gaussian noise) and overexposure (gain with offset) at fixed strengths. Noise is seeded from the sequence and frame index, so every model is evaluated on identical inputs and results are reproducible across machines. The benchmark reports mAP@50-95 and recall for each condition, together with the drop relative to clean frames.

## Results

DSEC-Detection test split, 15,092 images and 89,435 boxes, clean frames:

| Model | mAP@50 | mAP@50-95 |
| --- | --- | --- |
| Teacher (RGB + events) | 0.570 | 0.364 |
| RGB baseline | 0.560 | 0.354 |
| RGB augmented | 0.504 | 0.322 |
| Naive distillation | 0.589 | 0.385 |
| Object-aware distillation | 0.569 | 0.372 |
| Quality-weighted (proposed) | 0.579 | 0.365 |

All three distilled students improve on the RGB baseline. Naive distillation gives the largest gain, at 3.1 points of mAP@50-95. On clean frames it also exceeds the teacher, which suggests that the distillation signal acts partly as a regulariser. Augmentation alone reduces clean accuracy.

Under degraded lighting the ranking changes. Only the RGB input is degraded; the teacher's events are left as recorded.

| Model | Clean | Dark, mild | Dark, strong | Overexposed, mild | Overexposed, strong |
| --- | --- | --- | --- | --- | --- |
| RGB baseline | 0.354 | 0.140 | 0.037 | 0.262 | 0.016 |
| RGB augmented | 0.322 | **0.257** | **0.156** | **0.320** | **0.282** |
| Naive distillation | **0.385** | 0.138 | 0.031 | 0.294 | 0.048 |
| Object-aware distillation | 0.372 | 0.146 | 0.033 | 0.302 | 0.033 |
| Quality-weighted (proposed) | 0.365 | 0.141 | 0.028 | 0.278 | 0.011 |
| Teacher (reference) | 0.364 | 0.162 | 0.053 | 0.317 | 0.094 |

mAP@50-95, mild strength 0.35 and strong strength 1.0. The teacher keeps 0.094 under strong overexposure, against 0.048 for the best distilled student, so most of the teacher's robustness to lighting is not yet transferred by distillation. The augmented student is the strongest model in every degraded condition, though it has seen degraded frames during training and the others have not. Each model was trained once with a single seed, so small differences between students may be within run-to-run variance.

## Getting started

```bash
mamba env create -f environment.yml
mamba activate dsec-env
git clone https://github.com/uzh-rpg/DSEC-det.git
pip install -e DSEC-det
python -m unittest discover -s tests
```

The test suite uses synthetic data and does not require the dataset. Training requires DSEC-Detection and an NVIDIA GPU. The teacher must be trained first and copied to `checkpoints/teacher.pt` before running the distillation configurations:

```bash
python train_teacher.py --config configs/teacher.yaml --dataset-path /path/to/DSEC
python train_rgb_student.py --config configs/rgb_baseline.yaml --dataset-path /path/to/DSEC
python train_distilled_student.py --config configs/proposed_event.yaml --dataset-path /path/to/DSEC
```

`docs/TRAINING.md` covers the remaining options, resuming interrupted runs and the output layout.
## Repository layout

```
loaders/       DSEC loading, event histograms, seeded augmentation
degradation/   darkening and overexposure transforms
training/      training loop, distillation losses, quality weighting
evaluation/    metrics and the degraded-lighting benchmark
configs/       one frozen configuration per model
tools/         measurement of the event normalisation constants
tests/         unit tests (unittest)
```

## My contributions

- Designed and implemented the degraded-lighting evaluation benchmark, including deterministic per-frame seeding, per-condition metric drops and reproducibility tests.
- Fixed a seeding defect where the seed was derived from the wrong directory level, so seeds were not unique across DSEC sequences.
- Implemented the teacher-confidence term of the proposed quality weight: the mean confidence of the teacher's detections above a 0.25 threshold. Also corrected the threshold comparison so that boundary detections are retained.
- Implemented the AdamW optimiser, the train and validation split, and the per-epoch validation loop for the RGB student.
- Wrote the setup and reproducibility documentation.

## Team and acknowledgements

Developed by the SOFT3888 TU14-01 team at the University of Sydney.

[1] M. Gehrig et al., DSEC: A Stereo Event Camera Dataset for Driving Scenarios, IEEE RA-L, 2021. Detection labels from [DSEC-Detection](https://github.com/uzh-rpg/DSEC-det).
