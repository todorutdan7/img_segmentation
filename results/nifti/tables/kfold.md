# 5-fold cross-validation, all 131 patients

Each patient is tested once, by the fold model that did not train on it. Between folds = mean ± std of the 5 fold means. Global scores, precision and recall are the mean of the 5 folds.

Paired differences on the same patients:

- U-Net R50 2.5D, lr 1e-4, liver crop + flips minus U-Net R50 2.5D, lr 1e-4, liver crop: +0.029 ± 0.014 (std error) tumour Dice per patient over 131 patients; better on 42, worse on 25, same on 64 - a clear difference (over 2 std errors).
- U-Net R50 2.5D, lr 1e-4, liver crop minus U-Net R50 2.5D, lr 1e-4: +0.034 ± 0.017 (std error) tumour Dice per patient over 131 patients; better on 63, worse on 33, same on 35 - borderline (1.5 to 2 std errors).
- U-Net R50 2.5D, lr 1e-4 minus U-Net 2D: +0.065 ± 0.021 (std error) tumour Dice per patient over 131 patients; better on 77, worse on 31, same on 23 - a clear difference (over 2 std errors).

## Segmentation (pixel level)

| Model | Input | Patients | Between folds | Tumour Dice / patient | median | Tumour IoU / patient | Tumour Dice global | Tumour IoU global | Tumour precision | Tumour recall | Liver Dice / patient | Liver IoU / patient | Liver Dice global |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net 2D | 2D | 131 | 0.447 ± 0.107 | 0.446 | 0.511 | 0.346 | 0.563 | 0.392 | 0.603 | 0.608 | 0.920 | 0.861 | 0.924 |
| U-Net R50 2.5D, lr 1e-4 | 2.5D (3 slices) | 131 | 0.512 ± 0.065 | 0.512 | 0.609 | 0.408 | 0.719 | 0.561 | 0.823 | 0.649 | 0.938 | 0.891 | 0.940 |
| U-Net R50 2.5D, lr 1e-4, liver crop | 2.5D (3 slices), liver crop | 131 | 0.546 ± 0.076 | 0.545 | 0.667 | 0.439 | 0.732 | 0.578 | 0.800 | 0.693 | 0.949 | 0.910 | 0.950 |
| U-Net R50 2.5D, lr 1e-4, liver crop + flips | 2.5D (3 slices), liver crop | 131 | 0.575 ± 0.066 | 0.574 | 0.678 | 0.468 | 0.740 | 0.588 | 0.808 | 0.700 | 0.950 | 0.912 | 0.951 |

## Lesion detection and cost

| Model | Lesions found | Half found | < 0.1 mL found | False pieces | Params (M) | Min / epoch |
|---|---:|---:|---:|---:|---:|---:|
| U-Net 2D | 657 (63%) | 390 | 47 of 284 | 1237 | 7.8 | 9.6 |
| U-Net R50 2.5D, lr 1e-4 | 702 (68%) | 464 | 68 of 284 | 708 | 32.5 | 10.9 |
| U-Net R50 2.5D, lr 1e-4, liver crop | 737 (71%) | 502 | 74 of 284 | 748 | 32.5 | 11.2 |
| U-Net R50 2.5D, lr 1e-4, liver crop + flips | 742 (72%) | 516 | 81 of 284 | 625 | 32.5 | 11.2 |

## LiTS challenge scores (its own scoring code)

| Model | Liver + tumour Dice / case | Liver ASSD (mm) | Lesion ASSD (mm) | Lesion RVD | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm | Tumour burden RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net 2D | 0.933 | 2.811 | 0.931 | 0.174 | 0.121 | 0.269 | 0.100 | 0.449 | 0.685 | 0.100 |
| U-Net R50 2.5D, lr 1e-4 | 0.942 | 2.630 | 0.855 | 0.129 | 0.209 | 0.331 | 0.152 | 0.530 | 0.760 | 0.035 |
| U-Net R50 2.5D, lr 1e-4, liver crop | 0.955 | 1.922 | 0.870 | 0.081 | 0.218 | 0.361 | 0.154 | 0.581 | 0.801 | 0.031 |
| U-Net R50 2.5D, lr 1e-4, liver crop + flips | 0.956 | 1.894 | 0.831 | 0.090 | 0.244 | 0.368 | 0.159 | 0.590 | 0.800 | 0.031 |

Notes:

- Dice per patient = the LiTS 'Dice per case': Dice of each test patient, then the mean (median shown too). A patient without tumour scores 1 if no tumour is predicted, else 0.
- IoU per patient = IoU of each patient (IoU = Dice / (2 - Dice)), then the mean.
- Global = all test voxels pooled into one score (LiTS 'Dice global'); large tumours dominate it. Precision and recall are global, for tumour voxels.
- Liver = healthy liver (label 1) only, as in nnU-Net; LiTS scores liver and tumour together.
- All scores after the 3D clean-up, on the slices that contain liver in the reference.
- Lesions = 3D connected pieces of tumour (6-connectivity). Found = any overlap with the prediction; half found = at least 50% of its voxels; false pieces = predicted tumour pieces touching no true lesion.
- + flips = test-time flips: each slice also predicted mirrored, the 4 predictions averaged (no retraining).
- LiTS challenge scores = as the challenge's own scoring code computes them (src/lits_metrics.py, ported from github.com/PatrickChrist/lits-challenge-scoring), over all test patients together: liver = liver + tumour; lesions matched 3D piece to 3D piece and detected when IoU > 0.5; lesion ASSD and RVD = mean over the detected lesions, RVD = (true - predicted) / predicted volume as the code computes it; F1 by lesion diameter (sphere of the same volume) as in the paper's Table 7; tumour burden = tumour share of liver + tumour, RMSE of true minus predicted. '-' = run not rescored since this was added.
