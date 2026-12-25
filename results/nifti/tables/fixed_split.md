# All models on the fixed split

The same 20 test patients for every model (fixed split by patient). With so few patients, differences of a few hundredths are within noise; the 5-fold table is the reliable comparison.

## Segmentation (pixel level)

| Model | Input | Tumour Dice / patient | median | Tumour IoU / patient | Tumour Dice global | Tumour IoU global | Tumour precision | Tumour recall | Liver Dice / patient | Liver IoU / patient | Liver Dice global |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net 2.5D | 2.5D (3 slices) | 0.376 | 0.326 | 0.289 | 0.745 | 0.594 | 0.802 | 0.696 | 0.920 | 0.857 | 0.931 |
| MultiResUNet 2D, batch 4x2 | 2D | 0.377 | 0.436 | 0.285 | 0.721 | 0.563 | 0.770 | 0.677 | 0.933 | 0.876 | 0.936 |
| U-Net 2D | 2D | 0.424 | 0.436 | 0.324 | 0.762 | 0.616 | 0.821 | 0.711 | 0.933 | 0.876 | 0.941 |
| Attention U-Net 2D | 2D | 0.445 | 0.529 | 0.341 | 0.762 | 0.616 | 0.813 | 0.717 | 0.930 | 0.871 | 0.933 |
| U-Net++ R50 2.5D, lr 1e-4, batch 4x2 | 2.5D (3 slices) | 0.415 | 0.417 | 0.328 | 0.754 | 0.606 | 0.840 | 0.685 | 0.943 | 0.894 | 0.952 |
| U-Net R50 2.5D, lr 1e-4, per-slice Dice loss, Dice weight 0.3 | 2.5D (3 slices) | 0.421 | 0.439 | 0.327 | 0.746 | 0.595 | 0.865 | 0.656 | 0.932 | 0.877 | 0.943 |
| Attention U-Net R50 2.5D | 2.5D (3 slices) | 0.435 | 0.535 | 0.335 | 0.728 | 0.572 | 0.824 | 0.652 | 0.939 | 0.886 | 0.943 |
| U-Net R50 2.5D, lr 1e-4, per-slice + batch Dice loss | 2.5D (3 slices) | 0.441 | 0.524 | 0.337 | 0.770 | 0.626 | 0.850 | 0.704 | 0.944 | 0.896 | 0.944 |
| U-Net R50 2D | 2D | 0.448 | 0.479 | 0.344 | 0.763 | 0.616 | 0.848 | 0.693 | 0.933 | 0.877 | 0.934 |
| U-Net R50 2.5D | 2.5D (3 slices) | 0.469 | 0.557 | 0.367 | 0.759 | 0.611 | 0.863 | 0.677 | 0.948 | 0.901 | 0.949 |
| U-Net R50 2.5D, lr 1e-4, liver crop 640 px | 2.5D (3 slices), liver crop 640 px | 0.476 | 0.546 | 0.362 | 0.738 | 0.585 | 0.833 | 0.662 | 0.946 | 0.900 | 0.953 |
| U-Net R50 2.5D, lr 1e-4, liver crop 640 px + flips | 2.5D (3 slices), liver crop 640 px | 0.478 | 0.569 | 0.368 | 0.766 | 0.621 | 0.842 | 0.703 | 0.950 | 0.906 | 0.954 |
| U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) | 2.5D (3 slices), liver crop | 0.486 | 0.624 | 0.374 | 0.775 | 0.632 | 0.848 | 0.713 | 0.955 | 0.915 | 0.956 |
| U-Net R50 2.5D, lr 1e-4, per-slice Dice loss | 2.5D (3 slices) | 0.489 | 0.569 | 0.375 | 0.765 | 0.620 | 0.857 | 0.691 | 0.937 | 0.884 | 0.944 |
| U-Net R50 2.5D, lr 1e-4 | 2.5D (3 slices) | 0.504 | 0.580 | 0.410 | 0.753 | 0.604 | 0.893 | 0.651 | 0.947 | 0.900 | 0.948 |
| U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) + flips | 2.5D (3 slices), liver crop | 0.507 | 0.639 | 0.396 | 0.783 | 0.644 | 0.860 | 0.719 | 0.957 | 0.919 | 0.958 |
| U-Net R50 2.5D, lr 1e-4, liver crop + flips | 2.5D (3 slices), liver crop | 0.508 | 0.623 | 0.404 | 0.766 | 0.621 | 0.877 | 0.681 | 0.952 | 0.910 | 0.955 |
| U-Net R50 2.5D, lr 1e-4, liver crop | 2.5D (3 slices), liver crop | 0.509 | 0.651 | 0.404 | 0.765 | 0.620 | 0.868 | 0.685 | 0.954 | 0.912 | 0.957 |
| U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss + flips | 2.5D (3 slices), liver crop | 0.510 | 0.610 | 0.396 | 0.766 | 0.621 | 0.862 | 0.690 | 0.954 | 0.913 | 0.955 |
| U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss | 2.5D (3 slices), liver crop | 0.512 | 0.628 | 0.403 | 0.763 | 0.617 | 0.861 | 0.685 | 0.953 | 0.911 | 0.953 |

## Lesion detection and cost

| Model | Lesions found | Half found | < 0.1 mL found | False pieces | Params (M) | Min / epoch |
|---|---:|---:|---:|---:|---:|---:|
| U-Net 2.5D | 110 (65%) | 75 | 8 of 38 | 69 | 7.8 | 9.5 |
| MultiResUNet 2D, batch 4x2 | 110 (65%) | 77 | 9 of 38 | 83 | 7.2 | 27.9 |
| U-Net 2D | 124 (74%) | 93 | 11 of 38 | 131 | 7.8 | 9.3 |
| Attention U-Net 2D | 125 (74%) | 93 | 12 of 38 | 115 | 7.9 | 11.1 |
| U-Net++ R50 2.5D, lr 1e-4, batch 4x2 | 130 (77%) | 93 | 15 of 38 | 55 | 49.0 | 32.8 |
| U-Net R50 2.5D, lr 1e-4, per-slice Dice loss, Dice weight 0.3 | 144 (86%) | 99 | 25 of 38 | 232 | 32.5 | 12.1 |
| Attention U-Net R50 2.5D | 114 (68%) | 79 | 9 of 38 | 73 | 34.4 | 10.7 |
| U-Net R50 2.5D, lr 1e-4, per-slice + batch Dice loss | 142 (85%) | 103 | 19 of 38 | 109 | 32.5 | 12.3 |
| U-Net R50 2D | 121 (72%) | 79 | 10 of 38 | 89 | 32.5 | 9.4 |
| U-Net R50 2.5D | 123 (73%) | 88 | 9 of 38 | 92 | 32.5 | 9.4 |
| U-Net R50 2.5D, lr 1e-4, liver crop 640 px | 135 (80%) | 87 | 18 of 38 | 61 | 32.5 | 19.1 |
| U-Net R50 2.5D, lr 1e-4, liver crop 640 px + flips | 135 (80%) | 92 | 17 of 38 | 51 | 32.5 | 19.1 |
| U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) | 139 (83%) | 114 | 18 of 38 | 68 | 32.5 | 12.5 |
| U-Net R50 2.5D, lr 1e-4, per-slice Dice loss | 146 (87%) | 111 | 21 of 38 | 294 | 32.5 | 12.4 |
| U-Net R50 2.5D, lr 1e-4 | 125 (74%) | 85 | 13 of 38 | 57 | 32.5 | 12.1 |
| U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) + flips | 141 (84%) | 118 | 21 of 38 | 60 | 32.5 | 12.5 |
| U-Net R50 2.5D, lr 1e-4, liver crop + flips | 136 (81%) | 99 | 17 of 38 | 74 | 32.5 | 12.5 |
| U-Net R50 2.5D, lr 1e-4, liver crop | 138 (82%) | 99 | 18 of 38 | 79 | 32.5 | 12.5 |
| U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss + flips | 151 (90%) | 115 | 24 of 38 | 188 | 32.5 | 12.5 |
| U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss | 152 (90%) | 111 | 25 of 38 | 249 | 32.5 | 12.5 |

## LiTS challenge scores (its own scoring code)

| Model | Liver + tumour Dice / case | Liver ASSD (mm) | Lesion ASSD (mm) | Lesion RVD | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm | Tumour burden RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net 2.5D | 0.923 | 3.997 | 0.863 | 0.143 | 0.312 | 0.351 | 0.224 | 0.555 | 0.791 | 0.031 |
| MultiResUNet 2D, batch 4x2 | 0.936 | 3.739 | 0.853 | 0.081 | 0.282 | 0.345 | 0.222 | 0.451 | 0.790 | 0.035 |
| U-Net 2D | 0.937 | 3.369 | 0.736 | 0.151 | 0.270 | 0.435 | 0.228 | 0.616 | 0.841 | 0.028 |
| Attention U-Net 2D | 0.934 | 3.897 | 0.765 | 0.093 | 0.279 | 0.411 | 0.233 | 0.563 | 0.814 | 0.028 |
| U-Net++ R50 2.5D, lr 1e-4, batch 4x2 | 0.946 | 2.133 | 0.731 | 0.098 | 0.370 | 0.440 | 0.319 | 0.615 | 0.865 | 0.033 |
| U-Net R50 2.5D, lr 1e-4, per-slice Dice loss, Dice weight 0.3 | 0.934 | 3.631 | 0.701 | 0.140 | 0.184 | 0.446 | 0.207 | 0.507 | 0.829 | 0.030 |
| Attention U-Net R50 2.5D | 0.942 | 3.041 | 0.786 | 0.168 | 0.303 | 0.363 | 0.226 | 0.542 | 0.797 | 0.031 |
| U-Net R50 2.5D, lr 1e-4, per-slice + batch Dice loss | 0.948 | 2.275 | 0.739 | 0.079 | 0.271 | 0.423 | 0.253 | 0.500 | 0.863 | 0.029 |
| U-Net R50 2D | 0.937 | 3.333 | 0.822 | 0.141 | 0.286 | 0.375 | 0.195 | 0.577 | 0.865 | 0.028 |
| U-Net R50 2.5D | 0.950 | 1.990 | 0.743 | 0.134 | 0.317 | 0.417 | 0.229 | 0.591 | 0.847 | 0.027 |
| U-Net R50 2.5D, lr 1e-4, liver crop 640 px | 0.949 | 1.991 | 0.744 | 0.173 | 0.314 | 0.381 | 0.250 | 0.651 | 0.712 | 0.030 |
| U-Net R50 2.5D, lr 1e-4, liver crop 640 px + flips | 0.952 | 1.799 | 0.744 | 0.193 | 0.352 | 0.411 | 0.271 | 0.650 | 0.757 | 0.028 |
| U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) | 0.960 | 1.541 | 0.748 | 0.057 | 0.365 | 0.482 | 0.315 | 0.613 | 0.792 | 0.027 |
| U-Net R50 2.5D, lr 1e-4, per-slice Dice loss | 0.940 | 2.746 | 0.680 | 0.100 | 0.169 | 0.470 | 0.183 | 0.520 | 0.833 | 0.028 |
| U-Net R50 2.5D, lr 1e-4 | 0.951 | 2.362 | 0.717 | 0.103 | 0.328 | 0.399 | 0.246 | 0.623 | 0.861 | 0.031 |
| U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) + flips | 0.962 | 1.380 | 0.706 | 0.064 | 0.411 | 0.506 | 0.361 | 0.608 | 0.816 | 0.026 |
| U-Net R50 2.5D, lr 1e-4, liver crop + flips | 0.958 | 1.655 | 0.701 | 0.160 | 0.354 | 0.470 | 0.298 | 0.686 | 0.877 | 0.032 |
| U-Net R50 2.5D, lr 1e-4, liver crop | 0.959 | 1.648 | 0.738 | 0.180 | 0.345 | 0.458 | 0.281 | 0.631 | 0.876 | 0.032 |
| U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss + flips | 0.958 | 1.557 | 0.715 | 0.096 | 0.219 | 0.458 | 0.200 | 0.552 | 0.822 | 0.029 |
| U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss | 0.957 | 1.809 | 0.713 | 0.105 | 0.188 | 0.464 | 0.179 | 0.573 | 0.845 | 0.029 |

Notes:

- Dice per patient = the LiTS 'Dice per case': Dice of each test patient, then the mean (median shown too). A patient without tumour scores 1 if no tumour is predicted, else 0.
- IoU per patient = IoU of each patient (IoU = Dice / (2 - Dice)), then the mean.
- Global = all test voxels pooled into one score (LiTS 'Dice global'); large tumours dominate it. Precision and recall are global, for tumour voxels.
- Liver = healthy liver (label 1) only, as in nnU-Net; LiTS scores liver and tumour together.
- All scores after the 3D clean-up, on the slices that contain liver in the reference.
- Lesions = 3D connected pieces of tumour (6-connectivity). Found = any overlap with the prediction; half found = at least 50% of its voxels; false pieces = predicted tumour pieces touching no true lesion.
- + flips = test-time flips: each slice also predicted mirrored, the 4 predictions averaged (no retraining).
- LiTS challenge scores = as the challenge's own scoring code computes them (src/lits_metrics.py, ported from github.com/PatrickChrist/lits-challenge-scoring), over all test patients together: liver = liver + tumour; lesions matched 3D piece to 3D piece and detected when IoU > 0.5; lesion ASSD and RVD = mean over the detected lesions, RVD = (true - predicted) / predicted volume as the code computes it; F1 by lesion diameter (sphere of the same volume) as in the paper's Table 7; tumour burden = tumour share of liver + tumour, RMSE of true minus predicted. '-' = run not rescored since this was added.
- Run folders: U-Net 2.5D = runs/nifti/ablation/unet_2.5d; MultiResUNet 2D, batch 4x2 = runs/nifti/baseline/multiresunet_2d_batch4x2; U-Net 2D = runs/nifti/ablation/unet_2d; Attention U-Net 2D = runs/nifti/ablation/attention_unet_2d; U-Net++ R50 2.5D, lr 1e-4, batch 4x2 = runs/nifti/r50/unetpp_r50_2.5d_lr1e-4_batch4x2; U-Net R50 2.5D, lr 1e-4, per-slice Dice loss, Dice weight 0.3 = runs/nifti/r50/unet_r50_2.5d_lr1e-4_loss-dice_ce_slice_diceweight0.3; Attention U-Net R50 2.5D = runs/nifti/r50/attention_unet_r50_2.5d; U-Net R50 2.5D, lr 1e-4, per-slice + batch Dice loss = runs/nifti/r50/unet_r50_2.5d_lr1e-4_loss-dice_ce_slice_batch; U-Net R50 2D = runs/nifti/ablation/unet_r50_2d; U-Net R50 2.5D = runs/nifti/r50/unet_r50_2.5d; U-Net R50 2.5D, lr 1e-4, liver crop 640 px = runs/nifti/r50/unet_r50_2.5d_liver-crop640_lr1e-4; U-Net R50 2.5D, lr 1e-4, liver crop 640 px + flips = runs/nifti/r50/unet_r50_2.5d_liver-crop640_lr1e-4; U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) = runs/nifti/r50/unet_r50_2.5d_liver-crop_lr1e-4_loss-tversky_ce_a0.3b0.7; U-Net R50 2.5D, lr 1e-4, per-slice Dice loss = runs/nifti/r50/unet_r50_2.5d_lr1e-4_loss-dice_ce_slice; U-Net R50 2.5D, lr 1e-4 = runs/nifti/r50/unet_r50_2.5d_lr1e-4; U-Net R50 2.5D, lr 1e-4, liver crop, Tversky loss (α 0.3, β 0.7) + flips = runs/nifti/r50/unet_r50_2.5d_liver-crop_lr1e-4_loss-tversky_ce_a0.3b0.7; U-Net R50 2.5D, lr 1e-4, liver crop + flips = runs/nifti/r50/unet_r50_2.5d_liver-crop_lr1e-4; U-Net R50 2.5D, lr 1e-4, liver crop = runs/nifti/r50/unet_r50_2.5d_liver-crop_lr1e-4; U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss + flips = runs/nifti/r50/unet_r50_2.5d_liver-crop_lr1e-4_loss-dice_ce_slice; U-Net R50 2.5D, lr 1e-4, liver crop, per-slice Dice loss = runs/nifti/r50/unet_r50_2.5d_liver-crop_lr1e-4_loss-dice_ce_slice
