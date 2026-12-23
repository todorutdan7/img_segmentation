# Published LiTS results

Context for our results. Two families of numbers that must not be ranked against each other: the official 70-scan test set (hidden labels, scored by the LiTS server, which has accepted no submissions since 31 August 2022) and 5-fold cross-validation on the 131 labelled scans, as we do. nnU-Net's official test score is about 0.10 higher than its own cross-validation score.

## 5-fold cross-validation on the 131 labelled scans (comparable)

| Method | Input | Tumour Dice per case | Liver Dice per case | Tumour-free patient, none predicted | Source |
|---|---|---:|---:|---|---|
| nnU-Net 2D (Isensee et al. 2021, LiTS entry) | 2D | 0.560 | 0.955 | left out of the mean (stricter) | arXiv 1904.08128, Table F.28 |
| nnU-Net 3D full resolution (2021, LiTS entry) | 3D | 0.625 | 0.958 | left out of the mean (stricter) | arXiv 1904.08128, Table F.28 |
| nnU-Net best ensemble + post-processing (2021) | 3D | 0.654 | 0.963 | left out of the mean (stricter) | arXiv 1904.08128, Table F.28 |
| Alkhadrawi & Mahmoud 2026 | 3D | 0.577 | 0.947 | same as ours (1 if none predicted) | arXiv 2609.33077 |
| **Ours: U-Net 2D** | 2D | **0.446** | 0.920 | 1 if none predicted (LiTS rule) | this work |
| **Ours: U-Net R50 2.5D, lr 1e-4** | 2.5D (3 slices) | **0.512** | 0.938 | 1 if none predicted (LiTS rule) | this work |
| **Ours: U-Net R50 2.5D, lr 1e-4, liver crop** | 2.5D (3 slices), liver crop | **0.545** | 0.949 | 1 if none predicted (LiTS rule) | this work |
| **Ours: U-Net R50 2.5D, lr 1e-4, liver crop + flips** | 2.5D (3 slices), liver crop | **0.574** | 0.950 | 1 if none predicted (LiTS rule) | this work |

nnU-Net leaves a correctly empty tumour-free patient out of its mean instead of counting it as 1, which makes its numbers about 0.03 stricter than ours. Our liver is healthy liver only (as nnU-Net); we score only slices containing liver.

## Official 70-scan LiTS test set (context only)

| Method | Year | Tumour Dice per case | Tumour Dice global | Liver Dice per case | Source |
|---|---:|---:|---:|---:|---|
| X. Han (ISBI 2017 winner), 2.5D residual U-Net, 2 stages | 2017 | 0.674 | - | - | Bilic et al. 2023, Table 7 |
| J. Zou (MICCAI 2017 winner), cascaded U-Nets | 2017 | 0.702 | 0.794 | 0.961 | Bilic et al. 2023; global from Li et al. 2018 |
| H-DenseUNet (Li et al., IEEE TMI) | 2018 | 0.722 | 0.824 | 0.961 | arXiv 1709.07330 |
| 3D AH-Net (Liu et al., MICCAI) | 2018 | 0.634 | 0.834 | 0.963 | arXiv 1711.08580 |
| RA-UNet (Jin et al.) | 2018 | 0.595 | 0.795 | 0.961 | arXiv 1811.01328 |
| nnU-Net, MSD 2018 (Isensee et al.) | 2018 | 0.739 | - | 0.962 | Bilic et al. 2023, Table 7 |
| E2Net (Tang et al., MICCAI) | 2020 | 0.724 | 0.829 | 0.964 | arXiv 2007.09791 |
| nnU-Net (Isensee et al., Nature Methods) | 2021 | 0.763 | 0.858 | 0.967 | arXiv 1904.08128; global from the CodaLab leaderboard |
| Best leaderboard entry (DeepwiseAI, no paper) | 2021 | 0.822 | 0.878 | 0.967 | CodaLab competition 17094 |

The test scans have thicker slices (median 1.5 vs 1.0 mm), more tumours (median 5 vs 3 per scan) and about 2 tumour-free scans of 70 (13 of 131 in ours). Source of the challenge numbers: Bilic et al., The Liver Tumor Segmentation Benchmark (LiTS), Medical Image Analysis 84 (2023) 102680.

## The challenge's other tumour scores (official test set; ours: 5-fold, context only)

| Method | Tumour Dice per case | Lesion ASD (mm) | Lesion RVD | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X. Han (ISBI 2017, 1st) | 0.674 | 1.118 | -0.103 | 0.354 | 0.458 | 0.103 | 0.450 | 0.879 |
| J. Zou (MICCAI 2017, 1st) | 0.702 | 1.189 | 5.921 | 0.148 | 0.479 | 0.163 | 0.446 | 0.876 |
| X. Li, H-DenseUNet (MICCAI 2017, 2nd) | 0.686 | 1.073 | 5.164 | 0.426 | 0.515 | 0.150 | 0.544 | 0.907 |
| F. Isensee, nnU-Net (MICCAI 2018, 1st) | 0.739 | 0.903 | -0.074 | 0.502 | 0.554 | 0.239 | 0.564 | 0.915 |
| D. Xu (MICCAI 2018, 2nd) | 0.721 | 0.896 | -0.002 | 0.549 | 0.503 | 0.149 | 0.475 | 0.937 |
| **Ours, 5-fold: U-Net 2D** | 0.446 | 0.931 | 0.174 | 0.121 | 0.269 | 0.100 | 0.449 | 0.685 |
| **Ours, 5-fold: U-Net R50 2.5D, lr 1e-4** | 0.512 | 0.855 | 0.129 | 0.209 | 0.331 | 0.152 | 0.530 | 0.760 |
| **Ours, 5-fold: U-Net R50 2.5D, lr 1e-4, liver crop** | 0.545 | 0.870 | 0.081 | 0.218 | 0.361 | 0.154 | 0.581 | 0.801 |
| **Ours, 5-fold: U-Net R50 2.5D, lr 1e-4, liver crop + flips** | 0.574 | 0.831 | 0.090 | 0.244 | 0.368 | 0.159 | 0.590 | 0.800 |

Challenge rows: Bilic et al. 2023, Table 7 (the winners and runners-up). A lesion is detected when its 3D piece overlaps the predicted one with IoU > 0.5; precision and recall are counted over all scans. Our rows use the same definitions through a port of the challenge's scoring code (src/lits_metrics.py), but on the 131 labelled scans in 5-fold cross-validation, not on the 70 test scans, so they are context, not a ranking. The paper does not say how a lesion's diameter is measured; we use the diameter of a sphere of the same volume.

Our best model, **U-Net R50 2.5D, lr 1e-4, liver crop + flips**: tumour Dice per patient 0.574 (5-fold, all 131 patients).
