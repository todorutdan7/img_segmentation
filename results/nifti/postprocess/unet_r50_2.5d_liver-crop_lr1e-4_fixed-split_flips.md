# Tumour post-processing: unet_r50_2.5d_liver-crop_lr1e-4_fixed-split_flips

Saved predictions of 1 run(s) (test_tta): 20 test patients, 20 validation patients (a patient can be in the validation set of more than one fold). Every variant runs after the usual 3D clean-up. * = the setting of its family with the best validation tumour Dice per patient, where that beats the first row on validation: the fair results. A family without * did not help on validation. The other rows show the trade-off and were not chosen on test.

| Family | Variant | Val tumour Dice / patient | Test tumour Dice / patient | Test minus as reported | Better / worse | Lesions found | Half found | < 0.1 mL found | False pieces | Tumour-free kept clean | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 3D clean-up only (as reported) | 0.641 | 0.508 | +0.000 ± 0.000 | 0 / 0 | 136 of 168 | 99 | 17 of 38 | 74 | 0 of 2 | 0.354 | 0.470 | 0.298 | 0.686 | 0.877 |
| probability threshold | tumour where probability >= 0.3 | 0.652 | 0.512 | +0.003 ± 0.004 | 10 / 8 | 138 of 168 | 105 | 18 of 38 | 85 | 0 of 2 | 0.338 | 0.464 | 0.284 | 0.655 | 0.859 |
| probability threshold | tumour where probability >= 0.4 | 0.648 | 0.510 | +0.001 ± 0.002 | 12 / 6 | 138 of 168 | 103 | 18 of 38 | 81 | 0 of 2 | 0.339 | 0.464 | 0.287 | 0.675 | 0.859 |
| probability threshold | tumour where probability >= 0.5 | 0.640 | 0.508 | -0.001 ± 0.004 | 7 / 9 | 135 of 168 | 98 | 17 of 38 | 63 | 0 of 2 | 0.365 | 0.458 | 0.294 | 0.692 | 0.877 |
| probability threshold | tumour where probability >= 0.6 * | 0.680 | 0.499 | -0.009 ± 0.006 | 5 / 11 | 133 of 168 | 95 | 17 of 38 | 61 | 0 of 2 | 0.367 | 0.452 | 0.290 | 0.682 | 0.877 |
| probability threshold | tumour where probability >= 0.7 | 0.672 | 0.492 | -0.016 ± 0.009 | 5 / 11 | 132 of 168 | 90 | 17 of 38 | 53 | 0 of 2 | 0.372 | 0.440 | 0.286 | 0.666 | 0.895 |
| unsure pieces | pieces with top probability < 0.6 removed | 0.690 | 0.512 | +0.003 ± 0.003 | 6 / 2 | 134 of 168 | 99 | 17 of 38 | 45 | 0 of 2 | 0.420 | 0.470 | 0.329 | 0.686 | 0.877 |
| unsure pieces | pieces with top probability < 0.7 removed * | 0.690 | 0.512 | +0.003 ± 0.003 | 6 / 3 | 132 of 168 | 99 | 17 of 38 | 41 | 0 of 2 | 0.434 | 0.470 | 0.337 | 0.686 | 0.877 |
| unsure pieces | pieces with top probability < 0.8 removed | 0.686 | 0.511 | +0.003 ± 0.003 | 7 / 4 | 129 of 168 | 99 | 17 of 38 | 27 | 0 of 2 | 0.497 | 0.470 | 0.357 | 0.695 | 0.877 |
| unsure pieces | pieces with top probability < 0.9 removed | 0.686 | 0.511 | +0.003 ± 0.003 | 7 / 4 | 128 of 168 | 99 | 16 of 38 | 21 | 0 of 2 | 0.523 | 0.470 | 0.366 | 0.695 | 0.877 |
| small pieces | pieces < 0.01 mL removed | 0.638 | 0.509 | +0.000 ± 0.000 | 5 / 2 | 132 of 168 | 99 | 14 of 38 | 48 | 0 of 2 | 0.418 | 0.470 | 0.328 | 0.686 | 0.877 |
| small pieces | pieces < 0.02 mL removed | 0.638 | 0.509 | +0.000 ± 0.000 | 7 / 0 | 130 of 168 | 99 | 14 of 38 | 36 | 0 of 2 | 0.457 | 0.470 | 0.342 | 0.686 | 0.877 |
| small pieces | pieces < 0.05 mL removed | 0.636 | 0.557 | +0.049 ± 0.050 | 7 / 5 | 121 of 168 | 98 | 9 of 38 | 24 | 1 of 2 | 0.530 | 0.470 | 0.372 | 0.686 | 0.877 |
| small pieces | pieces < 0.1 mL removed | 0.626 | 0.608 | +0.099 ± 0.069 | 7 / 6 | 110 of 168 | 92 | 5 of 38 | 9 | 2 of 2 | 0.626 | 0.458 | 0.398 | 0.686 | 0.877 |
| small pieces | pieces < 0.2 mL removed * | 0.650 | 0.576 | +0.068 ± 0.078 | 6 / 8 | 88 of 168 | 74 | 2 of 38 | 5 | 2 of 2 | 0.663 | 0.363 | 0.210 | 0.686 | 0.877 |
| thin pieces | pieces on fewer than 2 slices removed | 0.636 | 0.509 | +0.001 ± 0.002 | 6 / 4 | 131 of 168 | 99 | 15 of 38 | 43 | 0 of 2 | 0.434 | 0.470 | 0.337 | 0.686 | 0.877 |
| thin pieces | pieces on fewer than 3 slices removed * | 0.676 | 0.528 | +0.020 ± 0.058 | 6 / 7 | 120 of 168 | 93 | 13 of 38 | 25 | 1 of 2 | 0.510 | 0.452 | 0.371 | 0.672 | 0.858 |
| Nicoara: opening | per-slice opening x1 | 0.637 | 0.507 | -0.001 ± 0.000 | 4 / 12 | 134 of 168 | 98 | 17 of 38 | 55 | 0 of 2 | 0.388 | 0.464 | 0.305 | 0.686 | 0.877 |
| Nicoara: opening | per-slice opening x2 (as Nicoara) | 0.623 | 0.498 | -0.010 ± 0.005 | 5 / 11 | 122 of 168 | 86 | 11 of 38 | 43 | 0 of 2 | 0.412 | 0.435 | 0.281 | 0.673 | 0.877 |
| Nicoara: isolated slices | tumour slices with none within 1 removed | 0.636 | 0.508 | -0.001 ± 0.001 | 2 / 2 | 134 of 168 | 99 | 17 of 38 | 64 | 0 of 2 | 0.374 | 0.470 | 0.310 | 0.686 | 0.877 |
| Nicoara: isolated slices | tumour slices with none within 2 removed (as Nicoara) | 0.636 | 0.507 | -0.001 ± 0.001 | 1 / 2 | 134 of 168 | 99 | 17 of 38 | 68 | 0 of 2 | 0.367 | 0.470 | 0.306 | 0.686 | 0.877 |
| Nicoara: gap filling | 1-slice gaps filled (as Nicoara) * | 0.641 | 0.508 | +0.000 ± 0.000 | 1 / 1 | 136 of 168 | 99 | 17 of 38 | 72 | 0 of 2 | 0.362 | 0.470 | 0.291 | 0.686 | 0.877 |
| Nicoara: all three | opening x2, isolated slices, gap filling, in her order | 0.623 | 0.550 | +0.042 ± 0.051 | 7 / 10 | 121 of 168 | 86 | 11 of 38 | 34 | 1 of 2 | 0.442 | 0.435 | 0.291 | 0.694 | 0.877 |
| hole filling | holes inside tumour filled * | 0.641 | 0.508 | -0.000 ± 0.000 | 1 / 1 | 136 of 168 | 99 | 17 of 38 | 74 | 0 of 2 | 0.354 | 0.470 | 0.298 | 0.686 | 0.877 |

Test minus as reported = paired difference in tumour Dice per patient against the first row, ± std error, on the test patients. Lesion columns as in the comparison tables (src/lesions.py); detection precision / recall / F1 as the LiTS challenge scores them (src/lits_metrics.py, IoU > 0.5).
