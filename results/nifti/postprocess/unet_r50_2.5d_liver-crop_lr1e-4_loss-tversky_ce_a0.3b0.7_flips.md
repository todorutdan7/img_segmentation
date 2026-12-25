# Tumour post-processing: unet_r50_2.5d_liver-crop_lr1e-4_loss-tversky_ce_a0.3b0.7_flips

Saved predictions of 1 run(s) (test_tta): 20 test patients, 20 validation patients (a patient can be in the validation set of more than one fold). Every variant runs after the usual 3D clean-up. * = the setting of its family with the best validation tumour Dice per patient, where that beats the first row on validation: the fair results. A family without * did not help on validation. The other rows show the trade-off and were not chosen on test.

| Family | Variant | Val tumour Dice / patient | Test tumour Dice / patient | Test minus as reported | Better / worse | Lesions found | Half found | < 0.1 mL found | False pieces | Tumour-free kept clean | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 3D clean-up only (as reported) | 0.668 | 0.507 | +0.000 ± 0.000 | 0 / 0 | 141 of 168 | 118 | 21 of 38 | 60 | 0 of 2 | 0.411 | 0.506 | 0.361 | 0.608 | 0.816 |
| probability threshold | tumour where probability >= 0.3 * | 0.676 | 0.507 | +0.000 ± 0.007 | 9 / 8 | 142 of 168 | 125 | 21 of 38 | 65 | 0 of 2 | 0.394 | 0.500 | 0.346 | 0.613 | 0.864 |
| probability threshold | tumour where probability >= 0.4 | 0.673 | 0.506 | -0.001 ± 0.005 | 10 / 7 | 142 of 168 | 120 | 21 of 38 | 64 | 0 of 2 | 0.394 | 0.500 | 0.348 | 0.615 | 0.804 |
| probability threshold | tumour where probability >= 0.5 | 0.669 | 0.505 | -0.002 ± 0.004 | 7 / 9 | 140 of 168 | 117 | 20 of 38 | 53 | 0 of 2 | 0.429 | 0.506 | 0.364 | 0.623 | 0.841 |
| probability threshold | tumour where probability >= 0.6 | 0.664 | 0.500 | -0.007 ± 0.007 | 6 / 11 | 139 of 168 | 112 | 19 of 38 | 49 | 0 of 2 | 0.431 | 0.500 | 0.357 | 0.626 | 0.841 |
| probability threshold | tumour where probability >= 0.7 | 0.660 | 0.497 | -0.010 ± 0.009 | 7 / 10 | 138 of 168 | 106 | 18 of 38 | 49 | 0 of 2 | 0.418 | 0.488 | 0.325 | 0.622 | 0.855 |
| unsure pieces | pieces with top probability < 0.6 removed | 0.668 | 0.509 | +0.002 ± 0.002 | 5 / 1 | 140 of 168 | 118 | 20 of 38 | 44 | 0 of 2 | 0.450 | 0.506 | 0.391 | 0.608 | 0.816 |
| unsure pieces | pieces with top probability < 0.7 removed | 0.668 | 0.509 | +0.003 ± 0.002 | 5 / 1 | 140 of 168 | 118 | 20 of 38 | 42 | 0 of 2 | 0.457 | 0.506 | 0.392 | 0.608 | 0.816 |
| unsure pieces | pieces with top probability < 0.8 removed * | 0.722 | 0.510 | +0.003 ± 0.002 | 7 / 2 | 138 of 168 | 118 | 19 of 38 | 31 | 0 of 2 | 0.494 | 0.506 | 0.420 | 0.608 | 0.816 |
| unsure pieces | pieces with top probability < 0.9 removed | 0.713 | 0.510 | +0.003 ± 0.002 | 7 / 2 | 137 of 168 | 118 | 19 of 38 | 30 | 0 of 2 | 0.500 | 0.506 | 0.424 | 0.608 | 0.816 |
| small pieces | pieces < 0.01 mL removed | 0.668 | 0.507 | -0.000 ± 0.000 | 1 / 3 | 137 of 168 | 118 | 19 of 38 | 47 | 0 of 2 | 0.452 | 0.506 | 0.393 | 0.608 | 0.816 |
| small pieces | pieces < 0.02 mL removed | 0.668 | 0.507 | -0.000 ± 0.000 | 3 / 2 | 135 of 168 | 118 | 17 of 38 | 40 | 0 of 2 | 0.475 | 0.506 | 0.410 | 0.608 | 0.816 |
| small pieces | pieces < 0.05 mL removed | 0.668 | 0.506 | -0.001 ± 0.001 | 5 / 3 | 128 of 168 | 117 | 13 of 38 | 28 | 0 of 2 | 0.525 | 0.500 | 0.441 | 0.608 | 0.816 |
| small pieces | pieces < 0.1 mL removed * | 0.670 | 0.552 | +0.046 ± 0.050 | 7 / 3 | 119 of 168 | 112 | 9 of 38 | 15 | 1 of 2 | 0.591 | 0.482 | 0.459 | 0.608 | 0.816 |
| small pieces | pieces < 0.2 mL removed | 0.651 | 0.560 | +0.053 ± 0.081 | 7 / 8 | 97 of 168 | 91 | 5 of 38 | 10 | 2 of 2 | 0.611 | 0.393 | 0.310 | 0.608 | 0.816 |
| thin pieces | pieces on fewer than 2 slices removed | 0.659 | 0.500 | -0.007 ± 0.010 | 8 / 5 | 136 of 168 | 117 | 19 of 38 | 33 | 0 of 2 | 0.491 | 0.500 | 0.411 | 0.608 | 0.816 |
| thin pieces | pieces on fewer than 3 slices removed | 0.661 | 0.559 | +0.052 ± 0.053 | 9 / 8 | 125 of 168 | 110 | 17 of 38 | 21 | 1 of 2 | 0.551 | 0.482 | 0.441 | 0.598 | 0.828 |
| Nicoara: opening | per-slice opening x1 * | 0.668 | 0.506 | -0.000 ± 0.000 | 7 / 8 | 140 of 168 | 117 | 20 of 38 | 53 | 0 of 2 | 0.424 | 0.500 | 0.360 | 0.626 | 0.816 |
| Nicoara: opening | per-slice opening x2 (as Nicoara) | 0.664 | 0.501 | -0.006 ± 0.003 | 6 / 11 | 130 of 168 | 110 | 15 of 38 | 41 | 0 of 2 | 0.438 | 0.464 | 0.343 | 0.608 | 0.816 |
| Nicoara: isolated slices | tumour slices with none within 1 removed | 0.659 | 0.498 | -0.009 ± 0.009 | 6 / 3 | 138 of 168 | 117 | 20 of 38 | 50 | 0 of 2 | 0.435 | 0.500 | 0.369 | 0.608 | 0.816 |
| Nicoara: isolated slices | tumour slices with none within 2 removed (as Nicoara) | 0.659 | 0.497 | -0.009 ± 0.009 | 4 / 3 | 138 of 168 | 117 | 20 of 38 | 52 | 0 of 2 | 0.429 | 0.500 | 0.369 | 0.608 | 0.816 |
| Nicoara: gap filling | 1-slice gaps filled (as Nicoara) * | 0.668 | 0.507 | +0.001 ± 0.001 | 1 / 1 | 141 of 168 | 118 | 21 of 38 | 59 | 0 of 2 | 0.417 | 0.506 | 0.359 | 0.608 | 0.812 |
| Nicoara: all three | opening x2, isolated slices, gap filling, in her order | 0.656 | 0.494 | -0.012 ± 0.010 | 5 / 12 | 128 of 168 | 109 | 15 of 38 | 35 | 0 of 2 | 0.461 | 0.458 | 0.342 | 0.616 | 0.812 |
| hole filling | holes inside tumour filled * | 0.668 | 0.507 | +0.000 ± 0.000 | 1 / 1 | 141 of 168 | 118 | 21 of 38 | 60 | 0 of 2 | 0.411 | 0.506 | 0.361 | 0.608 | 0.816 |

Test minus as reported = paired difference in tumour Dice per patient against the first row, ± std error, on the test patients. Lesion columns as in the comparison tables (src/lesions.py); detection precision / recall / F1 as the LiTS challenge scores them (src/lits_metrics.py, IoU > 0.5).
