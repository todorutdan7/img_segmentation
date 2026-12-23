# Tumour post-processing: unet_r50_2.5d_liver-crop_lr1e-4_loss-dice_ce_slice_flips

Saved predictions of 1 run(s) (test_tta): 20 test patients, 20 validation patients (a patient can be in the validation set of more than one fold). Every variant runs after the usual 3D clean-up. * = the setting of its family with the best validation tumour Dice per patient, where that beats the first row on validation: the fair results. A family without * did not help on validation. The other rows show the trade-off and were not chosen on test.

| Family | Variant | Val tumour Dice / patient | Test tumour Dice / patient | Test minus as reported | Better / worse | Lesions found | Half found | < 0.1 mL found | False pieces | Tumour-free kept clean | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 3D clean-up only (as reported) | 0.692 | 0.510 | +0.000 ± 0.000 | 0 / 0 | 151 of 168 | 115 | 24 of 38 | 188 | 0 of 2 | 0.219 | 0.458 | 0.200 | 0.552 | 0.822 |
| probability threshold | tumour where probability >= 0.3 | 0.642 | 0.506 | -0.005 ± 0.003 | 6 / 12 | 154 of 168 | 121 | 26 of 38 | 252 | 0 of 2 | 0.184 | 0.452 | 0.180 | 0.539 | 0.786 |
| probability threshold | tumour where probability >= 0.4 | 0.692 | 0.508 | -0.002 ± 0.002 | 6 / 12 | 151 of 168 | 116 | 24 of 38 | 227 | 0 of 2 | 0.196 | 0.452 | 0.190 | 0.523 | 0.820 |
| probability threshold | tumour where probability >= 0.5 | 0.693 | 0.517 | +0.007 ± 0.007 | 11 / 7 | 150 of 168 | 113 | 23 of 38 | 171 | 0 of 2 | 0.223 | 0.446 | 0.187 | 0.560 | 0.820 |
| probability threshold | tumour where probability >= 0.6 * | 0.741 | 0.518 | +0.007 ± 0.015 | 8 / 10 | 149 of 168 | 104 | 23 of 38 | 150 | 0 of 2 | 0.231 | 0.440 | 0.196 | 0.554 | 0.831 |
| probability threshold | tumour where probability >= 0.7 | 0.738 | 0.518 | +0.008 ± 0.019 | 8 / 10 | 146 of 168 | 98 | 23 of 38 | 136 | 0 of 2 | 0.246 | 0.440 | 0.205 | 0.561 | 0.846 |
| unsure pieces | pieces with top probability < 0.6 removed | 0.744 | 0.516 | +0.006 ± 0.005 | 11 / 3 | 150 of 168 | 115 | 24 of 38 | 136 | 0 of 2 | 0.263 | 0.458 | 0.226 | 0.552 | 0.822 |
| unsure pieces | pieces with top probability < 0.7 removed | 0.745 | 0.517 | +0.007 ± 0.005 | 13 / 3 | 148 of 168 | 115 | 24 of 38 | 116 | 0 of 2 | 0.285 | 0.458 | 0.238 | 0.552 | 0.822 |
| unsure pieces | pieces with top probability < 0.8 removed | 0.754 | 0.537 | +0.027 ± 0.018 | 14 / 3 | 147 of 168 | 115 | 23 of 38 | 80 | 0 of 2 | 0.332 | 0.458 | 0.268 | 0.560 | 0.835 |
| unsure pieces | pieces with top probability < 0.9 removed * | 0.755 | 0.538 | +0.027 ± 0.018 | 14 / 3 | 145 of 168 | 115 | 23 of 38 | 72 | 0 of 2 | 0.347 | 0.458 | 0.277 | 0.560 | 0.835 |
| small pieces | pieces < 0.01 mL removed | 0.744 | 0.512 | +0.001 ± 0.001 | 10 / 3 | 147 of 168 | 115 | 23 of 38 | 99 | 0 of 2 | 0.308 | 0.458 | 0.250 | 0.552 | 0.822 |
| small pieces | pieces < 0.02 mL removed | 0.745 | 0.514 | +0.003 ± 0.003 | 12 / 2 | 144 of 168 | 115 | 22 of 38 | 76 | 0 of 2 | 0.344 | 0.458 | 0.273 | 0.552 | 0.822 |
| small pieces | pieces < 0.05 mL removed * | 0.750 | 0.517 | +0.007 ± 0.006 | 13 / 3 | 135 of 168 | 114 | 18 of 38 | 54 | 0 of 2 | 0.399 | 0.458 | 0.307 | 0.552 | 0.822 |
| small pieces | pieces < 0.1 mL removed | 0.740 | 0.504 | -0.007 ± 0.006 | 12 / 5 | 109 of 168 | 95 | 5 of 38 | 38 | 0 of 2 | 0.446 | 0.393 | 0.235 | 0.552 | 0.822 |
| small pieces | pieces < 0.2 mL removed | 0.744 | 0.581 | +0.070 ± 0.076 | 12 / 7 | 94 of 168 | 84 | 3 of 38 | 18 | 2 of 2 | 0.518 | 0.339 | 0.137 | 0.552 | 0.822 |
| thin pieces | pieces on fewer than 2 slices removed | 0.748 | 0.520 | +0.010 ± 0.008 | 13 / 4 | 149 of 168 | 115 | 24 of 38 | 92 | 0 of 2 | 0.314 | 0.458 | 0.257 | 0.560 | 0.822 |
| thin pieces | pieces on fewer than 3 slices removed * | 0.755 | 0.523 | +0.013 ± 0.008 | 12 / 5 | 141 of 168 | 112 | 22 of 38 | 53 | 0 of 2 | 0.386 | 0.452 | 0.299 | 0.551 | 0.822 |
| Nicoara: opening | per-slice opening x1 * | 0.745 | 0.513 | +0.002 ± 0.002 | 11 / 7 | 149 of 168 | 113 | 24 of 38 | 110 | 0 of 2 | 0.279 | 0.452 | 0.234 | 0.574 | 0.817 |
| Nicoara: opening | per-slice opening x2 (as Nicoara) | 0.743 | 0.515 | +0.004 ± 0.007 | 10 / 8 | 135 of 168 | 91 | 17 of 38 | 62 | 0 of 2 | 0.301 | 0.375 | 0.196 | 0.538 | 0.817 |
| Nicoara: isolated slices | tumour slices with none within 1 removed * | 0.746 | 0.519 | +0.009 ± 0.008 | 10 / 2 | 149 of 168 | 115 | 24 of 38 | 148 | 0 of 2 | 0.248 | 0.458 | 0.223 | 0.552 | 0.822 |
| Nicoara: isolated slices | tumour slices with none within 2 removed (as Nicoara) | 0.746 | 0.519 | +0.008 ± 0.008 | 8 / 2 | 149 of 168 | 115 | 24 of 38 | 160 | 0 of 2 | 0.239 | 0.458 | 0.216 | 0.552 | 0.822 |
| Nicoara: gap filling | 1-slice gaps filled (as Nicoara) * | 0.692 | 0.512 | +0.001 ± 0.001 | 1 / 2 | 151 of 168 | 115 | 24 of 38 | 179 | 0 of 2 | 0.225 | 0.458 | 0.202 | 0.552 | 0.822 |
| Nicoara: all three | opening x2, isolated slices, gap filling, in her order * | 0.754 | 0.527 | +0.017 ± 0.011 | 12 / 6 | 131 of 168 | 91 | 16 of 38 | 49 | 0 of 2 | 0.333 | 0.375 | 0.207 | 0.538 | 0.817 |
| hole filling | holes inside tumour filled * | 0.692 | 0.510 | -0.000 ± 0.000 | 1 / 2 | 151 of 168 | 115 | 24 of 38 | 188 | 0 of 2 | 0.219 | 0.458 | 0.200 | 0.552 | 0.822 |

Test minus as reported = paired difference in tumour Dice per patient against the first row, ± std error, on the test patients. Lesion columns as in the comparison tables (src/lesions.py); detection precision / recall / F1 as the LiTS challenge scores them (src/lits_metrics.py, IoU > 0.5).
