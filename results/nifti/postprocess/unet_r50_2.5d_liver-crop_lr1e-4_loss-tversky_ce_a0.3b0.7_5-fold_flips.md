# Tumour post-processing: unet_r50_2.5d_liver-crop_lr1e-4_loss-tversky_ce_a0.3b0.7_5-fold_flips

Saved predictions of 5 run(s) (test_tta): 131 test patients, 100 validation patients (a patient can be in the validation set of more than one fold). Every variant runs after the usual 3D clean-up. * = the setting of its family with the best validation tumour Dice per patient, where that beats the first row on validation: the fair results. A family without * did not help on validation. The other rows show the trade-off and were not chosen on test.

| Family | Variant | Val tumour Dice / patient | Test tumour Dice / patient | Test minus as reported | Better / worse | Lesions found | Half found | < 0.1 mL found | False pieces | Tumour-free kept clean | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 3D clean-up only (as reported) | 0.584 | 0.541 | +0.000 ± 0.000 | 0 / 0 | 748 of 1037 | 552 | 82 of 284 | 673 | 2 of 13 | 0.240 | 0.378 | 0.165 | 0.584 | 0.791 |
| probability threshold | tumour where probability >= 0.3 | 0.587 | 0.543 | +0.002 ± 0.003 | 59 / 55 | 762 of 1037 | 577 | 88 of 284 | 787 | 2 of 13 | 0.226 | 0.373 | 0.148 | 0.586 | 0.773 |
| probability threshold | tumour where probability >= 0.4 * | 0.587 | 0.541 | +0.000 ± 0.003 | 61 / 52 | 756 of 1037 | 566 | 85 of 284 | 726 | 2 of 13 | 0.232 | 0.376 | 0.163 | 0.581 | 0.779 |
| probability threshold | tumour where probability >= 0.5 | 0.581 | 0.547 | +0.006 ± 0.008 | 48 / 63 | 742 of 1037 | 549 | 81 of 284 | 599 | 3 of 13 | 0.245 | 0.374 | 0.180 | 0.589 | 0.799 |
| probability threshold | tumour where probability >= 0.6 | 0.586 | 0.560 | +0.019 ± 0.014 | 46 / 69 | 736 of 1037 | 531 | 79 of 284 | 570 | 5 of 13 | 0.252 | 0.375 | 0.173 | 0.595 | 0.794 |
| probability threshold | tumour where probability >= 0.7 | 0.582 | 0.564 | +0.023 ± 0.016 | 46 / 70 | 725 of 1037 | 514 | 74 of 284 | 538 | 6 of 13 | 0.249 | 0.363 | 0.176 | 0.581 | 0.789 |
| unsure pieces | pieces with top probability < 0.6 removed | 0.595 | 0.564 | +0.023 ± 0.013 | 45 / 20 | 737 of 1037 | 552 | 79 of 284 | 464 | 5 of 13 | 0.295 | 0.378 | 0.184 | 0.587 | 0.791 |
| unsure pieces | pieces with top probability < 0.7 removed * | 0.595 | 0.571 | +0.030 ± 0.015 | 50 / 24 | 727 of 1037 | 551 | 75 of 284 | 414 | 6 of 13 | 0.312 | 0.378 | 0.192 | 0.588 | 0.791 |
| unsure pieces | pieces with top probability < 0.8 removed | 0.593 | 0.570 | +0.029 ± 0.018 | 54 / 37 | 696 of 1037 | 551 | 68 of 284 | 314 | 7 of 13 | 0.360 | 0.378 | 0.212 | 0.596 | 0.793 |
| unsure pieces | pieces with top probability < 0.9 removed | 0.594 | 0.573 | +0.032 ± 0.018 | 54 / 38 | 690 of 1037 | 551 | 66 of 284 | 295 | 7 of 13 | 0.371 | 0.378 | 0.217 | 0.598 | 0.793 |
| small pieces | pieces < 0.01 mL removed | 0.584 | 0.556 | +0.015 ± 0.011 | 38 / 22 | 725 of 1037 | 552 | 72 of 284 | 477 | 4 of 13 | 0.292 | 0.378 | 0.185 | 0.584 | 0.791 |
| small pieces | pieces < 0.02 mL removed | 0.593 | 0.555 | +0.014 ± 0.011 | 39 / 27 | 714 of 1037 | 551 | 66 of 284 | 409 | 4 of 13 | 0.316 | 0.378 | 0.194 | 0.584 | 0.791 |
| small pieces | pieces < 0.05 mL removed | 0.591 | 0.559 | +0.018 ± 0.014 | 47 / 34 | 680 of 1037 | 548 | 55 of 284 | 292 | 5 of 13 | 0.367 | 0.377 | 0.215 | 0.584 | 0.791 |
| small pieces | pieces < 0.1 mL removed * | 0.610 | 0.564 | +0.023 ± 0.016 | 49 / 44 | 633 of 1037 | 531 | 43 of 284 | 208 | 6 of 13 | 0.414 | 0.366 | 0.219 | 0.581 | 0.791 |
| small pieces | pieces < 0.2 mL removed | 0.594 | 0.571 | +0.030 ± 0.020 | 48 / 51 | 569 of 1037 | 492 | 33 of 284 | 140 | 8 of 13 | 0.474 | 0.346 | 0.198 | 0.581 | 0.791 |
| thin pieces | pieces on fewer than 2 slices removed * | 0.590 | 0.562 | +0.021 ± 0.013 | 49 / 35 | 715 of 1037 | 551 | 72 of 284 | 380 | 5 of 13 | 0.327 | 0.377 | 0.197 | 0.586 | 0.791 |
| thin pieces | pieces on fewer than 3 slices removed | 0.581 | 0.575 | +0.034 ± 0.019 | 59 / 38 | 674 of 1037 | 541 | 67 of 284 | 256 | 8 of 13 | 0.379 | 0.370 | 0.212 | 0.591 | 0.793 |
| Nicoara: opening | per-slice opening x1 | 0.583 | 0.555 | +0.014 ± 0.011 | 46 / 65 | 734 of 1037 | 545 | 75 of 284 | 539 | 4 of 13 | 0.270 | 0.376 | 0.179 | 0.579 | 0.791 |
| Nicoara: opening | per-slice opening x2 (as Nicoara) * | 0.588 | 0.556 | +0.015 ± 0.014 | 41 / 74 | 693 of 1037 | 512 | 56 of 284 | 445 | 5 of 13 | 0.287 | 0.364 | 0.173 | 0.578 | 0.792 |
| Nicoara: isolated slices | tumour slices with none within 1 removed | 0.590 | 0.563 | +0.022 ± 0.013 | 34 / 18 | 737 of 1037 | 552 | 79 of 284 | 595 | 5 of 13 | 0.256 | 0.378 | 0.172 | 0.585 | 0.791 |
| Nicoara: isolated slices | tumour slices with none within 2 removed (as Nicoara) * | 0.594 | 0.564 | +0.023 ± 0.013 | 33 / 13 | 738 of 1037 | 552 | 79 of 284 | 615 | 5 of 13 | 0.251 | 0.378 | 0.171 | 0.585 | 0.791 |
| Nicoara: gap filling | 1-slice gaps filled (as Nicoara) * | 0.586 | 0.541 | +0.000 ± 0.000 | 6 / 9 | 748 of 1037 | 552 | 82 of 284 | 654 | 2 of 13 | 0.243 | 0.378 | 0.166 | 0.586 | 0.789 |
| Nicoara: all three | opening x2, isolated slices, gap filling, in her order * | 0.597 | 0.577 | +0.036 ± 0.019 | 50 / 68 | 687 of 1037 | 512 | 53 of 284 | 388 | 8 of 13 | 0.307 | 0.365 | 0.179 | 0.582 | 0.792 |
| hole filling | holes inside tumour filled * | 0.584 | 0.541 | +0.000 ± 0.000 | 11 / 9 | 748 of 1037 | 552 | 82 of 284 | 673 | 2 of 13 | 0.240 | 0.378 | 0.165 | 0.584 | 0.791 |

Test minus as reported = paired difference in tumour Dice per patient against the first row, ± std error, on the test patients. Lesion columns as in the comparison tables (src/lesions.py); detection precision / recall / F1 as the LiTS challenge scores them (src/lits_metrics.py, IoU > 0.5).
