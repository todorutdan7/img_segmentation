# Tumour post-processing: unet_r50_2.5d_liver-crop_lr1e-4_flips

Saved predictions of 5 run(s) (test_tta): 131 test patients, 100 validation patients (a patient can be in the validation set of more than one fold). Every variant runs after the usual 3D clean-up. * = the setting of its family with the best validation tumour Dice per patient, where that beats the first row on validation: the fair results. A family without * did not help on validation. The other rows show the trade-off and were not chosen on test.

| Family | Variant | Val tumour Dice / patient | Test tumour Dice / patient | Test minus as reported | Better / worse | Lesions found | Half found | < 0.1 mL found | False pieces | Tumour-free kept clean | Detection precision | Detection recall | F1 < 10 mm | F1 10-20 mm | F1 > 20 mm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 3D clean-up only (as reported) | 0.588 | 0.574 | +0.000 ± 0.000 | 0 / 0 | 742 of 1037 | 516 | 81 of 284 | 625 | 5 of 13 | 0.244 | 0.368 | 0.159 | 0.590 | 0.800 |
| probability threshold | tumour where probability >= 0.3 | 0.598 | 0.575 | +0.001 ± 0.008 | 71 / 43 | 754 of 1037 | 547 | 85 of 284 | 754 | 4 of 13 | 0.232 | 0.379 | 0.155 | 0.595 | 0.799 |
| probability threshold | tumour where probability >= 0.4 | 0.596 | 0.571 | -0.003 ± 0.008 | 71 / 42 | 752 of 1037 | 531 | 85 of 284 | 713 | 4 of 13 | 0.235 | 0.375 | 0.159 | 0.585 | 0.802 |
| probability threshold | tumour where probability >= 0.5 * | 0.601 | 0.573 | -0.001 ± 0.002 | 44 / 63 | 729 of 1037 | 506 | 76 of 284 | 564 | 5 of 13 | 0.251 | 0.365 | 0.162 | 0.587 | 0.803 |
| probability threshold | tumour where probability >= 0.6 | 0.591 | 0.566 | -0.008 ± 0.003 | 39 / 72 | 725 of 1037 | 482 | 74 of 284 | 529 | 5 of 13 | 0.248 | 0.358 | 0.164 | 0.585 | 0.811 |
| probability threshold | tumour where probability >= 0.7 | 0.584 | 0.559 | -0.015 ± 0.004 | 37 / 74 | 718 of 1037 | 468 | 71 of 284 | 485 | 5 of 13 | 0.254 | 0.353 | 0.164 | 0.582 | 0.792 |
| unsure pieces | pieces with top probability < 0.6 removed | 0.605 | 0.574 | +0.000 ± 0.000 | 47 / 19 | 733 of 1037 | 516 | 80 of 284 | 437 | 5 of 13 | 0.295 | 0.368 | 0.171 | 0.591 | 0.800 |
| unsure pieces | pieces with top probability < 0.7 removed | 0.605 | 0.574 | +0.000 ± 0.000 | 50 / 24 | 728 of 1037 | 516 | 79 of 284 | 376 | 5 of 13 | 0.315 | 0.368 | 0.176 | 0.591 | 0.800 |
| unsure pieces | pieces with top probability < 0.8 removed | 0.604 | 0.577 | +0.003 ± 0.008 | 58 / 26 | 710 of 1037 | 514 | 77 of 284 | 279 | 6 of 13 | 0.358 | 0.367 | 0.192 | 0.593 | 0.802 |
| unsure pieces | pieces with top probability < 0.9 removed * | 0.614 | 0.575 | +0.001 ± 0.009 | 56 / 29 | 707 of 1037 | 513 | 75 of 284 | 257 | 6 of 13 | 0.370 | 0.367 | 0.195 | 0.594 | 0.802 |
| small pieces | pieces < 0.01 mL removed | 0.608 | 0.573 | -0.001 ± 0.001 | 39 / 18 | 722 of 1037 | 516 | 71 of 284 | 411 | 5 of 13 | 0.302 | 0.368 | 0.176 | 0.590 | 0.800 |
| small pieces | pieces < 0.02 mL removed * | 0.618 | 0.573 | -0.001 ± 0.001 | 42 / 24 | 705 of 1037 | 516 | 66 of 284 | 331 | 5 of 13 | 0.335 | 0.368 | 0.184 | 0.590 | 0.800 |
| small pieces | pieces < 0.05 mL removed | 0.609 | 0.571 | -0.003 ± 0.002 | 43 / 34 | 667 of 1037 | 508 | 54 of 284 | 240 | 5 of 13 | 0.384 | 0.365 | 0.197 | 0.586 | 0.800 |
| small pieces | pieces < 0.1 mL removed | 0.610 | 0.585 | +0.011 ± 0.014 | 46 / 48 | 612 of 1037 | 494 | 41 of 284 | 159 | 8 of 13 | 0.450 | 0.359 | 0.210 | 0.586 | 0.800 |
| small pieces | pieces < 0.2 mL removed | 0.601 | 0.582 | +0.008 ± 0.017 | 45 / 54 | 546 of 1037 | 458 | 33 of 284 | 113 | 9 of 13 | 0.497 | 0.335 | 0.171 | 0.586 | 0.800 |
| thin pieces | pieces on fewer than 2 slices removed * | 0.608 | 0.572 | -0.002 ± 0.002 | 54 / 26 | 716 of 1037 | 516 | 74 of 284 | 370 | 5 of 13 | 0.319 | 0.368 | 0.181 | 0.592 | 0.800 |
| thin pieces | pieces on fewer than 3 slices removed | 0.600 | 0.582 | +0.008 ± 0.011 | 57 / 42 | 679 of 1037 | 508 | 69 of 284 | 229 | 7 of 13 | 0.383 | 0.364 | 0.198 | 0.599 | 0.800 |
| Nicoara: opening | per-slice opening x1 | 0.596 | 0.573 | -0.001 ± 0.000 | 39 / 70 | 732 of 1037 | 510 | 76 of 284 | 509 | 5 of 13 | 0.266 | 0.362 | 0.160 | 0.582 | 0.800 |
| Nicoara: opening | per-slice opening x2 (as Nicoara) * | 0.601 | 0.562 | -0.012 ± 0.003 | 34 / 76 | 667 of 1037 | 476 | 52 of 284 | 353 | 5 of 13 | 0.315 | 0.354 | 0.168 | 0.578 | 0.802 |
| Nicoara: isolated slices | tumour slices with none within 1 removed * | 0.608 | 0.572 | -0.002 ± 0.002 | 29 / 16 | 731 of 1037 | 516 | 79 of 284 | 557 | 5 of 13 | 0.259 | 0.368 | 0.165 | 0.591 | 0.800 |
| Nicoara: isolated slices | tumour slices with none within 2 removed (as Nicoara) | 0.608 | 0.573 | -0.001 ± 0.001 | 27 / 10 | 732 of 1037 | 516 | 79 of 284 | 574 | 5 of 13 | 0.254 | 0.368 | 0.164 | 0.591 | 0.800 |
| Nicoara: gap filling | 1-slice gaps filled (as Nicoara) * | 0.588 | 0.574 | +0.000 ± 0.000 | 8 / 9 | 742 of 1037 | 518 | 81 of 284 | 612 | 5 of 13 | 0.247 | 0.368 | 0.159 | 0.591 | 0.800 |
| Nicoara: all three | opening x2, isolated slices, gap filling, in her order * | 0.606 | 0.574 | -0.000 ± 0.012 | 45 / 67 | 656 of 1037 | 476 | 51 of 284 | 313 | 7 of 13 | 0.333 | 0.354 | 0.173 | 0.578 | 0.802 |
| hole filling | holes inside tumour filled * | 0.588 | 0.574 | +0.000 ± 0.000 | 8 / 6 | 742 of 1037 | 516 | 81 of 284 | 625 | 5 of 13 | 0.244 | 0.368 | 0.159 | 0.590 | 0.800 |

Test minus as reported = paired difference in tumour Dice per patient against the first row, ± std error, on the test patients. Lesion columns as in the comparison tables (src/lesions.py); detection precision / recall / F1 as the LiTS challenge scores them (src/lits_metrics.py, IoU > 0.5).
