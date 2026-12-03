# Dataset and preparation

How the data was obtained, prepared and split for every model in the other tables.

| Item | Value |
|---|---|
| Source | Medical Segmentation Decathlon, Task03_Liver (medicaldecathlon.com): the LiTS 2017 challenge data in NIfTI format |
| Scans used | 131 contrast-enhanced abdominal CT scans with reference labels (liver_0 ... liver_130); the 70 test scans have no public labels and are not used |
| Labels | 0 background, 1 liver, 2 tumour (any liver lesion) |
| Slices | 58,638 in total, 19,163 containing liver or tumour |
| In-plane voxel size (mm) | 0.77 (range 0.56-1.00) |
| Slice thickness (mm) | 1.00 (range 0.70-5.00) |
| Scans without tumour | 13 |
| Tumour volume per scan with tumour (mL) | median 16.6 (range 0.04-988) |
| Lesions (3D, 6-connected) | 1,037: < 0.1 mL 284, 0.1-1 mL 404, 1-10 mL 229, >= 10 mL 120 |
| Pre-processing | HU clipped to [-17, 201] and scaled to 0-1, then to -1..1 (subtract 0.5, divide by 0.5); native 512x512 slices; only slices containing liver or tumour; 2.5D input = the slice and its two neighbours |
| Augmentation (training only) | random left-right and top-bottom flips, rotations by 90° |
| Fixed split (by patient) | 91 train / 20 validation / 20 test, seed 42 |
| 5-fold cross-validation (by patient) | each patient tested once; per fold 26-27 test, 20 validation, 84-85 train |
| Scoring | after a 3D clean-up (largest liver piece kept, tumour outside it removed), on the slices containing liver in the reference |
