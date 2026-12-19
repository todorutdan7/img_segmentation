# Liver and Tumour Segmentation on CT (NIfTI)

Segment the liver and liver tumours in abdominal CT scans. Every pixel is
labelled background, liver or tumour. Everything is written from scratch in
PyTorch; no segmentation framework is used.

The data is **MSD Task03_Liver**: the 131 LiTS patients as NIfTI files, in
Hounsfield units. The framework, the models and the 3D viewer come from the
internship, which worked on a PNG export of the same patients (see
[Internship](#internship-png-export) at the end).

## Project layout

```
src/                     the framework: data loading, models, training, evaluation, viewer
data/                    datasets (not in git)
  Task03_Liver/            the NIfTI dataset
  nifti_cache_512/         the same scans cut into .npy slices, built by src.nifti
                           (nifti_cache_256/ for half resolution)
  internship_png/          the internship's PNG export
runs/                    trained models, one folder per run
  nifti/                   new models
  internship_png/          ablation_2070/, ablation_laptop/
results/                 reports and figures
  nifti/                   README.md = overview of every run (tables + figures);
                           summary/ comparisons/ kfold/ gradcam/ dataset/ viewer/
                           cases/ baseline/
  internship_png/          internship results, 3D Slicer files in slicer/
report/internship/       internship notebook and technical report (LaTeX + PDF)
architecture/            model drawings (PNG)
  nifti/                   the five models at 512: unet, attention_unet, *_r50
  internship_png/          the internship's two models at 256, with layer tables
```

## The data

One `.nii.gz` file is one whole CT scan: all slices stacked in 3D, plus a header
with the real size of a voxel in mm. Each voxel is a **Hounsfield unit** (HU):
air -1000, water 0, liver about 100, bone 1000 and up.

```
data/Task03_Liver/
  imagesTr/liver_0.nii.gz ... liver_130.nii.gz   131 CT scans, 512x512, 74-987 slices
  labelsTr/liver_0.nii.gz ... liver_130.nii.gz   131 label maps: 0 background, 1 liver, 2 tumour
  imagesTs/                                      70 scans WITHOUT labels - not used
  dataset.json                                   short description
```

Download (28.9 GB, CC BY-SA 4.0):

```bash
curl -L -o data/Task03_Liver.tar https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar
tar -xf data/Task03_Liver.tar -C data         # MD5 a90ec6c4aa7f6a3d087205e23d4e6397
```

The full study (spacing, HU per class, lesion sizes, split) is in
`results/nifti/dataset/dataset_report.txt`. In short: slices are 0.7-5 mm thick, liver
is 2.2% of voxels and tumour 0.12%, and two thirds of the 1,037 lesions are
smaller than 1 mL.

## How the data reaches the model

1. **Once:** `python -m src.nifti` cuts every scan into its 2D slices and saves
   them as `.npy` in `data/nifti_cache_512/` (~45 min, resumable). Values stay
   in HU. This exists because a `.nii.gz` must be unpacked whole, up to 1 GB,
   to read a single slice. `--resolution half` makes a 256 px cache instead.
2. **Every training step:** a slice is read from the cache, its HU are clipped
   to the window **[-17, 201]** (the range of liver and tumour voxels) and
   scaled to 0..1, then augmented and normalised.

Slices with no liver are skipped, as before (`skip_empty`). The split is by
patient with seed 42: 91 train, 20 validation, 20 test.

## Usage

Run everything from the project root with `python -m`, in the `seg` conda env.

```bash
python -m src.utils.viewer --scan 16                  # look at a scan + its labels, no model

python -m src.nifti                                   # build the 512 slice cache, once
python -m src.utils.nifti_report                      # dataset report -> results/nifti/dataset/
python -m src.utils.selftest unet                     # 9 checks before training

python -m src.train --arch unet                       # 512 px -> runs/nifti/baseline/unet_2d/
python -m src.train --arch attention_unet
python -m src.utils.compare --group nifti/baseline    # one group: table + figures -> results/nifti/comparisons/

python -m src.utils.reeval --group nifti/baseline     # re-score, incl. Dice per patient
python -m src.lits_metrics --group nifti/kfold        # the LiTS challenge's own scores, run by run
python -m src.postprocess_eval <runs> --split test_tta  # tumour post-processing on reeval --save-pred output
python -m src.utils.viewer --volume 16                # a trained model on one patient, 2D + 3D
python -m src.utils.view3d --volume 16 --nifti        # figures + .nii.gz for 3D Slicer
python -m src.utils.gradcam --run runs/nifti/r50/<run>  # where the model looks for tumour
python -m src.utils.case_figure 77 --compare 16       # one patient: slice, truth, tumour vs liver HU
python -m src.utils.results                          # every run -> results/nifti/README.md
python -m src.utils.tables                           # comparison tables -> results/nifti/tables/
python -m src.utils.diagram --arch both              # drawings -> architecture/nifti/
python -m src.utils.diagram_r50                      # the ResNet-50 ones
python -m src.utils.diagram_cascade                  # the two-stage liver-crop pipeline
```

The data format defaults to NIfTI. `--group` picks the folder under `runs/`;
`train` saves into `runs/nifti/<group>/` (default group `baseline`).

A run folder is named after what sets it apart: the model, `2d` or `2.5d`,
then only the settings that differ from the defaults (lr 1e-3, batch 8, 512 px,
40 epochs), e.g. `unet_r50_2.5d_lr1e-4_fold0` or
`unetpp_r50_2.5d_lr1e-4_batch4x2`. A repeat gets `_2`. `--run-name` overrides
it. The old timestamp names (`unet_r50_1793825576`) were renamed by
`python -m src.utils.rename_runs --apply`; the list is in `runs/renamed.json`.

**Resolution.** Training defaults to the full 512x512. `--resolution
full|half|quarter|eighth` (512/256/128/64 px) on `train` and `src.nifti`; on a
small GPU use e.g. `--resolution half` for both. A smaller cache is made from a
larger one in about a minute; otherwise the NIfTI files are read (~45 min).
Measured on an RTX 3050 Laptop (4 GB), one training step with mixed precision:

| | disk (all slices) | U-Net | Attention U-Net |
|---|---:|---|---|
| full, 512 | ~46 GB | batch ≤ 8 (3.1 GB) | batch ≤ 4 (1.9 GB) |
| half, 256 | ~11.5 GB | batch 16 fits (1.6 GB) | batch 16 fits (1.9 GB) |
| quarter, 128 | ~2.9 GB | trivial | trivial |

At 512 a step costs about 4x the time per slice of 256. Past 4 GB Windows moves
GPU memory into system RAM and training slows ~10x instead of failing, so watch
the time per epoch.

**The viewer** has two uses:
- `viewer --scan 16` shows the data only: `liver_16.nii.gz` and its labels, all
  slices, at 512, with no model. A slider scrolls through the scan, the planes
  show it from the front and side, and the right panel spins the liver and
  tumours in 3D. `--window -1000 1000` changes which HU are shown.
- `viewer --volume 16` with a trained model runs it on every slice of that
  patient and shows CT, truth and prediction, and where they disagree. Only
  slices containing liver are loaded; `--all-slices` loads all.

For NIfTI the slice thickness is read from the scan header, and `view3d --nifti`
exports the CT in HU at true voxel size. `viewer --from-export 16` reopens such
an export without the model.

**Models.** `--arch` picks one of six:

| `--arch` | Encoder | Parameters |
| --- | --- | --- |
| `unet`, `attention_unet` | trained from scratch, 32 base filters, depth 4 | 7.8 M, 7.9 M |
| `unet_r50`, `attention_unet_r50` | ResNet-50 pretrained on ImageNet (`--encoder-weights none` = random start), depth 5 | 32.5 M, 34.4 M |
| `unetpp_r50` | U-Net++ on the same ResNet-50 | 49.0 M |
| `multiresunet` | MultiResUNet (Ibtehaz & Rahman 2020), from scratch, depth 4 | 7.2 M |

MultiResUNet replaces each pair of 3x3 convolutions with a MultiRes block:
three 3x3 convolutions in a chain, whose outputs see 3x3, 5x5 and 7x7 of the
input, joined and added to a 1x1 shortcut. Each skip connection goes through a
"Res path" of 4, 3, 2 and 1 convolutions (top level down). It is built as in
the authors' Keras code, with our usual 1x1 head to the three classes. It is
smaller than U-Net but needs ~3x the memory and ~2.8x the time per step: at
512 batch 8 would take ~10.6 GB, so on an 8 GB card use
`--batch-size 4 --accum-steps 2`.

```bash
python -m src.train --arch multiresunet --batch-size 4 --accum-steps 2
```

U-Net++ adds a row of nodes on every skip, so each encoder level is refined
step by step before it reaches the decoder (the layout of
segmentation_models_pytorch). It is about 3x slower than `unet_r50` and needs
twice the memory: at 512 batch 4 takes ~4.1 GB, so batch 8 does not fit an
8 GB card. `--batch-size 4 --accum-steps 2` then adds up the gradients of two
batches before each update, so it trains like batch 8 at the same learning
rate (batch norm still sees 4 slices). Plain batch 4 at the same learning
rate was unstable: the tumour dropped to 0 in several early epochs.

`--in-slices 3` gives any model **2.5D input**: the slice and the one above and
below as three channels, the label staying the middle slice's (NIfTI only). It
also fills the three colour channels an ImageNet encoder expects. The ImageNet
weights (~100 MB) are downloaded on the first run. At 512 the ResNet-50 models
train about as fast as the from-scratch ones and need ~3.7 GB at batch 8.

```bash
python -m src.train --arch unet_r50 --in-slices 3 --group r50
python -m src.train --arch attention_unet_r50 --in-slices 3 --group r50
python -m src.train --arch unetpp_r50 --in-slices 3 --group r50 --batch-size 4 --accum-steps 2
```

**Two stages: liver crop** (`src/cascade.py`). Stage 1 is a trained run; its
predicted liver gives each test patient a square box (+10% margin,
`--crop-margin`). Stage 2 sees every slice cropped to that box and enlarged to
the training size: the liver's box is usually ~288 of 512 px wide, so lesions
appear ~1.8x larger per side. Stage 2 trains and validates on boxes around the
true liver (shifted and resized a little at random while training) and is
tested on stage 1's boxes. Its output is shrunk back and pasted into the full
slice before scoring, so its scores compare directly with every other run.
Stage 1 must have the same split and fold. The first stage-2 run writes
`<stage 1>/liver_boxes_test.json` and prints how much true liver and tumour
falls inside the boxes (`python -m src.cascade --stage1 <run>` does only that).

`--crop-size 640` enlarges the crop to 640 px instead of the slice size, for
more zoom on small lesions (median ~1.85x per side instead of ~1.5x) from the
same 512 cache. For the ResNet-50 U-Net at batch 8 that is ~5.7 GB instead of
~3.8 GB, and ~1.3-1.6x the time per step.

```bash
python -m src.train --arch unet_r50 --in-slices 3 --lr 1e-4 --group r50 --crop-liver runs/nifti/r50/unet_r50_2.5d_lr1e-4
python -m src.train --arch unet_r50 --in-slices 3 --lr 1e-4 --group r50 --crop-liver runs/nifti/r50/unet_r50_2.5d_lr1e-4 --crop-size 640
```

**Adding a model.** Add the class to `ARCHES` in `src/model.py` and its name to
`ARCH_NAMES` in `src/config.py`. The self-test's parameter check compares
against `src/utils/diagram.py`, which only knows the two from-scratch U-Nets;
the ResNet-50 drawings (`src/utils/diagram_r50.py`) count from the model itself.

## Scores

A model predicting background everywhere scores about 93% pixel accuracy,
because tumour is 0.12% of pixels and liver about 2%, so accuracy is never used.

- **Main score: tumour Dice per patient**, LiTS rules. Dice is computed for
  each test patient, then averaged (median reported too). A patient with no
  tumour scores 1 if none is predicted and 0 if some is. Pooled Dice, over all
  pixels together, is reported as well, but big tumours dominate it.
- **Best epoch:** training keeps the epoch with the best validation tumour
  Dice per patient (`--select-metric tumor_case`, the default;
  `--select-metric dice_fg` for the old rule).
- **3D clean-up** (`src/postprocess.py`, no retraining): the slices are stacked
  back into 3D, only the largest connected liver piece is kept, and tumour
  outside it is removed. `reeval` and `train` report every score raw and
  cleaned; `reeval --min-tumor-voxels N` also drops tumour pieces under N voxels.
- **Test-time flips** (`reeval --tta`, no retraining): each slice is predicted
  as it is, mirrored left-right, top-bottom and both; the four predictions
  are flipped back and their class probabilities averaged. It takes 4x as long
  and writes `metrics_test_tta.json` (and `*_test_tta.png`), so the plain
  scores stay; `src.lesions --split test_tta` and `src.utils.kfold --split
  test_tta` read them.
- **Lesions found, by size** (`src/lesions.py`, NIfTI only). Every true lesion
  (a 3D connected piece of tumour) counts on its own: *found* if any of it is
  predicted tumour, *≥ 50% found* if at least half is. Lesions are grouped by
  volume (< 0.1, 0.1-1, 1-10, ≥ 10 mL), and predicted tumour pieces touching no
  true lesion are counted as false ones. The 20 test patients of the fixed split
  hold 168 lesions, 114 of them under 1 mL, so this shows small-tumour changes
  that tumour Dice per patient hides. `train` and `reeval` write it into
  `metrics_test.json` (`scores.raw.lesions`, `scores.cleaned.lesions`);
  `python -m src.lesions --group nifti/r50` compares runs, and pools the folds
  of a k-fold model.
- **The LiTS challenge's own scores** (`src/lits_metrics.py`, NIfTI only), a
  port of the challenge's scoring code (github.com/PatrickChrist/lits-challenge-scoring,
  which the LiTS paper cites). Its additions:
  - liver Dice as liver + tumour;
  - lesion detection precision and recall, where a lesion counts as found
    only if the overlap of its 3D piece with the prediction is over 0.5 (IoU);
  - Dice, RVD and the surface distances ASSD and MSD (mm) of each detected
    lesion and of the liver;
  - the tumour-burden error;
  - F1 by lesion diameter (< 10, 10-20, > 20 mm), as in the paper's Table 7.

  The published code's lesion matching has two bugs, fixed here; the module's
  docstring lists them. `train` and `reeval` write the scores to
  `scores.raw.lits` / `scores.cleaned.lits`, and `python -m src.lits_metrics
  --group nifti/kfold --split test_tta` compares runs. `src.utils.tables` adds
  them to the tables and sets them next to the paper's Table 7 numbers.

**Tumour post-processing** (`src/postprocess_eval.py`, no retraining). It works on saved
predictions. `reeval --save-pred` keeps, for each patient, the truth, the raw
prediction, the tumour probability and the voxel size. It does this for the test
and the validation patients, in `pred_volumes_<split>/` in the run folder
(~1-3 MB a patient; not in git).

`python -m src.postprocess_eval <the 5 fold runs> --split test_tta --workers 8`
then tries 24 variants on the CPU, after the usual 3D clean-up:
- the supervisor's reference thesis (Nicoara 2021):
  - per-slice opening;
  - dropping a tumour slice with no tumour 2 slices either side;
  - filling a 1-slice gap;
- the steps common in LiTS entries: minimum lesion size, minimum number of
  slices, filling holes in tumours;
- the model's probability: a tumour threshold other than the argmax, and
  dropping pieces whose top probability is low.

Each family's setting is chosen on the validation patients and reported on test,
with tumour Dice per patient, lesion counts and the LiTS detection scores. Output:
`results/nifti/postprocess/`. The steps themselves are in `src/postprocess.py`.

**Loss.** `--loss dice_ce` (default) is 0.5 x Dice + 0.5 x cross-entropy, the
Dice summed over the whole batch for background, liver and tumour together, so
big tumours and background dominate it. `--loss dice_ce_slice` uses a Dice per
slice on liver and tumour only, each class scored on the slices that contain
it; slices without tumour are left to the cross-entropy. It aims at small
tumours. On the fixed split it found 146 of the 168 test lesions instead of
125, but predicted 294 false tumour pieces instead of 57, so the tumour Dice
per patient stayed about the same (0.489 vs 0.504); `--dice-weight 0.3` did
not help. `--loss dice_ce_slice_batch` averages that per-slice Dice with a
Dice over the whole batch on liver and tumour, where false tumour on any
slice counts against the batch's real tumour, to keep the small lesions and
lose the false ones.

Three more losses, each also blended with the cross-entropy (or focal) term at
`--dice-weight`:
- `--loss tversky_ce`: the Tversky index on liver and tumour over the batch,
  TP / (TP + α FP + β FN). `--tversky-alpha` weighs false tumour and
  `--tversky-beta` missed tumour; the defaults are 0.3 / 0.7 (Salehi et al. 2017).
  α > β fights false pieces, β > α finds more lesions, and 0.5 / 0.5 is exactly
  the batch Dice on liver and tumour.
- `--loss focal_tversky_ce`: the same raised to a power, (1 - Tversky) ^
  `--tversky-gamma` (0.75, Abraham & Khan 2019). It pushes harder on the class
  doing worse, the tumour.
- `--loss dice_focal`: the default Dice, with the focal loss (`--focal-gamma` 2,
  Lin et al. 2017) in place of the cross-entropy. Easy pixels count less, and
  tumour edges and small tumours more.

```bash
python -m src.train --arch unet_r50 --in-slices 3 --lr 1e-4 --group r50 --loss dice_ce_slice_batch
python -m src.train --arch unet_r50 --in-slices 3 --lr 1e-4 --group r50 --loss tversky_ce --tversky-alpha 0.7 --tversky-beta 0.3
python -m src.lesions --group nifti/r50
```

**k-fold.** With about 20 patients in one test set, one patient can move the
mean tumour Dice by 0.03, so small gaps between models are noise. `--folds 5
--fold i` splits the 131 patients into five folds by patient and tests fold `i`
(26-27 patients); validation is 15% of the patients from the other folds and
the rest (~85) train. Five runs test every patient once. `--folds 0`, the
default, is the fixed 70/15/15 split every earlier run used.

```bash
for f in 0 1 2 3 4; do python -m src.train --arch unet_r50 --in-slices 3 --group kfold --folds 5 --fold $f; done
python -m src.utils.kfold --group nifti/kfold         # per fold, over all patients, model vs model
```

`kfold` groups the runs by model, gives the score over all 131 patients and
between folds, and compares two models patient by patient (mean difference and
its standard error), writing `results/nifti/kfold/<group>.txt`.

**Grad-CAM.** `gradcam` explains the tumour class (Seg-Grad-CAM): for the slice
with the most tumour of each test patient of the run (its own fold for a k-fold
run), the gradient of the tumour score over the predicted tumour, or over the
true one when none was predicted, weights one layer's feature maps into a heat
map. Three depths by default (deep encoder, bottleneck, decoder at 1/8);
`--layers` picks others. It writes a figure and a table with the share of the
heat on the tumour and the liver against their share of the slice, in
`results/nifti/gradcam/`. `--cpu` leaves the GPU to a training run.

**Overview.** `python -m src.utils.results` reads every run and writes
`results/nifti/README.md`: the fixed-split table (with a paired test against
the best run), the k-fold tables (per fold, paired, by tumour size), the
Grad-CAM table and the models, plus the figures in `summary/` and the numbers
as csv. In every figure blue is a ResNet-50 encoder and orange a model trained
from scratch; filled = test, hollow = validation. `compare` draws the same
figures for one group (`comparisons/<group>.png`, `_curves.png`, `_loss.png`).

## Future work

- **Tumour Dice, the main goal.** On the internship PNGs the tumour was the weak
  class: Dice 0.73 pooled over all pixels but only about 0.4 averaged per
  patient, recall 0.66. Most lesions are under 1 mL, and those are the ones
  missed.
- **More models,** which ones to be decided with the supervisor. A new
  architecture goes into `ARCHES` in `src/model.py`.
- **The 3D viewer:** improve the interactive viewer.

## Internship (PNG export)

The internship trained both models on a 2D PNG export of LiTS (8-bit,
256x256, each slice stretched by its own min and max). Data in
`data/internship_png/`, models in `runs/internship_png/`, results in
`results/internship_png/`, report in `report/internship/`.

| Model | Parameters | fg Dice | Liver Dice | Tumour Dice | Train time |
|---|---:|---:|---:|---:|---:|
| U-Net | 7,762,531 | 0.8222 | 0.9101 | 0.7343 | 93 min |
| Attention U-Net | 7,894,783 | 0.8247 | 0.9172 | 0.7322 | 112 min |

40 epochs each on an RTX 2070, same split and seed. The difference is smaller
than the variation between two runs of the same model (0.003-0.005 fg Dice).
Tumour recall was the weak point: 0.664, and 154 of 582 test slices with a
lesion scored Dice 0.

These models learnt PNG-style images. On the NIfTI test patients converted the
same way they score as on the PNGs (fg Dice 0.824 / 0.824), on HU input about 0,
so NIfTI models are trained from scratch:

```bash
python -m src.utils.old_models_on_nifti     # -> results/nifti/baseline/old_models_on_nifti.txt
```

To use the internship tools on them, pass the group and `--png` where needed.
They need the PNG export in `data/internship_png/` (and `old_models_on_nifti` a
256 px NIfTI cache, `python -m src.nifti --resolution half`):

```bash
kaggle datasets download -d andrewmvd/lits-png -p data/internship_png --unzip   # 3.4 GB
python -m src.utils.selftest unet --png
python -m src.train --arch unet --data-format png --group ablation   # -> runs/internship_png/ablation/
python -m src.utils.viewer --group internship_png/ablation_2070 --volume 16
python -m src.utils.dataset_report                                  # -> results/internship_png/
```

## Notes

Model weights and data are gitignored. Each run's `history.json` and
`metrics_test.json` keep the exact config and results.

Do **not** mark `src/` as a Sources Root in an IDE: it puts `src` on
`sys.path`, which exposes `src/utils` as top-level `utils` and collides with
`torch.utils`.
