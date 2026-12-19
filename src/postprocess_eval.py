"""Try tumour post-processing on saved predictions: CPU only, no model needed.

    python -m src.utils.reeval --ckpt <run>/best_model.pt --tta --save-pred   # once, on the GPU
    python -m src.postprocess_eval runs/nifti/kfold/unet_r50_2.5d_liver-crop_lr1e-4_fold{0,1,2,3,4} \\
        --split test_tta --workers 8

reeval --save-pred keeps each patient's truth, raw prediction and tumour
probability (pred_volumes_test[_tta]/ and pred_volumes_val[_tta]/ in the run
folder). Here every variant below runs after the usual 3D clean-up, on every
validation and test patient, and is scored with tumour Dice per patient, our
lesion counts (src/lesions.py) and the LiTS detection scores
(src/lits_metrics.py).

Fair choice: in each family, the setting with the best tumour Dice per patient
on the VALIDATION patients is the chosen one (marked *), if it beats doing
nothing extra on validation. Only that one is the result; the other rows show
the trade-off. Validation patients are those the
fold's training picked its best epoch on, which is fine for this. For a
liver-crop run, their slices are cropped with the TRUE liver box (the
validation data of stage 2), not stage 1's: slightly kinder than test, where
the box comes from stage 1.

Writes results/nifti/postprocess/<run>.md / .csv / .json.
"""

import argparse
import csv
import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src import postprocess as P
from src import lesions as L
from src import lits_metrics as LM

# (family, name, step); step(pred_cleaned, prob, spacing) -> labels
VARIANTS = [("none", "3D clean-up only (as reported)", lambda p, q, s: p)]
VARIANTS += [("probability threshold", f"tumour where probability >= {t:g}",
              partial(lambda p, q, s, t: P.tumour_threshold(p, q, t), t=t)) for t in (0.3, 0.4, 0.5, 0.6, 0.7)]
VARIANTS += [("unsure pieces", f"pieces with top probability < {c:g} removed",
              partial(lambda p, q, s, c: P.remove_unsure(p, q, c), c=c)) for c in (0.6, 0.7, 0.8, 0.9)]
VARIANTS += [("small pieces", f"pieces < {m:g} mL removed",
              partial(lambda p, q, s, m: P.remove_small(p, s, m), m=m)) for m in (0.01, 0.02, 0.05, 0.1, 0.2)]
VARIANTS += [("thin pieces", f"pieces on fewer than {k} slices removed",
              partial(lambda p, q, s, k: P.min_slices(p, k), k=k)) for k in (2, 3)]
VARIANTS += [("Nicoara: opening", f"per-slice opening x{i}" + (" (as Nicoara)" if i == 2 else ""),
              partial(lambda p, q, s, i: P.slice_opening(p, i), i=i)) for i in (1, 2)]
VARIANTS += [("Nicoara: isolated slices", f"tumour slices with none within {g} removed"
              + (" (as Nicoara)" if g == 2 else ""),
              partial(lambda p, q, s, g: P.remove_isolated_slices(p, g), g=g)) for g in (1, 2)]
VARIANTS += [("Nicoara: gap filling", "1-slice gaps filled (as Nicoara)", lambda p, q, s: P.fill_slice_gaps(p))]
VARIANTS += [("Nicoara: all three", "opening x2, isolated slices, gap filling, in her order",
              lambda p, q, s: P.fill_slice_gaps(P.remove_isolated_slices(P.slice_opening(p, 2), 2)))]
VARIANTS += [("hole filling", "holes inside tumour filled", lambda p, q, s: P.fill_tumour_holes(p))]


def score_patient(job):
    """one saved patient -> every variant's scores"""
    split, fold, path = job
    d = np.load(path)
    gt, prob, sp = d["gt"], d["tumour_prob"], tuple(float(x) for x in d["spacing"])
    base = P.clean_volume(d["pred"])
    vox_ml = float(np.prod(sp)) / 1000
    out = {}
    for fam, name, step in VARIANTS:
        pr = step(base, prob, sp)
        t, p = gt == 2, pr == 2
        i, s = int(np.count_nonzero(t & p)), int(np.count_nonzero(t) + np.count_nonzero(p))
        det = LM.detection(t, p, sp)
        out[name] = {"dice": 1.0 if s == 0 else 2 * i / s, "is": [i, s],
                     "lesions": L.lesion_records(gt, pr, vox_ml), "det": det["det"], "by_size": det["by_size"]}
    return split, fold, Path(path).stem, out


def pooled(records):
    """[one patient's scores for one variant] -> the summary row"""
    dice = np.array([r["dice"] for r in records])
    les = L.summarise({i: r["lesions"] for i, r in enumerate(records)})
    lits = LM.summarise({i: {**r, "tumour_dice": r["dice"], "tumour_is": r["is"], "liver_dice": 0.0,
                             "liver_is": [0, 0], "liver": None, "lesion_scores": [], "burden_error": None}
                         for i, r in enumerate(records)})
    b = les["bins"]
    return {"patients": len(records), "dice_pt": float(dice.mean()), "dice_median": float(np.median(dice)),
            "found": b["all"]["found"], "lesions": b["all"]["lesions"], "found_50": b["all"]["found_50"],
            "small_found": b["< 0.1 mL"]["found"], "small": b["< 0.1 mL"]["lesions"],
            "false_pieces": les["false_pieces"], "no_tumour_clean": les["no_tumour_patients"] - les["no_tumour_with_false"],
            "no_tumour": les["no_tumour_patients"], "precision": lits["det_0.5"]["precision"],
            "recall": lits["det_0.5"]["recall"], "f1": lits["det_0.5"]["f1"],
            **{f"f1_{n}": lits["by_size"][n]["f1"] for n in ("small", "medium", "large")}}


def paired(a, b):
    """per patient a - b: mean, std error, better / worse"""
    d = np.array(a) - np.array(b)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0, \
        int((d > 1e-6).sum()), int((d < -1e-6).sum())


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def main():
    from src.config import results_dir
    p = argparse.ArgumentParser(description="tumour post-processing on saved predictions")
    p.add_argument("runs", nargs="+", help="run folders (e.g. the 5 folds of one model)")
    p.add_argument("--split", default="test_tta", help="test or test_tta (validation follows: val / val_tta)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default=None, help="output name (default: from the first run)")
    a = p.parse_args()

    val_split = "val" + ("_tta" if a.split.endswith("_tta") else "")
    jobs = []
    for fold, run in enumerate(a.runs):
        for split, sub in (("test", a.split), ("val", val_split)):
            files = sorted((Path(run) / f"pred_volumes_{sub}").glob("*.npz"))
            if not files:
                raise SystemExit(f"no saved predictions in {Path(run) / f'pred_volumes_{sub}'} - run "
                                 f"python -m src.utils.reeval --ckpt {run}/best_model.pt "
                                 f"{'--tta ' if sub.endswith('_tta') else ''}--save-pred")
            jobs += [(split, fold, str(f)) for f in files]
    print(f"[post] {len(jobs)} saved patients ({sum(j[0] == 'test' for j in jobs)} test, "
          f"{sum(j[0] == 'val' for j in jobs)} validation), {len(VARIANTS)} variants each, "
          f"{a.workers} workers")
    with Pool(a.workers) as pool:
        res = []
        for n, r in enumerate(pool.imap_unordered(score_patient, jobs), 1):
            res.append(r)
            if n % 20 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}", flush=True)

    rows, per_patient = [], {}
    for fam, name, _ in VARIANTS:
        row = {"family": fam, "variant": name}
        for split in ("val", "test"):
            recs = sorted(((f, k, s[name]) for sp, f, k, s in res if sp == split), key=lambda x: (x[0], x[1]))
            row[split] = pooled([r for _, _, r in recs])
            per_patient.setdefault(split, {})[name] = {f"{f}/{k}": r["dice"] for f, k, r in recs}
        rows.append(row)
    base = VARIANTS[0][1]
    for row in rows:
        b, v = per_patient["test"][base], per_patient["test"][row["variant"]]
        row["paired"] = paired([v[k] for k in sorted(b)], [b[k] for k in sorted(b)])
    # the chosen setting of each family: best validation tumour Dice per patient,
    # and only if that beats doing nothing extra on validation
    none_val = rows[0]["val"]["dice_pt"]
    for fam in dict.fromkeys(r["family"] for r in rows[1:]):
        best = max((r for r in rows if r["family"] == fam), key=lambda r: r["val"]["dice_pt"])
        if best["val"]["dice_pt"] > none_val:
            best["chosen"] = True

    name = a.name or Path(a.runs[0]).name.rsplit("_fold", 1)[0] + ("_flips" if a.split.endswith("_tta") else "")
    out = results_dir("nifti", "postprocess")
    head = ["Family", "Variant", "Val tumour Dice / patient", "Test tumour Dice / patient", "Test minus as reported",
            "Better / worse", "Lesions found", "Half found", "< 0.1 mL found", "False pieces",
            "Tumour-free kept clean", "Detection precision", "Detection recall", "F1 < 10 mm", "F1 10-20 mm",
            "F1 > 20 mm"]
    table = []
    for r in rows:
        t, (dm, se, bt, wr) = r["test"], r["paired"]
        table.append([r["family"], r["variant"] + (" *" if r.get("chosen") else ""), f3(r["val"]["dice_pt"]),
                      f3(t["dice_pt"]), f"{dm:+.3f} ± {se:.3f}", f"{bt} / {wr}",
                      f"{t['found']} of {t['lesions']}", t["found_50"], f"{t['small_found']} of {t['small']}",
                      t["false_pieces"], f"{t['no_tumour_clean']} of {t['no_tumour']}", f3(t["precision"]),
                      f3(t["recall"]), f3(t["f1_small"]), f3(t["f1_medium"]), f3(t["f1_large"])])
    from src.utils.tables import md_table
    nt, nv = rows[0]["test"]["patients"], rows[0]["val"]["patients"]
    md = [f"# Tumour post-processing: {name}", "",
          f"Saved predictions of {len(a.runs)} run(s) ({a.split}): {nt} test patients, {nv} validation "
          "patients (a patient can be in the validation set of more than one fold). Every variant runs after the "
          "usual 3D clean-up. * = the setting of its family with the best validation tumour Dice per patient, "
          "where that beats the first row on validation: the fair results. A family without * did not help on "
          "validation. The other rows show the trade-off and were not chosen on test.", "",
          md_table(head, table), "",
          "Test minus as reported = paired difference in tumour Dice per patient against the first row, "
          "± std error, on the test patients. Lesion columns as in the comparison tables (src/lesions.py); "
          "detection precision / recall / F1 as the LiTS challenge scores them (src/lits_metrics.py, IoU > 0.5).",
          ""]
    (out / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(table)
    (out / f"{name}.json").write_text(json.dumps({"runs": a.runs, "split": a.split, "rows": rows,
                                                  "per_patient_dice": per_patient}, indent=1))
    print("\n".join(md))
    print(f"[saved] {out / name}.md / .csv / .json")


if __name__ == "__main__":
    main()
