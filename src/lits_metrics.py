"""The LiTS challenge's own scores, ported from its scoring code.

The LiTS paper (Bilic et al., Medical Image Analysis 84 (2023) 102680, section
3.3, footnote 4) gives https://github.com/PatrickChrist/lits-challenge-scoring
as "the evaluation codes for all metrics": program/evaluate.py with
helpers/calc_metric.py and helpers/surface.py, last changed in 2017 (numpy
1.12, nibabel 2, medpy 0.2.2). That code is not run here. This is a port of
it, read line by line on 2026-12-19, so that our runs report what the
challenge reports:

  tumour Dice per case   Dice of each scan, then the mean; a scan with no true
                         and no predicted tumour scores 1 (= our per patient)
  tumour Dice global     the voxels of all scans pooled (= our pooled)
  liver Dice             liver = liver + tumour (label >= 1); 0 for a scan whose
                         prediction has no liver label
  detection              lesions = 3D connected pieces (6-connectivity), matched
                         as below; a match is a detection when its IoU is over
                         0.5 (main), or over 0 (any overlap). Counted over all
                         scans together:
                           precision = TP / (TP + FP), recall = TP / (TP + FN)
  lesion segmentation    each detected lesion (IoU > 0.5): Dice, VOE, RVD and
                         the surface distances ASSD, RMSD, MSD in mm; then the
                         mean over all detected lesions of all scans
  liver segmentation     the same metrics on the liver, mean over scans
  tumour burden          tumour / (liver + tumour) voxels; error = true minus
                         predicted; RMSE and largest error over scans

Matching (the paper's Appendix C; calc_metric.detect_lesions):
  1. each true piece goes to the predicted piece that overlaps it most; true
     pieces that go to the same predicted piece become one (merge errors)
  2. each predicted piece that touches a true one goes to the (merged) true
     piece it overlaps most; predicted pieces going to the same one become one
     (split errors)
  3. each pair is a detection if its IoU is over the threshold
  TP = detections, FP = predicted pieces - TP, FN = true pieces - TP. A lesion
  split in two thus counts once found and once false; two lesions merged by one
  prediction count once found and once missed.

Where the published code cannot do what it means, it is fixed here. Results
differ only when pieces are merged or split:
  - step 3's IoU there compares the merged prediction, looked up by its
    PREDICTED label number, against a mask that holds TRUE label numbers. The
    union then comes out as roughly the true lesion alone, and depends on how
    the pieces happen to be numbered. Here it is the IoU of the paper (eq. 6).
  - a pair that fails the threshold takes the number of true pieces merged into
    it off a count of pairs, which can go below zero. Here it is one pair.
  - on a scan without true tumour, detect_lesions returns five values where
    evaluate.py unpacks three. Here such a scan has TP = FN = 0.
Kept as the code does them:
  - surfaces as medpy's Surface: the voxels removed by one erosion with the
    18-neighbourhood, nearest-neighbour distances in mm with a k-d tree;
  - RVD the way the code calls medpy, ravd(true, predicted) =
    (|true| - |pred|) / |pred|. That is the opposite sign of the paper's
    formula (5): positive = predicted too small.
Changed in the summary: the code's "max" tumour burden error is the largest
SIGNED error; here it is the largest absolute one. Scans whose prediction has
no liver label get the code's dummy values (Dice 0, distances 9001); here they
are left out of the means and counted instead.

From the paper, not the code (Table 7): F1 by lesion size, small < 10 mm,
medium 10-20 mm, large > 20 mm in diameter. The paper does not say how the
diameter is measured. Here it is the diameter of a sphere of the lesion's
volume (10 mm = 0.52 mL, 20 mm = 4.19 mL). Each piece counts with its own size:
  recall    = true pieces of that size inside a detected pair / true pieces of that size
  precision = predicted pieces of that size inside a detected pair / predicted pieces of that size

What still differs from the challenge: it scores whole scans at their native
resolution. We score the slices that contain liver in the reference, at the
training resolution (512 px, native for nearly every scan).

Written by train.py and reeval into metrics_test.json, under scores -> raw /
cleaned -> lits. To compare runs (the folds of a k-fold model pooled):

    python -m src.lits_metrics --group nifti/kfold --split test_tta
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

S18 = ndimage.generate_binary_structure(3, 2)      # medpy Surface's 18-neighbourhood
THRESHOLDS = {"0.5": 0.5, "0": 0.0}
SIZES = [("small", 0.0, 10.0), ("medium", 10.0, 20.0), ("large", 20.0, float("inf"))]
SEG = ["dice", "voe", "rvd", "assd", "rmsd", "msd"]


def voxel_spacing(entry, image_size):
    """(z, y, x) voxel size in mm of a cached slice stack: the scan's spacing,
    with the in-plane size scaled from the native grid to the training size
    (see lesions.voxel_ml)"""
    sx, sy, sz = entry["spacing"]
    nx, ny = entry["shape"][:2]
    return (float(sz), float(sy * ny / image_size), float(sx * nx / image_size))


# ------------------------------------------------------------------ one pair of masks

def surface_distances(a, b, spacing):
    """medpy Surface between two non-empty boolean masks of the same shape:
    (ASSD, RMSD, MSD) in mm. Surface = the voxels one 18-neighbourhood erosion
    removes; distances = from each surface voxel to the nearest of the other."""
    box = ndimage.find_objects((a | b).astype(np.uint8))[0]
    a, b = a[box], b[box]
    sp = np.asarray(spacing, float)
    pa = np.argwhere(a & ~ndimage.binary_erosion(a, S18)) * sp
    pb = np.argwhere(b & ~ndimage.binary_erosion(b, S18)) * sp
    dab = cKDTree(pb).query(pa)[0]
    dba = cKDTree(pa).query(pb)[0]
    n = len(dab) + len(dba)
    return (float((dab.sum() + dba.sum()) / n),
            float(np.sqrt((np.square(dab).sum() + np.square(dba).sum()) / n)),
            float(max(dab.max(), dba.max())))


def segmentation_scores(pred, true, spacing):
    """calc_metric.compute_segmentation_scores for one object: both masks non-empty"""
    sp, st = np.count_nonzero(pred), np.count_nonzero(true)
    dice = 2 * np.count_nonzero(pred & true) / (sp + st)
    assd, rmsd, msd = surface_distances(pred, true, spacing)
    return {"dice": float(dice), "voe": float(1 - dice / (2 - dice)), "rvd": float((st - sp) / sp),
            "assd": assd, "rmsd": rmsd, "msd": msd}


# ------------------------------------------------------------------ lesion matching

def match(tc, n_true, pc, n_pred):
    """steps 1-2 of the matching. tc, pc: labelled true / predicted pieces
    (0 = none). -> [(true indices, predicted indices, overlap)], indices from 0"""
    both = (tc > 0) & (pc > 0)
    if not both.any():
        return []
    m = np.bincount(pc[both].astype(np.int64) * (n_true + 1) + tc[both],
                    minlength=(n_pred + 1) * (n_true + 1)).reshape(n_pred + 1, n_true + 1)[1:, 1:]
    # 1. a touched true piece goes to the predicted piece overlapping it most
    #    (the first one on a tie, like np.argmax in the scoring code)
    groups = {}
    for j in np.flatnonzero(m.sum(0)):
        groups.setdefault(int(m[:, j].argmax()), []).append(int(j))
    cols = sorted(groups.values(), key=min)
    g = np.stack([m[:, c].sum(1) for c in cols], 1)          # (predicted, merged true)
    # 2. a touching predicted piece goes to the merged true piece it overlaps most
    pairs = {}
    for i in np.flatnonzero(m.sum(1)):
        k = int(g[i].argmax())
        pairs.setdefault(k, []).append(int(i))
    return [(cols[k], ps, int(g[ps, k].sum())) for k, ps in sorted(pairs.items())]


def size_class(ml):
    d = (6 * ml * 1000 / np.pi) ** (1 / 3)                    # sphere of that volume, mm
    return next(n for n, lo, hi in SIZES if lo <= d < hi)


def detection(t, p, spacing):
    """one scan's lesions. t, p: true / predicted tumour masks."""
    out = {"det": {k: [0, 0, 0] for k in THRESHOLDS},
           "by_size": {n: [0, 0, 0, 0] for n, _, _ in SIZES}, "lesion_scores": []}
    if not (t.any() or p.any()):
        return out
    box = ndimage.find_objects((t | p).astype(np.uint8))[0]
    tc, nt = ndimage.label(t[box], output=np.int32)
    pc, npr = ndimage.label(p[box], output=np.int32)
    tsize = np.bincount(tc.ravel(), minlength=nt + 1)[1:]
    psize = np.bincount(pc.ravel(), minlength=npr + 1)[1:]
    pairs = match(tc, nt, pc, npr)
    iou = [inter / (tsize[ts].sum() + psize[ps].sum() - inter) for ts, ps, inter in pairs]
    for key, thr in THRESHOLDS.items():
        tp = sum(x > thr for x in iou)
        out["det"][key] = [int(tp), int(npr - tp), int(nt - tp)]

    # by size (IoU > 0.5): each piece with its own size
    ml = float(np.prod(spacing)) / 1000
    found_t, found_p = np.zeros(nt, bool), np.zeros(npr, bool)
    tslices, pslices = ndimage.find_objects(tc), ndimage.find_objects(pc)
    for (ts, ps, inter), x in zip(pairs, iou):
        if x <= 0.5:
            continue
        found_t[ts], found_p[ps] = True, True
        # the detected lesion's own scores, on the box holding both
        objs = [tslices[i] for i in ts] + [pslices[i] for i in ps]
        sl = tuple(slice(min(o[d].start for o in objs), max(o[d].stop for o in objs)) for d in range(3))
        r = np.isin(tc[sl], np.asarray(ts) + 1)
        q = np.isin(pc[sl], np.asarray(ps) + 1)
        s = segmentation_scores(q, r, spacing)
        out["lesion_scores"].append([round(s[k], 5) for k in SEG])
    for j in range(nt):
        c = out["by_size"][size_class(tsize[j] * ml)]
        c[0] += int(found_t[j])
        c[1] += 1
    for i in range(npr):
        c = out["by_size"][size_class(psize[i] * ml)]
        c[2] += int(found_p[i])
        c[3] += 1
    return out


# ------------------------------------------------------------------ one scan

def scan_scores(gt, pr, spacing, tumour=2):
    """everything evaluate.py records for one scan. gt, pr: (z, y, x) labels
    0 background / 1 liver / 2 tumour; spacing: (z, y, x) mm"""
    t, p = gt == tumour, pr == tumour
    lt, lp = gt >= 1, pr >= 1
    has_liver = bool((pr == 1).any())
    i, s = int(np.count_nonzero(t & p)), int(np.count_nonzero(t) + np.count_nonzero(p))
    out = {"tumour_dice": 1.0 if s == 0 else 2 * i / s, "tumour_is": [i, s]}
    if has_liver:
        li, ls = int(np.count_nonzero(lt & lp)), int(np.count_nonzero(lt) + np.count_nonzero(lp))
        out.update(liver_dice=2 * li / ls, liver_is=[li, ls],
                   liver={k: round(v, 5) for k, v in segmentation_scores(lp, lt, spacing).items()})
    else:
        out.update(liver_dice=0.0, liver_is=[0, int(np.count_nonzero(lt))], liver=None)
    out.update(detection(t, p, spacing))
    burden = lambda tum, liv: np.count_nonzero(tum) / max(np.count_nonzero(liv), 1)
    out["burden_error"] = float(burden(t, lt) - burden(p, lp)) if has_liver else None
    return out


# ------------------------------------------------------------------ all scans

def _f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def summarise(per_scan):
    """{key: scan_scores(...)} -> the challenge's dataset scores (+ per_patient)"""
    v = list(per_scan.values())
    out = {"scans": len(v)}
    for key in THRESHOLDS:
        tp, fp, fn = np.sum([s["det"][key] for s in v], 0) if v else (0, 0, 0)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[f"det_{key}"] = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": float(prec),
                             "recall": float(rec), "f1": float(_f1(prec, rec))}
    by = {n: np.sum([s["by_size"][n] for s in v], 0) if v else np.zeros(4) for n, _, _ in SIZES}
    out["by_size"] = {}
    for n, (found, n_true, right, n_pred) in by.items():
        p_, r_ = (right / n_pred if n_pred else 0.0), (found / n_true if n_true else 0.0)
        out["by_size"][n] = {"true": int(n_true), "found": int(found), "predicted": int(n_pred),
                             "correct": int(right), "precision": float(p_), "recall": float(r_),
                             "f1": float(_f1(p_, r_)) if n_true or n_pred else None}
    les = np.array([x for s in v for x in s["lesion_scores"]], float).reshape(-1, len(SEG))
    out["lesion"] = {k: (float(les[:, i].mean()) if len(les) else None) for i, k in enumerate(SEG)}
    out["detected_lesions"] = len(les)
    liv = [s["liver"] for s in v if s["liver"]]
    out["liver"] = {k: (float(np.mean([x[k] for x in liv])) if liv else None) for k in SEG}
    out["no_liver_scans"] = len(v) - len(liv)
    out["tumour_dice_per_case"] = float(np.mean([s["tumour_dice"] for s in v])) if v else None
    out["liver_dice_per_case"] = float(np.mean([s["liver_dice"] for s in v])) if v else None
    for name in ("tumour", "liver"):
        i, s = np.sum([x[f"{name}_is"] for x in v], 0) if v else (0, 0)
        out[f"{name}_dice_global"] = float(2 * i / s) if s else None
    b = np.array([s["burden_error"] for s in v if s["burden_error"] is not None], float)
    out["burden_rmse"] = float(np.sqrt(np.mean(b ** 2))) if len(b) else None
    out["burden_max"] = float(np.abs(b).max()) if len(b) else None
    out["per_patient"] = per_scan
    return out


def fmt(x, nd=3):
    return "    -" if x is None else f"{x:.{nd}f}"


def print_lits(s, title="LiTS challenge scores"):
    d, a = s["det_0.5"], s["det_0"]
    print(f"\n{title}  ({s['scans']} scans)")
    print(f"  tumour Dice per case {fmt(s['tumour_dice_per_case'])}   global {fmt(s['tumour_dice_global'])}"
          f"   liver (liver + tumour) per case {fmt(s['liver_dice_per_case'])}   global "
          f"{fmt(s['liver_dice_global'])}")
    print(f"  detection, IoU > 0.5: precision {fmt(d['precision'])}  recall {fmt(d['recall'])}  F1 "
          f"{fmt(d['f1'])}   (TP {d['tp']}, FP {d['fp']}, FN {d['fn']})")
    print(f"  detection, any overlap: precision {fmt(a['precision'])}  recall {fmt(a['recall'])}")
    print("  F1 by size: " + "   ".join(f"{n} {fmt(b['f1'])} ({b['found']}/{b['true']} found, "
                                         f"{b['correct']}/{b['predicted']} predicted right)"
                                         for n, b in s["by_size"].items()))
    L, V = s["lesion"], s["liver"]
    print(f"  {s['detected_lesions']} detected lesions: Dice {fmt(L['dice'])}  VOE {fmt(L['voe'])}  "
          f"RVD {fmt(L['rvd'])}  ASSD {fmt(L['assd'], 2)} mm  RMSD {fmt(L['rmsd'], 2)}  MSD {fmt(L['msd'], 2)}")
    print(f"  liver: VOE {fmt(V['voe'])}  RVD {fmt(V['rvd'])}  ASSD {fmt(V['assd'], 2)} mm  MSD "
          f"{fmt(V['msd'], 2)} mm" + (f"   ({s['no_liver_scans']} scans without predicted liver left out)"
                                      if s["no_liver_scans"] else ""))
    print(f"  tumour burden error: RMSE {fmt(s['burden_rmse'])}  max {fmt(s['burden_max'])}")


# ------------------------------------------------------------------ comparing runs

def main():
    from src.lesions import _runs
    from src.utils import plotstyle as ps
    p = argparse.ArgumentParser(description="the LiTS challenge's scores, run by run")
    p.add_argument("runs", nargs="*", help="run folders")
    p.add_argument("--group", default=None, help="every run under runs/<group>, e.g. nifti/kfold")
    p.add_argument("--raw", action="store_true", help="before the 3D clean-up (default: after)")
    p.add_argument("--split", default="test", help="test (default), or test_tta (reeval --tta)")
    a = p.parse_args()

    which = "raw" if a.raw else "cleaned"
    models, missing = {}, []
    for d in _runs(a.runs, a.group, a.split):
        m, h = d / f"metrics_{a.split}.json", d / "history.json"
        if not (m.exists() and h.exists()):
            continue
        s = json.loads(m.read_text()).get("scores", {}).get(which, {}).get("lits")
        if not s:
            missing.append(d.name)
            continue
        H = json.loads(h.read_text())
        cfg = H.get("config", {})
        label = ps.run_label(cfg, H.get("select_metric"))
        if cfg.get("folds"):
            label += f", {cfg['folds']}-fold"
        models.setdefault(label, {}).update(s["per_patient"])
    if not models:
        raise SystemExit("no run with LiTS scores yet - rescore with "
                         "python -m src.utils.reeval --ckpt <run>/best_model.pt")
    for label, pp in models.items():
        print_lits(summarise(pp), title=label)
    if missing:
        print(f"\nno LiTS scores yet (rescore with reeval): {', '.join(missing)}")


if __name__ == "__main__":
    main()
