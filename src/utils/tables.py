"""Comparison tables for the thesis: our models, and published LiTS results.

    python -m src.utils.tables

Writes results/nifti/tables/, each table as Markdown (.md) and CSV (.csv):

  dataset        where the data comes from, how it was prepared and split
  fixed_split    every model on the fixed split - the same 20 test patients
  kfold          the 5-fold models over all 131 patients, with paired differences
  published      published LiTS numbers, kept apart from ours (context only)

All our scores are read from the run folders (metrics_test.json, and
metrics_test_tta.json for test-time flips), so re-running this after a new run
updates every table. Nothing in runs/ is changed. The published numbers are
typed in below from the papers, with their sources (checked 2026-11-26, see
reports/LiTS test set and benchmarks.md).
"""

import csv
import json
from pathlib import Path

import numpy as np

from src.config import RUNS_DIR, results_dir

GROUPS = ["ablation", "baseline", "r50"]          # fixed-split runs; kfold is separate
NA = "-"
SMALL = "< 0.1 mL"


def iou(d):
    """IoU from Dice for the same set of voxels: J = D / (2 - D)"""
    d = np.asarray(d, float)
    return d / (2 - d)


# ------------------------------------------------------------------ reading runs

def load_json(p):
    return json.loads(Path(p).read_text())


def label(cfg, select_metric="tumor_case"):
    from src.utils.plotstyle import run_label
    return run_label(cfg, select_metric)


def input_kind(cfg):
    s = {1: "2D", 3: "2.5D (3 slices)"}.get(cfg.get("in_slices", 1), f"{cfg.get('in_slices')} slices")
    if cfg.get("crop_liver"):
        s += ", liver crop" + (f" {cfg['crop_size']} px" if cfg.get("crop_size") else "")
    return s


def scores_row(cleaned_list, histories, tta=False):
    """one table row from one run (lists of length 1) or all folds of a model.
    Per-patient scores pool the patients of every fold; global ones are the
    mean of the folds' own global scores (each fold pools its own voxels)."""
    from src.lesions import summarise
    from src import lits_metrics as LM
    pp, les, lits = {}, {}, {}
    for c in cleaned_list:
        pp.update(c["per_patient"])
        if "lesions" in c and les is not None:
            les.update(c["lesions"]["per_patient"])
        else:
            les = None
        if "lits" in c and lits is not None:
            lits.update(c["lits"]["per_patient"])
        else:
            lits = None
    tum = np.array([v["tumor"] for v in pp.values()])
    liv = np.array([v["liver"] for v in pp.values()])
    g = lambda k: float(np.mean([c["pooled"][k] for c in cleaned_list]))
    row = {
        "patients": len(pp),
        "tumour_dice_pt": tum.mean(), "tumour_dice_median": float(np.median(tum)),
        "tumour_iou_pt": iou(tum).mean(),
        "tumour_dice_global": g("tumor"), "tumour_iou_global": float(iou(g("tumor"))),
        "tumour_precision": g("tumor_precision"), "tumour_recall": g("tumor_recall"),
        "liver_dice_pt": liv.mean(), "liver_iou_pt": iou(liv).mean(),
        "liver_dice_global": g("liver"), "liver_iou_global": float(iou(g("liver"))),
        "params_m": float(np.mean([h["params"] for h in histories])) / 1e6,
        "min_per_epoch": float(np.mean([h["train_minutes"] / h["epochs_completed"] for h in histories])),
        "best_epoch": ", ".join(str(h["best_epoch"]) for h in histories),
    }
    if les:
        s = summarise(les)
        b = s["bins"]
        row.update(lesions=b["all"]["lesions"], found=b["all"]["found"], found_50=b["all"]["found_50"],
                   small=b[SMALL]["lesions"], small_found=b[SMALL]["found"], false_pieces=s["false_pieces"])
    if lits:
        # the challenge's scores over all patients together (folds pooled)
        row["lits"] = LM.summarise(lits)
    if len(cleaned_list) > 1:
        fm = [c["per_patient_mean"]["tumor"] for c in cleaned_list]
        row["between_folds"] = f"{np.mean(fm):.3f} ± {np.std(fm):.3f}"
    return row, {k: v["tumor"] for k, v in pp.items()}


def fixed_split_rows():
    from src.utils.results import SUPERSEDED
    rows = []
    for grp in GROUPS:
        for d in sorted((Path(RUNS_DIR) / "nifti" / grp).glob("*")):
            h, m = d / "history.json", d / "metrics_test.json"
            if not (h.exists() and m.exists()) or d.name in SUPERSEDED:
                continue
            H, M = load_json(h), load_json(m)
            if H["config"].get("folds") or "scores" not in M:
                continue
            for split in ("test", "test_tta"):
                f = d / f"metrics_{split}.json"
                if not f.exists():
                    continue
                r, _ = scores_row([load_json(f)["scores"]["cleaned"]], [H])
                r.update(model=label(H["config"], H.get("select_metric")) + (" + flips" if split == "test_tta" else ""),
                         input=input_kind(H["config"]), run=f"{grp}/{d.name}", flips=split == "test_tta",
                         from_scratch=not H["config"]["arch"].endswith("_r50"))
                rows.append(r)
    # from scratch first, then by tumour Dice per patient
    return sorted(rows, key=lambda r: (not r["from_scratch"], r["tumour_dice_pt"]))


def kfold_rows():
    from src.utils.kfold import load_folds
    gdir = Path(RUNS_DIR) / "nifti" / "kfold"
    rows, per_patient = [], {}
    for split in ("test", "test_tta"):
        for lab, model in load_folds(gdir, split).items():
            runs = [model["runs"][f] for f in sorted(model["runs"])]
            hist = [load_json(gdir / r["name"] / "history.json") for r in runs]
            r, pp = scores_row([x["scores"]["cleaned"] for x in runs], hist)
            name = label(hist[0]["config"], hist[0].get("select_metric")) + (" + flips" if split == "test_tta" else "")
            r.update(model=name, input=input_kind(hist[0]["config"]), folds=len(runs),
                     run=runs[0]["name"].rsplit("_fold", 1)[0])
            rows.append(r)
            per_patient[name] = pp
    rows.sort(key=lambda r: r["tumour_dice_pt"])
    return rows, per_patient


def paired_rows(per_patient):
    """tumour Dice per patient, model A minus model B, on the patients both tested"""
    names = list(per_patient)
    find = lambda test: next((n for n in names if test(n)), None)
    crop_flips = find(lambda n: n.endswith("liver crop + flips"))
    crop = find(lambda n: n.endswith("liver crop"))
    r50 = find(lambda n: "R50" in n and "crop" not in n and "flips" not in n)
    scratch = find(lambda n: n.startswith("U-Net 2D") and "flips" not in n)
    pairs = []
    for A, B in ((crop_flips, crop), (crop, r50), (r50, scratch)):
        if not (A and B):
            continue
        common = sorted(set(per_patient[A]) & set(per_patient[B]))
        d = np.array([per_patient[A][k] - per_patient[B][k] for k in common])
        se = d.std(ddof=1) / np.sqrt(len(d))
        z = abs(d.mean()) / se
        verdict = ("a clear difference (over 2 std errors)" if z > 2 else
                   "borderline (1.5 to 2 std errors)" if z > 1.5 else "within noise (under 1.5 std errors)")
        pairs.append(dict(a=A, b=B, patients=len(common), diff=d.mean(), se=se,
                          better=int((d > 0.01).sum()), worse=int((d < -0.01).sum()),
                          same=int((abs(d) <= 0.01).sum()), verdict=verdict))
    return pairs


# ------------------------------------------------------------------ the dataset

def dataset_facts():
    from src.config import Config, DATA_DIR
    from src.data import split_pairs
    idx_path = next((p for p in sorted(Path(DATA_DIR).glob("nifti_cache_*/index.json"))
                     if json.loads(p.read_text()).get("complete_train")), None)
    if idx_path is None:
        raise SystemExit("no slice cache found - build one with  python -m src.nifti")
    vols = {k: v for k, v in json.loads(idx_path.read_text())["volumes"].items() if v["split"] == "train"}
    ds = Path(Config().root_nifti_dir) / "dataset.json"
    n_test = json.loads(ds.read_text()).get("numTest", 70) if ds.exists() else 70
    sp = np.array([v["spacing"] for v in vols.values()])
    lesions = [ml for v in vols.values() for ml in v["lesions_ml"]]
    bins = [("< 0.1 mL", 0, 0.1), ("0.1-1 mL", 0.1, 1), ("1-10 mL", 1, 10), (">= 10 mL", 10, 1e9)]
    tum = np.array([v["tumor_ml"] for v in vols.values() if v["tumor_ml"] > 0])
    fg = sum(len(v["fg_slices_native"]) for v in vols.values())
    items = [(k, 0) for k in sorted(vols, key=lambda k: vols[k]["id"])]
    c = Config()
    (_, _, _), _, fixed = split_pairs(items, c.val_fraction, c.test_fraction, c.seed, True, lambda p: p[0])
    folds = [split_pairs(items, c.val_fraction, c.test_fraction, c.seed, True, lambda p: p[0], 5, f)[2]
             for f in range(5)]
    q = lambda a: f"{np.median(a):.2f} (range {a.min():.2f}-{a.max():.2f})"
    return [
        ("Source", "Medical Segmentation Decathlon, Task03_Liver (medicaldecathlon.com): the LiTS 2017 "
                   "challenge data in NIfTI format"),
        ("Scans used", f"{len(vols)} contrast-enhanced abdominal CT scans with reference labels "
                       f"(liver_0 ... liver_130); the {n_test} test scans have no public labels and are not used"),
        ("Labels", "0 background, 1 liver, 2 tumour (any liver lesion)"),
        ("Slices", f"{sum(v['n_slices'] for v in vols.values()):,} in total, {fg:,} containing liver or tumour"),
        ("In-plane voxel size (mm)", q(sp[:, 0])),
        ("Slice thickness (mm)", q(sp[:, 2])),
        ("Scans without tumour", f"{sum(v['tumor_ml'] == 0 for v in vols.values())}"),
        ("Tumour volume per scan with tumour (mL)", f"median {np.median(tum):.1f} (range {tum.min():.2f}-{tum.max():.0f})"),
        ("Lesions (3D, 6-connected)", f"{len(lesions):,}: " + ", ".join(
            f"{n} {sum(lo <= x < hi for x in lesions)}" for n, lo, hi in bins)),
        ("Pre-processing", f"HU clipped to [{c.hu_window[0]:g}, {c.hu_window[1]:g}] and scaled to 0-1, then to "
                           f"-1..1 (subtract 0.5, divide by 0.5); native {c.image_size}x{c.image_size} slices; only "
                           "slices containing liver or tumour; 2.5D input = the slice and its two neighbours"),
        ("Augmentation (training only)", "random left-right and top-bottom flips, rotations by 90°"),
        ("Fixed split (by patient)", f"{len(fixed[0])} train / {len(fixed[1])} validation / {len(fixed[2])} test, "
                                     f"seed {c.seed}"),
        ("5-fold cross-validation (by patient)", f"each patient tested once; per fold "
                                                  f"{min(len(f[2]) for f in folds)}-{max(len(f[2]) for f in folds)} test, "
                                                  f"{len(folds[0][1])} validation, "
                                                  f"{min(len(f[0]) for f in folds)}-{max(len(f[0]) for f in folds)} train"),
        ("Scoring", "after a 3D clean-up (largest liver piece kept, tumour outside it removed), on the slices "
                    "containing liver in the reference"),
    ]


# ------------------------------------------------------------------ published numbers

# Official LiTS test set (70 scans, hidden labels): CONTEXT ONLY, not comparable
# with cross-validation. Dice per case: tumour-free case = 1 if no tumour predicted.
PUBLISHED_TEST = [
    # method, year, tumour per case, tumour global, liver per case, source
    ("X. Han (ISBI 2017 winner), 2.5D residual U-Net, 2 stages", 2017, 0.674, None, None,
     "Bilic et al. 2023, Table 7"),
    ("J. Zou (MICCAI 2017 winner), cascaded U-Nets", 2017, 0.702, 0.794, 0.961, "Bilic et al. 2023; global from Li et al. 2018"),
    ("H-DenseUNet (Li et al., IEEE TMI)", 2018, 0.722, 0.824, 0.961, "arXiv 1709.07330"),
    ("3D AH-Net (Liu et al., MICCAI)", 2018, 0.634, 0.834, 0.963, "arXiv 1711.08580"),
    ("RA-UNet (Jin et al.)", 2018, 0.595, 0.795, 0.961, "arXiv 1811.01328"),
    ("nnU-Net, MSD 2018 (Isensee et al.)", 2018, 0.739, None, 0.962, "Bilic et al. 2023, Table 7"),
    ("E2Net (Tang et al., MICCAI)", 2020, 0.724, 0.829, 0.964, "arXiv 2007.09791"),
    ("nnU-Net (Isensee et al., Nature Methods)", 2021, 0.763, 0.858, 0.967,
     "arXiv 1904.08128; global from the CodaLab leaderboard"),
    ("Best leaderboard entry (DeepwiseAI, no paper)", 2021, 0.822, 0.878, 0.967, "CodaLab competition 17094"),
]

# 5-fold cross-validation on the 131 labelled scans: the comparable family.
PUBLISHED_CV = [
    # method, input, tumour per case, liver per case, empty-case rule, source
    ("nnU-Net 2D (Isensee et al. 2021, LiTS entry)", "2D", 0.560, 0.955,
     "left out of the mean (stricter)", "arXiv 1904.08128, Table F.28"),
    ("nnU-Net 3D full resolution (2021, LiTS entry)", "3D", 0.625, 0.958, "left out of the mean (stricter)",
     "arXiv 1904.08128, Table F.28"),
    ("nnU-Net best ensemble + post-processing (2021)", "3D", 0.654, 0.963, "left out of the mean (stricter)",
     "arXiv 1904.08128, Table F.28"),
    ("Alkhadrawi & Mahmoud 2026", "3D", 0.577, 0.947, "same as ours (1 if none predicted)", "arXiv 2609.33077"),
]

# Official test set, the challenge's other tumour scores (Bilic et al. 2023, Table 7):
# method, tumour Dice per case, ASD (mm), RVD, detection precision, recall (IoU > 0.5),
# F1 small (< 10 mm), medium (10-20 mm), large (> 20 mm)
PUBLISHED_DETECTION = [
    ("X. Han (ISBI 2017, 1st)", 0.674, 1.118, -0.103, 0.354, 0.458, 0.103, 0.450, 0.879),
    ("J. Zou (MICCAI 2017, 1st)", 0.702, 1.189, 5.921, 0.148, 0.479, 0.163, 0.446, 0.876),
    ("X. Li, H-DenseUNet (MICCAI 2017, 2nd)", 0.686, 1.073, 5.164, 0.426, 0.515, 0.150, 0.544, 0.907),
    ("F. Isensee, nnU-Net (MICCAI 2018, 1st)", 0.739, 0.903, -0.074, 0.502, 0.554, 0.239, 0.564, 0.915),
    ("D. Xu (MICCAI 2018, 2nd)", 0.721, 0.896, -0.002, 0.549, 0.503, 0.149, 0.475, 0.937),
]


# ------------------------------------------------------------------ writing

def f3(x):
    return NA if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def lesion_cells(r):
    if "found" not in r:
        return [NA, NA, NA, NA]
    return [f"{r['found']} ({100 * r['found'] / r['lesions']:.0f}%)", f"{r['found_50']}",
            f"{r['small_found']} of {r['small']}", f"{r['false_pieces']}"]


def is_number(c):
    s = str(c).replace("*", "").split(" ")[0].rstrip("%")
    try:
        float(s)
        return True
    except ValueError:
        return s == NA


def md_table(head, rows):
    # text columns left, number columns right
    right = [all(is_number(r[i]) for r in rows) for i in range(len(head))]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---:" if a else "---" for a in right) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def write(out, name, title, intro, head, rows, notes=(), parts=None):
    """parts: [(subtitle, column indices)] to split a wide table for reading;
    the CSV always has every column"""
    md = [f"# {title}", "", *intro, ""]
    for sub, cols in parts or [(None, range(len(head)))]:
        if sub:
            md += [f"## {sub}", ""]
        md += [md_table([head[i] for i in cols], [[r[i] for i in cols] for r in rows]), ""]
    if notes:
        md += ["Notes:", ""] + [f"- {n}" for n in notes] + [""]
    (out / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print(f"[saved] {out / name}.md / .csv")


METRIC_NOTES = [
    "Dice per patient = the LiTS 'Dice per case': Dice of each test patient, then the mean (median shown too). "
    "A patient without tumour scores 1 if no tumour is predicted, else 0.",
    "IoU per patient = IoU of each patient (IoU = Dice / (2 - Dice)), then the mean.",
    "Global = all test voxels pooled into one score (LiTS 'Dice global'); large tumours dominate it. "
    "Precision and recall are global, for tumour voxels.",
    "Liver = healthy liver (label 1) only, as in nnU-Net; LiTS scores liver and tumour together.",
    "All scores after the 3D clean-up, on the slices that contain liver in the reference.",
    "Lesions = 3D connected pieces of tumour (6-connectivity). Found = any overlap with the prediction; "
    "half found = at least 50% of its voxels; false pieces = predicted tumour pieces touching no true lesion.",
    "+ flips = test-time flips: each slice also predicted mirrored, the 4 predictions averaged (no retraining).",
    "LiTS challenge scores = as the challenge's own scoring code computes them (src/lits_metrics.py, ported from "
    "github.com/PatrickChrist/lits-challenge-scoring), over all test patients together: liver = liver + tumour; "
    "lesions matched 3D piece to 3D piece and detected when IoU > 0.5; lesion ASSD and RVD = mean over the detected "
    "lesions, RVD = (true - predicted) / predicted volume as the code computes it; F1 by lesion diameter (sphere of "
    "the same volume) as in the paper's Table 7; tumour burden = tumour share of liver + tumour, RMSE of true minus "
    "predicted. '-' = run not rescored since this was added.",
]

HEAD = ["Model", "Input", "Tumour Dice / patient", "median", "Tumour IoU / patient", "Tumour Dice global",
        "Tumour IoU global", "Tumour precision", "Tumour recall", "Liver Dice / patient", "Liver IoU / patient",
        "Liver Dice global", "Lesions found", "Half found", "< 0.1 mL found", "False pieces",
        "Params (M)", "Min / epoch"]
LITS_HEAD = ["Liver + tumour Dice / case", "Liver ASSD (mm)", "Lesion ASSD (mm)", "Lesion RVD",
             "Detection precision", "Detection recall", "F1 < 10 mm", "F1 10-20 mm", "F1 > 20 mm",
             "Tumour burden RMSE"]


def lits_cells(r):
    s = r.get("lits")
    if not s:
        return [NA] * len(LITS_HEAD)
    b = s["by_size"]
    return [f3(s["liver_dice_per_case"]), f3(s["liver"]["assd"]), f3(s["lesion"]["assd"]), f3(s["lesion"]["rvd"]),
            f3(s["det_0.5"]["precision"]), f3(s["det_0.5"]["recall"]),
            f3(b["small"]["f1"]), f3(b["medium"]["f1"]), f3(b["large"]["f1"]), f3(s["burden_rmse"])]


def cells(r):
    return [r["model"], r["input"], f3(r["tumour_dice_pt"]), f3(r["tumour_dice_median"]), f3(r["tumour_iou_pt"]),
            f3(r["tumour_dice_global"]), f3(r["tumour_iou_global"]), f3(r["tumour_precision"]),
            f3(r["tumour_recall"]), f3(r["liver_dice_pt"]), f3(r["liver_iou_pt"]), f3(r["liver_dice_global"]),
            *lesion_cells(r), f"{r['params_m']:.1f}", f"{r['min_per_epoch']:.1f}", *lits_cells(r)]


def main():
    out = results_dir("nifti", "tables")

    facts = dataset_facts()
    write(out, "dataset", "Dataset and preparation",
          ["How the data was obtained, prepared and split for every model in the other tables."],
          ["Item", "Value"], [list(f) for f in facts])

    rows = fixed_split_rows()
    n = rows[0]["patients"] if rows else 0
    seg = list(range(0, 12))                       # model .. liver Dice global
    det = [0] + list(range(12, 18))                # model + lesions, size, time
    lit = [0] + list(range(18, 18 + len(LITS_HEAD)))
    write(out, "fixed_split", "All models on the fixed split",
          [f"The same {n} test patients for every model (fixed split by patient). With so few patients, "
           "differences of a few hundredths are within noise; the 5-fold table is the reliable comparison."],
          HEAD + LITS_HEAD, [cells(r) for r in rows],
          METRIC_NOTES + ["Run folders: " + "; ".join(f"{r['model']} = runs/nifti/{r['run']}" for r in rows)],
          parts=[("Segmentation (pixel level)", seg), ("Lesion detection and cost", det),
                 ("LiTS challenge scores (its own scoring code)", lit)])

    krows, pp = kfold_rows()
    pairs = paired_rows(pp)
    k_head = HEAD[:2] + ["Patients", "Between folds"] + HEAD[2:] + LITS_HEAD
    k_cells = [[r["model"], r["input"], r["patients"], r.get("between_folds", NA)] + cells(r)[2:] for r in krows]
    pair_lines = [f"{p['a']} minus {p['b']}: {p['diff']:+.3f} ± {p['se']:.3f} (std error) tumour Dice per patient "
                  f"over {p['patients']} patients; better on {p['better']}, worse on {p['worse']}, same on "
                  f"{p['same']} - {p['verdict']}." for p in pairs]
    write(out, "kfold", "5-fold cross-validation, all 131 patients",
          ["Each patient is tested once, by the fold model that did not train on it. Between folds = "
           "mean ± std of the 5 fold means. Global scores, precision and recall are the mean of the 5 folds.",
           "", "Paired differences on the same patients:", ""] + [f"- {l}" for l in pair_lines],
          k_head, k_cells, METRIC_NOTES,
          parts=[("Segmentation (pixel level)", list(range(0, 14))),
                 ("Lesion detection and cost", [0] + list(range(14, 20))),
                 ("LiTS challenge scores (its own scoring code)", [0] + list(range(20, 20 + len(LITS_HEAD))))])

    best = next((r for r in krows if r["model"].endswith("liver crop + flips")), krows[-1] if krows else None)
    test_rows = [[m, y, f3(t), f3(g), f3(l), s] for m, y, t, g, l, s in PUBLISHED_TEST]
    cv_rows = [[m, i, f3(t), f3(l), e, s] for m, i, t, l, e, s in PUBLISHED_CV]
    for r in krows:
        cv_rows.append([f"**Ours: {r['model']}**", r["input"], f"**{f3(r['tumour_dice_pt'])}**",
                        f3(r["liver_dice_pt"]), "1 if none predicted (LiTS rule)", "this work"])
    md = ["# Published LiTS results", "",
          "Context for our results. Two families of numbers that must not be ranked against each other: "
          "the official 70-scan test set (hidden labels, scored by the LiTS server, which has accepted no "
          "submissions since 31 August 2022) and 5-fold cross-validation on the 131 labelled scans, as we do. "
          "nnU-Net's official test score is about 0.10 higher than its own cross-validation score.", "",
          "## 5-fold cross-validation on the 131 labelled scans (comparable)", "",
          md_table(["Method", "Input", "Tumour Dice per case", "Liver Dice per case", "Tumour-free patient, none predicted",
                    "Source"], cv_rows), "",
          "nnU-Net leaves a correctly empty tumour-free patient out of its mean instead of counting it as 1, "
          "which makes its numbers about 0.03 stricter than ours. Our liver is healthy liver only (as nnU-Net); "
          "we score only slices containing liver.", "",
          "## Official 70-scan LiTS test set (context only)", "",
          md_table(["Method", "Year", "Tumour Dice per case", "Tumour Dice global", "Liver Dice per case", "Source"],
                   test_rows), "",
          "The test scans have thicker slices (median 1.5 vs 1.0 mm), more tumours (median 5 vs 3 per scan) and "
          "about 2 tumour-free scans of 70 (13 of 131 in ours). Source of the challenge numbers: Bilic et al., "
          "The Liver Tumor Segmentation Benchmark (LiTS), Medical Image Analysis 84 (2023) 102680.", ""]
    det_rows = [[m, f3(d), f3(a), f3(v), f3(p), f3(r), f3(s), f3(md_), f3(lg)]
                for m, d, a, v, p, r, s, md_, lg in PUBLISHED_DETECTION]
    for r in krows:
        s = r.get("lits")
        if not s:
            continue
        b = s["by_size"]
        det_rows.append([f"**Ours, 5-fold: {r['model']}**", f3(r["tumour_dice_pt"]), f3(s["lesion"]["assd"]),
                         f3(s["lesion"]["rvd"]), f3(s["det_0.5"]["precision"]), f3(s["det_0.5"]["recall"]),
                         f3(b["small"]["f1"]), f3(b["medium"]["f1"]), f3(b["large"]["f1"])])
    md += ["## The challenge's other tumour scores (official test set; ours: 5-fold, context only)", "",
           md_table(["Method", "Tumour Dice per case", "Lesion ASD (mm)", "Lesion RVD", "Detection precision",
                     "Detection recall", "F1 < 10 mm", "F1 10-20 mm", "F1 > 20 mm"], det_rows), "",
           "Challenge rows: Bilic et al. 2023, Table 7 (the winners and runners-up). A lesion is detected when its "
           "3D piece overlaps the predicted one with IoU > 0.5; precision and recall are counted over all scans. "
           "Our rows use the same definitions through a port of the challenge's scoring code "
           "(src/lits_metrics.py), but on the 131 labelled scans in 5-fold cross-validation, not on the 70 test "
           "scans, so they are context, not a ranking. The paper does not say how a lesion's diameter is measured; "
           "we use the diameter of a sphere of the same volume.", ""]
    if best:
        md += [f"Our best model, **{best['model']}**: tumour Dice per patient {f3(best['tumour_dice_pt'])} "
               f"(5-fold, all 131 patients).", ""]
    (out / "published.md").write_text("\n".join(md), encoding="utf-8")
    with open(out / "published.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Family", "Method", "Input / year", "Tumour Dice per case", "Liver Dice per case",
                    "Tumour Dice global", "Empty rule", "Source"])
        for m, i, t, l, e, s in PUBLISHED_CV:
            w.writerow(["5-fold CV, 131 scans", m, i, t, l, "", e, s])
        for m, y, t, g, l, s in PUBLISHED_TEST:
            w.writerow(["Official 70-scan test", m, y, t, l if l is not None else "", g if g is not None else "",
                        "1 if none predicted", s])
    print(f"[saved] {out / 'published'}.md / .csv")


if __name__ == "__main__":
    main()
