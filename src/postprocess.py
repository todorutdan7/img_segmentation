"""Clean a predicted label volume in 3D, after the model has run.

The model sees one slice at a time, so it can put liver or tumour where there is
no liver: a blob in the spleen, a speck in the stomach wall. Stacked into 3D
those are easy to spot - they are not connected to the liver.

    clean_volume(pred)        (z, y, x) labels 0/1/2 -> the same, cleaned

  1. liver and tumour together are the organ. Only its largest 3D connected
     piece is kept; every other piece becomes background. A tumour lies inside
     the liver, so a tumour that does not touch that piece cannot be one.
  2. optionally, tumour pieces smaller than min_tumor_voxels become liver.
     Off by default: small lesions are exactly what the model already misses.

No retraining - it runs on any model's output, at evaluation or in the viewer.

Extra tumour steps, tried by src/postprocess_eval.py on saved predictions
(reeval --save-pred). Each takes a cleaned (z, y, x) label volume and returns a
new one; tumour that is dropped becomes liver, so the organ stays the same.

  from the supervisor's reference thesis (Nicoara 2021, section 5.2.2):
    slice_opening          per slice, 2 erosions then 2 dilations (3x3 square,
                           OpenCV's default kernel): removes specks and thin bits
    remove_isolated_slices tumour on a slice whose 2 slices above and 2 below hold
                           none: a real tumour spans several slices
    fill_slice_gaps        a slice without tumour between two whose tumours
                           overlap gets the shape halfway between them (her
                           outline-midpoint method, done with distance maps)
  common in LiTS entries (Bilic et al. 2023, section 4.1):
    remove_small           tumour pieces under a volume in mL
    min_slices             tumour pieces spanning fewer than k slices
    fill_tumour_holes      liver enclosed by tumour within a slice
  from the model's probability (needs the saved tumour probability):
    tumour_threshold       tumour where its probability >= t, not the argmax
    remove_unsure          tumour pieces whose highest probability is below c
"""

import numpy as np
from scipy import ndimage

# 26-connectivity: diagonal neighbours count too, so an organ cut by thick
# slices or a thin bridge still counts as one piece
FULL = np.ones((3, 3, 3), bool)


def clean_volume(pred, min_tumor_voxels=0):
    """IN   pred - (z, y, x) uint8, 0 background / 1 liver / 2 tumour, the
                  slices of one patient in order
         min_tumor_voxels - tumour pieces smaller than this become liver
    OUT  a cleaned copy, same shape and dtype
    """
    out = pred.copy()
    organ = out > 0
    if organ.any():
        cc, n = ndimage.label(organ, structure=FULL)
        if n > 1:
            # sizes only over the organ's own voxels: a bincount of the whole
            # volume would copy it to int64 first (half a GB at 512)
            sizes = np.bincount(cc[organ])
            out[organ & (cc != int(np.argmax(sizes)))] = 0
    if min_tumor_voxels > 0:
        tumor = out == 2
        cc, n = ndimage.label(tumor, structure=FULL)
        if n:
            small = np.bincount(cc[tumor], minlength=n + 1) < min_tumor_voxels
            small[0] = False
            out[tumor & small[cc]] = 1
    return out


# ------------------------------------------------------------------ extra tumour steps

SLICE = np.ones((1, 3, 3), bool)        # a 3x3 square inside each slice, nothing across slices


def _tumour_to_liver(out, mask):
    out[mask & (out == 2)] = 1
    return out


def tumour_threshold(pred, prob, t):
    """tumour where its probability (uint8, 0..255) is >= t, inside the
    predicted organ; the rest of the organ is liver"""
    out = pred.copy()
    organ = out > 0
    out[organ] = 1
    out[organ & (prob >= t * 255)] = 2
    return out


def _tumour_pieces(out):
    """(view of out on the box holding all tumour, its tumour pieces labelled,
    number of pieces); labelling only the box keeps a 512 px scan small"""
    t = out == 2
    if not t.any():
        return None, None, 0
    box = ndimage.find_objects(t.astype(np.uint8))[0]
    cc, n = ndimage.label(t[box])
    return box, cc, n


def remove_small(pred, spacing, min_ml):
    """tumour pieces (6-connected, as lesions are counted) under min_ml -> liver"""
    out = pred.copy()
    box, cc, n = _tumour_pieces(out)
    if n:
        ml = np.bincount(cc.ravel(), minlength=n + 1) * float(np.prod(spacing)) / 1000
        small = ml < min_ml
        small[0] = False
        _tumour_to_liver(out[box], small[cc])
    return out


def remove_unsure(pred, prob, min_peak):
    """tumour pieces whose highest tumour probability is below min_peak -> liver"""
    out = pred.copy()
    box, cc, n = _tumour_pieces(out)
    if n:
        peak = np.asarray(ndimage.maximum(prob[box], cc, np.arange(1, n + 1)), float) / 255
        unsure = np.concatenate([[False], peak < min_peak])
        _tumour_to_liver(out[box], unsure[cc])
    return out


def slice_opening(pred, iterations=2):
    """Nicoara: per slice, `iterations` erosions then as many dilations"""
    out = pred.copy()
    t = out == 2
    return _tumour_to_liver(out, t & ~ndimage.binary_opening(t, SLICE, iterations=iterations))


def remove_isolated_slices(pred, gap=2):
    """Nicoara: tumour on a slice whose `gap` slices on each side hold none"""
    out = pred.copy()
    has = (out == 2).any(axis=(1, 2))
    for z in np.flatnonzero(has):
        if has[max(0, z - gap):z + gap + 1].sum() == 1:
            s = out[z]
            s[s == 2] = 1
    return out


def _signed_distance(m):
    """< 0 inside the mask, > 0 outside, in pixels"""
    if not m.any():
        return np.full(m.shape, np.inf)
    return ndimage.distance_transform_edt(~m) - ndimage.distance_transform_edt(m)


def fill_slice_gaps(pred):
    """Nicoara: a slice with no tumour between two whose tumours overlap gets
    the shape halfway between them (mean of their signed distance maps)"""
    out = pred.copy()
    t = pred == 2
    has = t.any(axis=(1, 2))
    for z in range(1, len(t) - 1):
        if has[z] or not (has[z - 1] and has[z + 1]) or not (t[z - 1] & t[z + 1]).any():
            continue
        mid = (_signed_distance(t[z - 1]) + _signed_distance(t[z + 1])) / 2 < 0
        out[z][mid] = 2
    return out


def min_slices(pred, k):
    """tumour pieces spanning fewer than k slices -> liver"""
    out = pred.copy()
    box, cc, n = _tumour_pieces(out)
    if not n:
        return out
    sub = out[box]
    for i, o in enumerate(ndimage.find_objects(cc), 1):
        if o is not None and o[0].stop - o[0].start < k:
            sub[o][cc[o] == i] = 1
    return out


def fill_tumour_holes(pred):
    """liver enclosed by tumour within a slice -> tumour"""
    out = pred.copy()
    t = pred == 2
    for z in np.flatnonzero(t.any(axis=(1, 2))):
        holes = ndimage.binary_fill_holes(t[z]) & ~t[z]
        out[z][holes & (pred[z] == 1)] = 2
    return out
