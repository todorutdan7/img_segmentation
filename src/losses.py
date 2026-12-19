import torch
import torch.nn as nn
import torch.nn.functional as F



def dice_loss(logits, target, num_classes, eps=1.0):
    # sqush the logits so that for every pixel, the probabilities of it being
    # background liver or tumor add up to 1
    # shape (batch,classes,height,width)
    probs = F.softmax(logits, dim=1)

    # the ground truth mask starts as a 2d image of 0,1,2
    # but cant multiply integers by probabilities
    # need to match shape of probs
    # f one hot takes a pixel with value 2 and turis it into a list [0,0,1]
    # permute 0 3 1 2 so that batch height width classes is as batch calsses height width
    true_1h = F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).float()

    # want to calculate the overlap for each class separately
    # dimension 0 = batch, 1 = classes, not include this cuz we want separate score for 0 1 and 2
    # 2 = height, 3 = width
    dims = (0, 2, 3)
    # the intersection (the overlap)
    # multiplies the probabilities by the true mask element by element
    # if true mask says 1 and ai guesses tumor with 0.9 confidence
    # the result is 0.9
    # .sum gives the total area where the ai and ground truth agree
    inter = (probs * true_1h).sum(dims)
    # adds up the total nr of pixels the ai predicted belonged to a class
    # plus the total nr of pixels that actually belong to that class
    # in the ground truth
    card = probs.sum(dims) + true_1h.sum(dims)

    # dice formula
    # dice is a tensor of 3 numbers (one for each class)
    # ranging from 0 (failure) cu 1 (perfect overlap)
    dice = (2 * inter + eps) / (card + eps)
    # 1- dice cuz we want to minimize loss , want to reach 0
    # a perfect overlap now results in a loss of 0
    return 1 - dice.mean()


def slice_dice_loss(logits, target, num_classes, eps=1.0):
    """Dice per slice, foreground classes only - for small tumours.

    dice_loss above adds up the whole batch first, so one 50 cm2 tumour slice
    outweighs every small one, and background (about 95% of the pixels, Dice
    near 1) is a third of the score. Here each slice gets its own Dice for
    liver and for tumour, so a 20-pixel tumour counts as much as a big one.

    A class is scored only on the slices that contain it: on a slice with no
    tumour any soft tumour probability would give Dice 0, and with ~63% of the
    liver slices tumour-free that would teach the model to hold back on
    tumour. Those slices are left to the cross-entropy term.
    """
    return _slice_dice(*_fg_probs(logits, target, num_classes), eps)


def slice_batch_dice_loss(logits, target, num_classes, eps=1.0):
    """the per-slice Dice above, averaged with a Dice over the whole batch,
    both on liver and tumour only - small tumours AND few false ones.

    With the per-slice Dice alone the model found many more small lesions but
    predicted 5x as many false tumour pieces: on the ~63% of slices without
    tumour only the cross-entropy pushes back, and it averages over all
    262,144 pixels of a slice, so a 50-pixel false blob costs it almost
    nothing. In the batch Dice every predicted tumour pixel, on any slice,
    counts against all the real tumour of the batch, as in the original loss
    whose model had few false pieces. (Scoring tumour-free slices in the
    per-slice Dice instead would not do it: there the score is already about
    0 for a 20-pixel blob, so a 500-pixel one is barely punished more.)
    """
    probs, true_1h = _fg_probs(logits, target, num_classes)
    return 0.5 * _slice_dice(probs, true_1h, eps) + 0.5 * _batch_dice(probs, true_1h, eps)


def _fg_probs(logits, target, num_classes):
    """softmax and one-hot truth of the foreground classes, (batch, fg, H, W)"""
    # float32 even under mixed precision: the sums over a 512x512 slice
    probs = F.softmax(logits.float(), dim=1)[:, 1:]
    true_1h = F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).float()[:, 1:]
    return probs, true_1h


def _slice_dice(probs, true_1h, eps):
    dims = (2, 3)                       # sum over each slice, not over the batch
    inter = (probs * true_1h).sum(dims)                 # (batch, fg classes)
    card = probs.sum(dims) + true_1h.sum(dims)
    dice = (2 * inter + eps) / (card + eps)

    present = true_1h.sum(dims) > 0                     # does the slice hold this class?
    n = present.sum(0)                                  # slices per class
    if not n.any():
        # a batch with no liver or tumour at all: nothing for Dice to say,
        # but keep the graph so backward() still works
        return probs.sum() * 0.0
    per_class = ((1 - dice) * present).sum(0) / n.clamp(min=1)
    return per_class[n > 0].mean()


def _batch_dice(probs, true_1h, eps):
    dims = (0, 2, 3)                    # the whole batch at once, like dice_loss
    inter = (probs * true_1h).sum(dims)
    card = probs.sum(dims) + true_1h.sum(dims)
    return 1 - ((2 * inter + eps) / (card + eps)).mean()


def tversky_loss(logits, target, num_classes, alpha=0.3, beta=0.7, gamma=1.0, eps=1.0):
    """1 - Tversky index (Salehi et al. 2017) on liver and tumour, over the
    whole batch, mean of the two classes.

        TI = TP / (TP + alpha * FP + beta * FN)       (soft counts)

    alpha weighs false tumour (or liver), beta missed tumour. alpha = beta = 0.5
    is exactly the batch Dice on liver and tumour (_batch_dice); beta > alpha
    trades false pieces for found lesions, alpha > beta the other way.
    gamma != 1 gives the focal Tversky loss (Abraham & Khan 2019), (1 - TI) ** gamma
    per class: gamma = 0.75 (their 1 / (4/3)) pushes harder on the class with
    the lower TI, here the tumour.
    """
    probs, true_1h = _fg_probs(logits, target, num_classes)
    dims = (0, 2, 3)
    tp = (probs * true_1h).sum(dims)
    fp = (probs * (1 - true_1h)).sum(dims)
    fn = ((1 - probs) * true_1h).sum(dims)
    # eps / 2 on both sides, so that alpha = beta = 0.5 gives _batch_dice exactly
    ti = (tp + eps / 2) / (tp + alpha * fp + beta * fn + eps / 2)
    loss = 1 - ti
    if gamma != 1:
        # (1 - TI) ** 0.75 has an infinite slope at 0
        loss = loss.clamp_min(1e-6) ** gamma
    return loss.mean()


def focal_loss(logits, target, gamma=2.0, weight=None):
    """focal loss (Lin et al. 2017): cross-entropy with each pixel scaled by
    (1 - p_true) ** gamma, so the many easy pixels (background, inside the
    liver) count less and the hard ones (tumour edges, small tumours) more.
    gamma = 0 is plain cross-entropy. weight: per-class weights, like CE's."""
    logp = F.log_softmax(logits.float(), dim=1)
    logp_t = logp.gather(1, target[:, None]).squeeze(1)
    loss = -((1 - logp_t.exp()) ** gamma) * logp_t
    if weight is not None:
        w = weight[target]
        return (loss * w).sum() / w.sum()
    return loss.mean()


def compute_class_weights(mode, num_classes, pixel_counts=None, manual=None, device=None):
    # if none, CE will treat every pixel equally
    if mode == "none" or num_classes < 2:
        return None
    # if manual takes the tuple 1,2,4
    if mode == "manual":
        w = torch.tensor(list(manual)[:num_classes], dtype=torch.float32)
    elif mode == "inverse":
        # if inverse, you dont have to guess weights yourself
        # function automatically calculates them based on the actual pixel counts
        # if counts.sum() / counts for background 100 / 95 = 1.05 add in tuple
        # liver 100 / 4 = 25
        # tumor 100 / 1 = 100 tuple is 1.05 25 100
        if pixel_counts is None:
            return None
        counts = torch.tensor(pixel_counts, dtype=torch.float64).clamp(min=1)
        w = (counts.sum() / counts)
        # scale down to something safe so they avg to 1
        w = (w / w.mean()).float()
    else:
        raise ValueError(f"unknown class_weights mode {mode!r}")
    return w.to(device) if device is not None else w


# every loss but "ce" and "dice" is  dice_weight x (overlap term) + (1 - dice_weight) x (pixel term)
LOSSES = ["dice_ce", "dice_ce_slice", "dice_ce_slice_batch", "tversky_ce", "focal_tversky_ce",
          "dice_focal", "dice", "ce"]


class SegLoss(nn.Module):
    def __init__(self, kind="dice_ce", num_classes=3, dice_weight=0.5, class_weights=None,
                 tversky_alpha=0.3, tversky_beta=0.7, tversky_gamma=0.75, focal_gamma=2.0):
        super().__init__()
        if kind not in LOSSES:
            raise ValueError(f"unknown loss {kind!r}")
        self.kind = kind
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.alpha, self.beta = tversky_alpha, tversky_beta
        self.tversky_gamma, self.focal_gamma = tversky_gamma, focal_gamma
        self.class_weights = class_weights
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def overlap(self, logits, target):
        k, n = self.kind, self.num_classes
        if k == "dice_ce_slice":
            return slice_dice_loss(logits, target, n)
        if k == "dice_ce_slice_batch":
            return slice_batch_dice_loss(logits, target, n)
        if k == "tversky_ce":
            return tversky_loss(logits, target, n, self.alpha, self.beta)
        if k == "focal_tversky_ce":
            return tversky_loss(logits, target, n, self.alpha, self.beta, self.tversky_gamma)
        return dice_loss(logits, target, n)

    def forward(self, logits, target):
        target = target.long()
        if self.kind == "ce":
            return self.ce(logits, target)
        d = self.overlap(logits, target)
        if self.kind == "dice":
            return d
        if self.kind == "dice_focal":
            pixel = focal_loss(logits, target, self.focal_gamma, self.class_weights)
        else:
            pixel = self.ce(logits, target)
        return self.dice_weight * d + (1 - self.dice_weight) * pixel


def build_loss(cfg, pixel_counts=None, device=None):
    w = compute_class_weights(cfg.class_weights, cfg.num_classes, pixel_counts, cfg.manual_weights, device)
    if w is not None:
        print(f"[loss] class weights: {[round(float(v), 3) for v in w]}")
    return SegLoss(cfg.loss, cfg.num_classes, cfg.dice_weight, w,
                   getattr(cfg, "tversky_alpha", 0.3), getattr(cfg, "tversky_beta", 0.7),
                   getattr(cfg, "tversky_gamma", 0.75), getattr(cfg, "focal_gamma", 2.0))
