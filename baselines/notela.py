"""
NOTELA: NOisy student TEacher with LAplacian adjustment.

Boudiaf, Denton, van Merrienboer, Dumoulin & Triantafillou,
"In Search for a Generalizable Method for Source Free Domain Adaptation",
ICML 2023.

This is a PyTorch port of the authors' JAX/Flax implementation, taken from the
`sfda-codebase-snapshot` tag of google-research/perch
(`chirp/projects/sfda/methods/notela.py`). The algorithm is reproduced rather
than reinvented; the three steps below correspond one-to-one with
`compute_nearest_neighbors`, `teacher_step` and `compute_pseudo_label` there.

Teacher step, Eq. (3) of the paper:

    pseudo = p^(1/alpha) * exp( (lambda/alpha) * (W @ P) / sum(W) )

normalised over the probability axis, where W is the (mutual) nearest-neighbour
affinity matrix and P the dataset probabilities. Under multi-label semantics
the C classes are C independent binary problems, so the class axis is treated
as a batch axis and the probability axis has size 2, holding [1 - p, p]. The
positive component is kept as the pseudo-label. This is exactly how the
reference implementation handles `multi_label=True`.

Student step: a dropout-noisy forward pass, trained with per-class binary cross
entropy against those (soft) pseudo-labels, averaged over classes --
`losses.label_binary_xent` with `ReduceStrategy.AVERAGE`.

Reference hyper-parameters, from `chirp/projects/sfda/configs/notela.py`:

    audio (the multi-label setting):  knn=5,  lambda=1.0, alpha=1.0,
                                      offline pseudo-label updates
    image (single-label benchmarks):  knn=15, lambda=2.0, alpha=1.0,
                                      online pseudo-label updates

both with mutual nearest neighbours, normalised pseudo-labels, dropout on, and
BatchNorm-only parameter updates (Adam, lr 1e-4, 10 epochs).
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score)


# ---------------------------------------------------------------------------
# Teacher step
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_nearest_neighbors(features, knn, use_mutual_nn=True, chunk=512):
    """Binary [N, N] affinity matrix over the dataset's features.

    Mirrors `NOTELA.compute_nearest_neighbors`: Euclidean distances, top-`knn`
    smallest, with the first column dropped because a point is always its own
    nearest neighbour. With `use_mutual_nn`, W is replaced by W * W^T, so i and
    j are linked only if each is in the other's neighbourhood.
    """
    n = features.shape[0]
    k = min(n, knn)
    idx = torch.empty((n, k - 1), dtype=torch.long, device=features.device)
    for s in range(0, n, chunk):                      # chunked to bound memory
        e = min(s + chunk, n)
        d = torch.cdist(features[s:e], features)      # [chunk, N]
        idx[s:e] = torch.topk(-d, k, dim=1).indices[:, 1:]
    W = torch.zeros((n, n), dtype=torch.float32, device=features.device)
    W.scatter_(1, idx, 1.0)
    if use_mutual_nn:
        W = W * W.t()
    return W


@torch.no_grad()
def teacher_step(batch_proba, dataset_proba, W, lambda_, alpha=1.0,
                 normalize=True, eps=1e-8):
    """Eq. (3). Shapes [*, N, D] / [*, M, D] / [N, M] -> [*, N, D]."""
    denom = W.sum(dim=-1, keepdim=True)                       # [N, 1]
    smoothed = torch.matmul(W, dataset_proba) / (denom + eps)  # [*, N, D]
    pseudo = batch_proba.clamp_min(eps) ** (1.0 / alpha) * \
        torch.exp((lambda_ / alpha) * smoothed)
    if normalize:
        pseudo = pseudo / (pseudo.sum(dim=-1, keepdim=True) + eps)
    return pseudo


@torch.no_grad()
def compute_pseudo_labels_multilabel(features, probs, knn, lambda_, alpha=1.0,
                                     use_mutual_nn=True, normalize=True):
    """Soft NOTELA pseudo-labels for a multi-label problem. [N, C] -> [N, C].

    Each class is an independent binary problem, so the class axis becomes a
    batch axis and the probability axis holds [1 - p, p]; the positive
    component is returned.
    """
    W = compute_nearest_neighbors(features, knn, use_mutual_nn)
    p = probs.t()                                       # [C, N]
    stacked = torch.stack([1.0 - p, p], dim=-1)         # [C, N, 2]
    pseudo = teacher_step(stacked, stacked, W, lambda_, alpha, normalize)
    return pseudo[..., -1].t().contiguous()             # [N, C]


@torch.no_grad()
def obtain_notela_pseudo_labels(loader, model, args, device):
    """Offline teacher pass over the whole target set.

    Returns {image_id: np.ndarray of shape [C]} with SOFT pseudo-labels, which
    is what the dataset's `_update_pseudo_labels` consumes.
    """
    was_training = model.training
    # The reference implementation optionally refreshes BatchNorm statistics on
    # the target data during the teacher pass (`update_bn_statistics`).
    model.train() if getattr(args, 'notela_update_bn_stats', False) else model.eval()

    feats, probs, ids = [], [], []
    for data in loader:
        if len(data) == 5:
            weak_img, _, _, _, image_ids = data
        elif len(data) == 4:
            weak_img, _, _, image_ids = data
        else:
            weak_img, _, image_ids = data
        logits, features = model(weak_img.to(device), args)
        feats.append(features[0].detach())
        probs.append(torch.sigmoid(logits[0]).detach())
        ids.extend(list(image_ids))

    feats = torch.cat(feats, 0).float()
    probs = torch.cat(probs, 0).float()

    pseudo = compute_pseudo_labels_multilabel(
        feats, probs,
        knn=args.notela_knn, lambda_=args.notela_lambda, alpha=args.notela_alpha,
        use_mutual_nn=args.notela_mutual_nn, normalize=True,
    ).cpu().numpy()

    model.train(was_training)
    print(f"  [NOTELA] pseudo-labels: mean positive mass "
          f"{pseudo.sum(1).mean():.3f} labels/image, "
          f"{(pseudo > 0.5).sum()} entries above 0.5")
    return {img_id: pseudo[i] for i, img_id in enumerate(ids)}


# ---------------------------------------------------------------------------
# Student step
# ---------------------------------------------------------------------------

def notela_binary_xent(probs, pseudo, eps=1e-10):
    """`losses.label_binary_xent` with ReduceStrategy.AVERAGE."""
    be = -(pseudo * torch.log(probs + eps)
           + (1.0 - pseudo) * torch.log(1.0 - probs + eps))
    return be.mean(dim=-1).mean()


def train_one_epoch_notela(loader, model, optimizer, epoch, args):
    """Dropout-noisy student forward, BCE against the stored pseudo-labels."""
    device = args.device if hasattr(args, 'device') else next(model.parameters()).device
    model.train()                              # dropout on -> the 'noisy' student

    total, nb = 0.0, 0
    all_probs, all_preds, all_targets = [], [], []

    for data in loader:
        if len(data) == 5:
            weak_img, _, pseudo, target, _ = data
        else:
            raise RuntimeError(
                "NOTELA needs pseudo-labels in the batch; call "
                "_update_pseudo_labels before training.")

        weak_img = weak_img.to(device)
        pseudo = pseudo.to(device).float()

        logits, _ = model(weak_img, args)
        probs = torch.sigmoid(logits[0])
        loss = notela_binary_xent(probs, pseudo)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total += loss.item(); nb += 1
        all_probs.append(probs.detach().cpu().numpy())
        all_preds.append((probs.detach() > 0.5).int().cpu().numpy())
        all_targets.append(target.numpy())

    y_true = np.vstack(all_targets); y_prob = np.vstack(all_probs); y_pred = np.vstack(all_preds)
    valid = np.any(y_true == 1, axis=0)
    if valid.any():
        yt, yp, yd = y_true[:, valid], y_prob[:, valid], y_pred[:, valid]
        m = dict(
            mAP=average_precision_score(yt, yp, average='macro') * 100,
            precision_label=precision_score(yt, yd, average='macro', zero_division=0) * 100,
            recall_label=recall_score(yt, yd, average='macro', zero_division=0) * 100,
            f1_label=f1_score(yt, yd, average='macro', zero_division=0) * 100,
            precision_overall=precision_score(yt, yd, average='micro', zero_division=0) * 100,
            recall_overall=recall_score(yt, yd, average='micro', zero_division=0) * 100,
            f1_overall=f1_score(yt, yd, average='micro', zero_division=0) * 100,
        )
    else:
        m = {k: 0.0 for k in ('mAP', 'precision_label', 'recall_label', 'f1_label',
                              'precision_overall', 'recall_overall', 'f1_overall')}

    avg = total / max(nb, 1)
    print(f"NOTELA [Epoch {epoch}] - mAP: {m['mAP']:.4f}, "
          f"Label-F1: {m['f1_label']:.4f}, Overall-F1: {m['f1_overall']:.4f}, loss {avg:.4f}")
    return m, [avg, avg, 0.0]


def select_notela_parameters(model, strategy):
    """Which parameters adapt.

    The paper's released configs use `TrainableParams.BN` -- only BatchNorm
    affine parameters. `backbone` and `all` are provided so the method can also
    be run under this study's common protocol, in which every baseline adapts
    the representation.
    """
    core = model.module if hasattr(model, 'module') else model
    if strategy == 'bn':
        for p in core.parameters():
            p.requires_grad_(False)
        params = []
        for mod in core.modules():
            if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
                                torch.nn.BatchNorm3d)):
                for p in mod.parameters():
                    p.requires_grad_(True)
                    params.append(p)
        return params
    if strategy == 'backbone':
        core.classifier.requires_grad_(False)
        return list(core.rgb_backbone.parameters())
    if strategy == 'all':
        return list(core.parameters())
    raise ValueError(f"Unknown NOTELA trainable-parameter strategy: {strategy}")
