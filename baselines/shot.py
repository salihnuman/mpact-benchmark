"""
SHOT: Source HypOthesis Transfer for Unsupervised Domain Adaptation
Reimplemented for multi-label classification within the CleanAdapt framework.

Reference:
    Liang et al., "Do We Really Need to Access the Source Data? Source Hypothesis 
    Transfer for Unsupervised Domain Adaptation" (ICML 2020)

Key design choices for multi-label adaptation:
    - IM loss uses binary entropy (sigmoid) instead of categorical (softmax)
    - Pseudo-label loss uses BCE instead of CE
    - Centroid assignment uses argmin (single-label) — faithful to original SHOT,
      demonstrating its structural incompatibility with multi-label settings
"""

import time
import torch
import torch.nn.functional as F
import numpy as np
from utils.utils import AverageMeter, ProgressMeter


@torch.no_grad()
def obtain_pseudo_labels(loader, model, args, device, num_rounds=3):
    """
    Multi-round centroid-based pseudo-label generation (SHOT Algorithm 1).
    
    Round 0: Initialize centroids using soft prediction-weighted feature averaging.
        c_k = Σ p_k(x) · g(x) / Σ p_k(x)
    
    Round 1+: Assign pseudo-labels via argmin distance, then recompute centroids.
        y_hat = argmin_k D(g(x), c_k)
        c_k = mean(g(x) for x where y_hat = k)
    
    Args:
        loader: DataLoader for target domain
        model: Source-pretrained model (in eval mode)
        args: Arguments
        device: torch device
        num_rounds: Number of centroid refinement rounds
    
    Returns:
        pseudo_label_dict: dict mapping image_id -> single-hot numpy array [C]
    """
    model.eval()
    
    # Collect all features and predictions
    all_features = []
    all_probs = []
    all_image_ids = []
    
    for batch_idx, batch in enumerate(loader):
        if len(batch) == 5:
            # Training dataset with pseudo-labels: (weak, strong, pseudo, orig, ids)
            images = batch[0].to(device)
            image_ids = batch[4]
        elif len(batch) == 3:
            # Dataset without pseudo-labels: (weak, label, ids)
            images = batch[0].to(device)
            image_ids = batch[2]
        else:
            raise ValueError(f"Unexpected batch length: {len(batch)}")
            
        logits, features = model(images, args)
        probs = torch.sigmoid(logits[0])  # [B, C]
        feat = features[0]                 # [B, D]
        
        all_features.append(feat.cpu())
        all_probs.append(probs.cpu())
        all_image_ids.extend(image_ids)
    
    features_all = torch.cat(all_features, dim=0)  # [N, D]
    probs_all = torch.cat(all_probs, dim=0)         # [N, C]
    N, C = probs_all.shape
    D = features_all.shape[1]
    
    # =========================================================================
    # Round 0: Initialize centroids with prediction-weighted averaging
    # c_k = Σ p_k(x) · g(x) / Σ p_k(x)
    # =========================================================================
    centroids = torch.zeros(C, D)
    for k in range(C):
        weights = probs_all[:, k]  # [N] — soft prediction for class k
        weight_sum = weights.sum()
        if weight_sum > 1e-8:
            centroids[k] = (weights.unsqueeze(1) * features_all).sum(dim=0) / weight_sum
        else:
            # Fallback: use mean of all features if no predictions for this class
            centroids[k] = features_all.mean(dim=0)
    
    # =========================================================================
    # Rounds 1..num_rounds: Assign pseudo-labels via argmin, recompute centroids
    # =========================================================================
    for round_idx in range(num_rounds):
        # Distance: binary KL divergence in the output space
        # D(g(x), c_k) = Σ_c [p_c log(p_c/q_c) + (1-p_c) log((1-p_c)/(1-q_c))]
        # where p = sigmoid(classifier(g(x))), q = sigmoid(classifier(c_k))
        
        # Get classifier predictions for centroids
        classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
        centroid_logits = classifier(centroids.to(device))  # [C_classes, C_classes]
        centroid_probs = torch.sigmoid(centroid_logits)       # [C_classes, C_classes]
        
        # Compute pairwise binary KL divergence: [N, C_classes]
        # For each sample i and centroid k, compute sum of per-class binary KL
        p = probs_all.to(device)  # [N, C]
        q = centroid_probs        # [K, C] where K = C (one centroid per class)
        
        # Clamp for numerical stability
        p_clamped = torch.clamp(p, min=1e-7, max=1 - 1e-7)
        q_clamped = torch.clamp(q, min=1e-7, max=1 - 1e-7)
        
        # Binary KL: [N, K] = sum over C of per-element binary KL
        # KL(p || q) = p * log(p/q) + (1-p) * log((1-p)/(1-q))
        dist_matrix = torch.zeros(N, C, device=device)
        for k in range(C):
            q_k = q_clamped[k].unsqueeze(0)  # [1, C]
            kl = p_clamped * torch.log(p_clamped / q_k) + \
                 (1 - p_clamped) * torch.log((1 - p_clamped) / (1 - q_k))
            dist_matrix[:, k] = kl.sum(dim=1)  # Sum over classes
        
        # Assign pseudo-labels: argmin distance → single class per sample
        pseudo_labels_idx = torch.argmin(dist_matrix, dim=1)  # [N]
        
        # Recompute centroids using hard assignments
        new_centroids = torch.zeros(C, D, device=device)
        for k in range(C):
            mask = (pseudo_labels_idx == k)
            if mask.sum() > 0:
                new_centroids[k] = features_all.to(device)[mask].mean(dim=0)
            else:
                new_centroids[k] = centroids.to(device)[k]  # Keep old centroid
        
        centroids = new_centroids.cpu()
        
        # Log assignment distribution
        counts = [(pseudo_labels_idx == k).sum().item() for k in range(C)]
        print(f"  [SHOT] Round {round_idx + 1}/{num_rounds} pseudo-label distribution: {counts}")
    
    # Convert argmin indices to single-hot pseudo-label vectors
    pseudo_label_dict = {}
    for i in range(N):
        label = np.zeros(C, dtype=np.float32)
        label[pseudo_labels_idx[i].item()] = 1.0
        pseudo_label_dict[all_image_ids[i]] = label
    
    return pseudo_label_dict


def train_one_epoch(loader, model, criterion_im, criterion_bce, optimizer,
                    epoch, args, device):
    """
    One epoch of SHOT training.
    
    Loss = L_im + beta * L_bce
    where:
        L_im = entropy minimization + diversity maximization
        L_bce = BCE between sigmoid outputs and pseudo-labels
    
    Only the classifier head is trained (encoder is frozen).
    """
    batch_time = AverageMeter('Time', ':1.2f')
    data_time = AverageMeter('Data', ':1.2f')
    loss_meter = AverageMeter('Loss', ':1.2f')
    loss_im_meter = AverageMeter('IM', ':1.2f')
    loss_bce_meter = AverageMeter('BCE', ':1.2f')
    
    progress = ProgressMeter(len(loader), [
        batch_time, data_time, loss_meter, loss_im_meter, loss_bce_meter
    ], prefix="Epoch: [{}]".format(epoch))
    
    model.train()
    # Keep classifier frozen — only backbone should be in train mode
    classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
    classifier.eval()
    
    end = time.time()
    
    all_preds = []
    all_targets = []
    all_probs = []
    
    for batch_idx, batch in enumerate(loader):
        data_time.update(time.time() - end)
        
        # Unpack batch — training set returns (weak, strong, pseudo, orig, ids)
        weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
        weak_img = weak_img.to(device)
        pseudo_target = pseudo_target.to(device)
        orig_target = orig_target.to(device)
        
        # Forward pass
        logits, features = model(weak_img, args)
        
        # IM loss (entropy minimization + diversity)
        loss_im = criterion_im(logits[0])
        
        # BCE loss with pseudo-labels
        loss_bce = criterion_bce(logits[0], pseudo_target)
        
        # Total loss
        loss = loss_im + args.beta * loss_bce
        
        loss_meter.update(loss.item())
        loss_im_meter.update(loss_im.item())
        loss_bce_meter.update(loss_bce.item())
        
        # Track predictions for metrics
        probs = torch.sigmoid(logits[0])
        preds = (probs > 0.5).int()
        
        all_probs.append(probs.detach().cpu().numpy())
        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(orig_target.detach().cpu().numpy())
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        if batch_idx % args.print_freq == 0:
            progress.display(batch_idx)
    
    from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score
    
    y_true = np.vstack(all_targets)
    y_prob = np.vstack(all_probs)
    y_pred = np.vstack(all_preds)
    
    # Filter out classes with no positive annotations
    valid_cols = np.any(y_true == 1, axis=0)
    if not np.all(valid_cols):
        y_true_f = y_true[:, valid_cols]
        y_prob_f = y_prob[:, valid_cols]
        y_pred_f = y_pred[:, valid_cols]
    else:
        y_true_f, y_prob_f, y_pred_f = y_true, y_prob, y_pred
    
    mAP = average_precision_score(y_true_f, y_prob_f, average='macro') * 100
    
    precision_label = precision_score(y_true_f, y_pred_f, average='macro', zero_division=0) * 100
    recall_label = recall_score(y_true_f, y_pred_f, average='macro', zero_division=0) * 100
    f1_label = f1_score(y_true_f, y_pred_f, average='macro', zero_division=0) * 100
    
    precision_overall = precision_score(y_true_f, y_pred_f, average='micro', zero_division=0) * 100
    recall_overall = recall_score(y_true_f, y_pred_f, average='micro', zero_division=0) * 100
    f1_overall = f1_score(y_true_f, y_pred_f, average='micro', zero_division=0) * 100
    
    print(f"SHOT [Epoch {epoch}] - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f}")
    
    return {
        'mAP': mAP, 
        'precision_label': precision_label, 'recall_label': recall_label, 'f1_label': f1_label, 
        'precision_overall': precision_overall, 'recall_overall': recall_overall, 'f1_overall': f1_overall
    }, \
           [loss_meter.avg, loss_im_meter.avg, loss_bce_meter.avg]
