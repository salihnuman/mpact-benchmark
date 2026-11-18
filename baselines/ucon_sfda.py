"""
UCon-SFDA: Revisiting Source-Free Domain Adaptation: A New Perspective Via Uncertainty Control
Reimplemented and adapted for multi-label classification.

Original Paper: https://openreview.net/forum?id=uX3r3fE8Yp (ICLR 2025)
Original Code: https://github.com/xugezheng/UCon_SFDA

Multi-label adaptations:
    - Softmax -> Sigmoid for all probability representations.
    - Categorical KL -> Binary KL or BCE.
    - Dot-product batch repulsion -> MultiLabelIMLoss.
    - Top1/Top2 uncertainty -> Per-class confidence distance from 0.5 boundary.
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.utils import AverageMeter, ProgressMeter


class UConMemory:
    """Memory bank for UCon-SFDA to store target domain features and soft scores."""
    def __init__(self, all_image_ids, feature_dim, num_classes, device):
        self.num_samples = len(all_image_ids)
        self.device = device
        self.id_to_idx = {img_id: i for i, img_id in enumerate(all_image_ids)}
        
        # Initialize banks
        self.fea_bank = torch.randn(self.num_samples, feature_dim).to(device)
        self.score_bank = torch.zeros(self.num_samples, num_classes).to(device)
        
    @torch.no_grad()
    def initialize(self, loader, model, args):
        """Populate the memory bank with the initial predictions of the model."""
        model.eval()
        
        for batch in loader:
            if len(batch) == 5:
                images = batch[0].to(self.device)
                image_ids = batch[4]
            elif len(batch) == 3:
                images = batch[0].to(self.device)
                image_ids = batch[2]
                
            logits, features = model(images, args)
            probs = torch.sigmoid(logits[0])
            feat_norm = F.normalize(features[0], dim=1)
            
            indices = [self.id_to_idx[img_id] for img_id in image_ids]
            
            self.fea_bank[indices] = feat_norm.detach()
            self.score_bank[indices] = probs.detach()


def train_one_epoch_ucon(loader, model, memory, optimizer, epoch, args, device):
    """
    One epoch of UCon-SFDA training adapted for multi-label.
    """
    batch_time = AverageMeter('Time', ':1.2f')
    data_time = AverageMeter('Data', ':1.2f')
    loss_meter = AverageMeter('Loss', ':1.2f')
    pos_loss_meter = AverageMeter('Pos_Loss', ':1.2f')
    neg_loss_meter = AverageMeter('Neg_Loss', ':1.2f')
    dc_loss_meter = AverageMeter('DC_Loss', ':1.2f')
    pl_loss_meter = AverageMeter('PL_Loss', ':1.2f')
    
    progress = ProgressMeter(len(loader), [
        batch_time, data_time, loss_meter, 
        pos_loss_meter, neg_loss_meter, dc_loss_meter, pl_loss_meter
    ], prefix="Epoch: [{}]".format(epoch))
    
    # Standard UCon/SHOT setup: Classifier frozen, backbone trainable
    model.train()
    classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
    classifier.eval()
    
    # Multi-label diversity loss (replaces UCon's raw dot-product repulsion)
    
    end = time.time()
    
    all_preds = []
    all_targets = []
    all_probs = []
    
    for batch_idx, batch in enumerate(loader):
        data_time.update(time.time() - end)
        
        weak_img, strong_img, _, orig_target, image_ids = batch
        weak_img = weak_img.to(device)
        strong_img = strong_img.to(device)
        orig_target = orig_target.to(device)
        
        # ==========================================================
        # Forward Passes
        # ==========================================================
        # Weak augmentation features and logits
        logits_weak, feat_weak = model(weak_img, args)
        probs_weak = torch.sigmoid(logits_weak[0])
        feat_norm_weak = F.normalize(feat_weak[0], dim=1)
        
        # Strong augmentation features and logits
        logits_strong, feat_strong = model(strong_img, args)
        probs_strong = torch.sigmoid(logits_strong[0])
        
        # ==========================================================
        # 1. Positive Loss (Nearest Neighbor Consistency)
        # ==========================================================
        with torch.no_grad():
            indices = [memory.id_to_idx[img_id] for img_id in image_ids]
            
            # Update memory bank with current features and scores
            memory.fea_bank[indices] = feat_norm_weak.detach()
            memory.score_bank[indices] = probs_weak.detach()
            
            # Find K nearest neighbors in the feature bank
            distance = feat_norm_weak @ memory.fea_bank.T
            # Top K+1 because the 1st is the sample itself
            _, idx_near = torch.topk(distance, dim=-1, largest=True, k=args.K + 1)
            idx_near = idx_near[:, 1:]  # [B, K]
            
            # Get neighbor scores
            score_near = memory.score_bank[idx_near]  # [B, K, C]
            
        # Binary KL Divergence between current weak probs and neighbor scores
        p = torch.clamp(probs_weak.unsqueeze(1).expand(-1, args.K, -1), 1e-7, 1 - 1e-7)  # [B, K, C]
        q = torch.clamp(score_near, 1e-7, 1 - 1e-7)  # [B, K, C]
        
        # KL(p || q) = p * log(p/q) + (1-p) * log((1-p)/(1-q))
        bkl = p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))
        pos_loss = torch.mean(bkl.sum(dim=-1))  # sum over classes, mean over batch & K
        
        # ==========================================================
        # 2. Negative Loss (Batch Diversity)
        # ==========================================================
        # UCon repels batch softmax outputs. For multi-label, minimizing the raw dot product
        # of sigmoids trivially shrinks all probabilities to 0. We L2-normalize the sigmoids
        # first so that minimizing the dot product penalizes cosine similarity (angle).
        sig_norm = F.normalize(probs_weak, p=2, dim=1)
        curr_batch_size = sig_norm.size(0)
        mask_neg = torch.ones((curr_batch_size, curr_batch_size)).to(device)
        mask_neg = mask_neg - torch.diag_embed(torch.diag(mask_neg))
        
        dot_neg = sig_norm @ sig_norm.T # [B, B]
        dot_neg = (dot_neg * mask_neg).sum(-1) # [B]
        neg_loss = (dot_neg / (mask_neg.sum(-1) + 1e-7)).mean()
        
        # ==========================================================
        # 3. Dispersion Control (DC Loss)
        # ==========================================================
        # Enforce consistency between strong predictions and weak predictions
        dc_loss = F.binary_cross_entropy_with_logits(logits_strong[0], probs_weak.detach())
        
        # ==========================================================
        # 4. Partial Label Loss (Uncertainty Control)
        # ==========================================================
        # UCon uses Top-1/Top-2 ratio to mask uncertain samples.
        # For multi-label, we measure certainty by distance from 0.5.
        # Certain predictions: prob > 0.8 or prob < 0.2 (i.e. |prob - 0.5| > 0.3)
        certainty = torch.abs(probs_weak.detach() - 0.5)
        mask = (certainty > 0.3).float()
        
        # Only apply pseudo-label loss to highly certain predictions
        pseudo_targets = (probs_weak.detach() > 0.5).float()
        bce_matrix = F.binary_cross_entropy_with_logits(logits_weak[0], pseudo_targets, reduction='none')
        
        # Masked average
        if mask.sum() > 0:
            pl_loss = (bce_matrix * mask).sum() / mask.sum()
        else:
            pl_loss = torch.tensor(0.0).to(device)
            
        # ==========================================================
        # Total Loss
        # ==========================================================
        loss = pos_loss + args.alpha * neg_loss + args.dc_coef * dc_loss + args.partial_coef * pl_loss
        
        loss_meter.update(loss.item())
        pos_loss_meter.update(pos_loss.item())
        neg_loss_meter.update(neg_loss.item())
        dc_loss_meter.update(dc_loss.item())
        pl_loss_meter.update(pl_loss.item())
        
        # Metrics
        all_probs.append(probs_weak.detach().cpu().numpy())
        all_preds.append((probs_weak.detach().cpu().numpy() > 0.5).astype(int))
        all_targets.append(orig_target.cpu().numpy())
        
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
    
    print(f"UCon-SFDA [Epoch {epoch}] - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f}")
          
    return {
        'mAP': mAP, 
        'precision_label': precision_label, 'recall_label': recall_label, 'f1_label': f1_label, 
        'precision_overall': precision_overall, 'recall_overall': recall_overall, 'f1_overall': f1_overall
    }, \
           [loss_meter.avg, pos_loss_meter.avg, neg_loss_meter.avg, dc_loss_meter.avg, pl_loss_meter.avg]
