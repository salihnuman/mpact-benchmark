import torch
import torch.nn as nn
import torch.nn.functional as F

class NVC_Memory:
    def __init__(self, all_image_ids, feature_dim, num_classes, device):
        self.num_samples = len(all_image_ids)
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.device = device
        self.id_to_idx = {img_id: i for i, img_id in enumerate(all_image_ids)}
        
        # fea_bank: N x D, L2-normalized
        self.fea_bank = torch.randn(self.num_samples, feature_dim).to(device)
        self.fea_bank = F.normalize(self.fea_bank, p=2, dim=1)
        
        # score_bank: N x C, storing sigmoids
        self.score_bank = torch.randn(self.num_samples, num_classes).to(device)
        self.score_bank = torch.sigmoid(self.score_bank)
        
    def initialize(self, loader, model, args):
        print("==> Initializing NVC-LLN Memory Bank...")
        model.eval()
        with torch.no_grad():
            for i, data in enumerate(loader):
                if len(data) == 5:
                    weak_img, strong_img, pl_dict, target, image_id = data
                elif len(data) == 4:
                    weak_img, strong_img, target, image_id = data
                else:
                    weak_img, target, image_id = data
                    
                weak_img = weak_img.to(self.device)
                indices = [self.id_to_idx[img_id] for img_id in image_id]
                
                logits, features = model(weak_img, args)
                features_norm = F.normalize(features[0], p=2, dim=1)
                sigmoids = torch.sigmoid(logits[0])
                
                self.fea_bank[indices] = features_norm.detach().clone()
                self.score_bank[indices] = sigmoids.detach().clone()
                
        model.train()
        print("==> NVC-LLN Memory Bank Initialized.")

def train_one_epoch_nvc(target_train_loader, model, optimizer, epoch, memory, args):
    """
    NVC-LLN Training Loop for one epoch.
    Integrates Contrastive Alignment (CA), Augmentation Consistency, and Sample Denoising (LLN).
    """
    loss_meter = AverageMeter()
    lln_loss_meter = AverageMeter()
    pos_loss_meter = AverageMeter()
    neg_loss_meter = AverageMeter()
    aug_loss_meter = AverageMeter()
    
    device = args.device if hasattr(args, 'device') else next(model.parameters()).device
    
    model.train()
    
    all_preds, all_targets, all_probs = [], [], []
    
    # Precompute mask for negative contrastive loss (batch x batch, zeros on diagonal)
    batch_size = args.batch_size if hasattr(args, 'batch_size') else target_train_loader.batch_size
    mask = torch.ones((batch_size, batch_size)).to(device)
    mask = mask - torch.diag_embed(torch.diag(mask))
    
    for i, data in enumerate(target_train_loader):
        if len(data) == 5:
            weak_img, strong_img, pl_dict, target, image_ids = data
            pseudo_labels = torch.stack([pl_dict[k] for k in pl_dict.keys()], dim=1) if isinstance(pl_dict, dict) else pl_dict
        else:
            weak_img, strong_img, target, image_ids = data
            # If no pseudo-labels are passed via dataloader, we can't do LLN loss against them.
            # Usually in this pipeline, pseudo-labels are updated periodically and passed in `pl_dict`
            pseudo_labels = None
            
        # Skip drop_last residual batches of size 1, which break batch normalization and CA metrics
        if weak_img.size(0) == 1:
            continue
            
        weak_img = weak_img.to(device)
        strong_img = strong_img.to(device)
        if pseudo_labels is not None:
            pseudo_labels = pseudo_labels.to(device)
            
        # ========================================================
        # Model Forward
        # ========================================================
        logits_weak, features_weak = model(weak_img, args)
        sigmoids_weak = torch.sigmoid(logits_weak[0])
        features_weak_norm = F.normalize(features_weak[0], p=2, dim=1)
        
        logits_strong, _ = model(strong_img, args)
        
        loss = torch.tensor(0.0).to(device)
        
        # ========================================================
        # 1. LLN Loss with Sample Denoising
        # ========================================================
        if pseudo_labels is not None and args.lln_coef > 0:
            # Multi-Label Binary Entropy: -(p*log(p) + (1-p)*log(1-p))
            # Max possible binary entropy for C classes is C * ln(2)
            p_clamp = torch.clamp(sigmoids_weak.detach().clone(), 1e-7, 1 - 1e-7)
            entropy = -(p_clamp * torch.log(p_clamp) + (1 - p_clamp) * torch.log(1 - p_clamp)).sum(dim=-1)
            
            # Normalizing weight: high entropy -> low weight
            import numpy as np
            bs_weight = 1.0 - (entropy / (args.num_classes * np.log(2)))
            bs_weight = bs_weight / (bs_weight.max() + 1e-7)
            
            # BCE without reduction so we can apply sample weights
            bce_unreduced = F.binary_cross_entropy_with_logits(logits_weak[0], pseudo_labels, reduction='none')
            # Mean across classes, then weighted mean across batch
            lln_loss = (bce_unreduced.mean(dim=-1) * bs_weight).mean()
            
            loss += lln_loss * args.lln_coef
            lln_loss_meter.update(lln_loss.item())
        else:
            # If no pseudo-labels provided or LLN is off, we just do a standard loss if needed or 0
            lln_loss = torch.tensor(0.0)
            lln_loss_meter.update(0.0)

        # ========================================================
        # 2. Contrastive Alignment (CA)
        # ========================================================
        if args.is_ca:
            with torch.no_grad():
                f_detach = features_weak_norm.detach().clone()
                indices = [memory.id_to_idx[img_id] for img_id in image_ids]
                
                # Smooth the score bank using EMA if smooth_ca > 0
                if args.smooth_ca > 0:
                    smooth_sigmoids = args.smooth_ca * memory.score_bank[indices] + (1 - args.smooth_ca) * sigmoids_weak.detach().clone()
                    memory.score_bank[indices] = smooth_sigmoids
                else:
                    memory.score_bank[indices] = sigmoids_weak.detach().clone()
                    
                memory.fea_bank[indices] = f_detach
                
                # Find Nearest Neighbors
                distance = f_detach @ memory.fea_bank.T
                # K+1 because the closest is always itself (index 0)
                _, idx_near = torch.topk(distance, dim=-1, largest=True, k=args.K + 1)
                idx_near = idx_near[:, 1:] # [B, K]
                score_near = memory.score_bank[idx_near] # [B, K, C]
            
            # Positive Loss (Neighbor matching)
            # BCE between current sigmoids and neighbor sigmoids
            # sigmoids_weak is [B, C]. Expand to [B, K, C]
            sigmoids_weak_un = sigmoids_weak.unsqueeze(1).expand(-1, args.K, -1)
            sigmoids_weak_un_clamp = torch.clamp(sigmoids_weak_un, 1e-7, 1 - 1e-7)
            score_near_clamp = torch.clamp(score_near, 1e-7, 1 - 1e-7)
            
            # bce(pred, target) = -target * log(pred) - (1-target) * log(1-pred)
            pos_bce = -(score_near_clamp * torch.log(sigmoids_weak_un_clamp) + (1 - score_near_clamp) * torch.log(1 - sigmoids_weak_un_clamp))
            pos_loss = pos_bce.mean() # Mean across all dimensions [B, K, C]
            loss += pos_loss
            pos_loss_meter.update(pos_loss.item())
            
            # Negative Loss (Dispersion)
            current_batch_size = sigmoids_weak.size(0)
            if current_batch_size == batch_size:
                current_mask = mask
            else:
                current_mask = torch.ones((current_batch_size, current_batch_size)).to(device)
                current_mask = current_mask - torch.diag_embed(torch.diag(current_mask))
                
            # L2 Normalize the sigmoids so that minimizing the dot product penalizes 
            # the cosine similarity (angle) rather than shrinking the magnitudes to 0!
            sig_norm = F.normalize(sigmoids_weak, p=2, dim=1)
            dot_neg = sig_norm @ sig_norm.T # [B, B]
            dot_neg = (dot_neg * current_mask).sum(-1) # [B]
            # Average by number of neighbors (B-1)
            neg_pred = (dot_neg / (current_mask.sum(-1) + 1e-7)).mean()
            
            neg_loss = neg_pred * args.alpha # alpha is the negative CA coef
            loss += neg_loss
            neg_loss_meter.update(neg_loss.item())

        # ========================================================
        # 3. Augmentation Consistency
        # ========================================================
        if args.is_data_aug:
            # Multi-Label Sharpening on weak view
            target_aug = torch.sigmoid(logits_weak[0].detach().clone() / args.data_aug_temp)
            
            # Consistency against strong view
            aug_loss = F.binary_cross_entropy_with_logits(logits_strong[0], target_aug)
            aug_loss = aug_loss * args.data_aug_coef
            loss += aug_loss
            aug_loss_meter.update(aug_loss.item())
            
        # ========================================================
        # Backward Pass
        # ========================================================
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        loss_meter.update(loss.item())
        
        # Tracking for metrics
        if target is not None:
            all_probs.append(sigmoids_weak.detach().cpu().numpy())
            all_preds.append((sigmoids_weak.detach().cpu().numpy() > 0.5).astype(int))
            all_targets.append(target.cpu().numpy())
        
        if i % 10 == 0:
            print(f"Epoch: [{epoch}][{i}/{len(target_train_loader)}]  "
                  f"Loss {loss_meter.val:.2f} ({loss_meter.avg:.2f})  "
                  f"LLN {lln_loss_meter.val:.2f} ({lln_loss_meter.avg:.2f})  "
                  f"Pos {pos_loss_meter.val:.2f} ({pos_loss_meter.avg:.2f})  "
                  f"Neg {neg_loss_meter.val:.2f} ({neg_loss_meter.avg:.2f})  "
                  f"Aug {aug_loss_meter.val:.2f} ({aug_loss_meter.avg:.2f})")
                  
    from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score
    import numpy as np
    
    if len(all_targets) > 0:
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
    else:
        mAP, precision_label, recall_label, f1_label = 0.0, 0.0, 0.0, 0.0
        precision_overall, recall_overall, f1_overall = 0.0, 0.0, 0.0
        
    print(f"NVC-LLN [Epoch {epoch}] - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f}")
                  
    # adapt_baseline.py expects at least 3 losses. We will return 5 matching our loss meters.
    # The first one is train_total_loss. The next two are used for wandb logging but the names
    # are hardcoded to 'train_im_loss' and 'train_bce_loss'. We'll just pass our custom losses.
    return {
        'mAP': mAP, 
        'precision_label': precision_label, 'recall_label': recall_label, 'f1_label': f1_label, 
        'precision_overall': precision_overall, 'recall_overall': recall_overall, 'f1_overall': f1_overall
    }, \
           [loss_meter.avg, lln_loss_meter.avg, pos_loss_meter.avg, neg_loss_meter.avg, aug_loss_meter.avg]

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
