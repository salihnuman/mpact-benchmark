import time

import torch
import torch.nn.functional as F

import numpy as np

from utils.utils import AverageMeter, ProgressMeter, accuracy, update_ema_variables
from sklearn.mixture import GaussianMixture

def multilabel_confidence_calculation(logits, probs, device, strategy='bce_loss'):
    """
    Calculates a confidence score for each sample in a multi-label batch.
    Higher score indicates higher confidence/cleaner sample.
    """
    if strategy == 'energy':
        # E_joint(x) = -sum_{c=1}^{C} log(1 + exp(f_c(x)))
        # Low energy indicates an easier sample.
        # To align with the descending sort (higher is better), we return -E_joint(x), which
        # is sum_{c=1}^{C} log(1 + exp(f_c(x))) or sum(softplus(logits)).
        softplus_sum = F.softplus(logits).sum(dim=1)
        return softplus_sum
    elif strategy == 'balanced_energy':
        # Split logits by model predictions (probs > 0.5) to balance active and inactive class energies.
        self_labels = (probs > 0.5).float()
        softplus_pos = F.softplus(logits)
        softplus_neg = F.softplus(-logits)
        
        pos_mask = (self_labels == 1.0)
        neg_mask = (self_labels == 0.0)
        
        pos_counts = pos_mask.sum(dim=1, keepdim=True).clamp(min=1)
        neg_counts = neg_mask.sum(dim=1, keepdim=True).clamp(min=1)
        
        e_pos = (softplus_pos * pos_mask.float()).sum(dim=1, keepdim=True) / pos_counts
        e_neg = (softplus_neg * neg_mask.float()).sum(dim=1, keepdim=True) / neg_counts
        
        has_pos = (pos_mask.sum(dim=1) > 0)
        has_neg = (neg_mask.sum(dim=1) > 0)
        
        balanced_confidence = 0.5 * (e_pos.squeeze(1) + e_neg.squeeze(1))
        balanced_confidence = torch.where(has_pos & ~has_neg, e_pos.squeeze(1), balanced_confidence)
        balanced_confidence = torch.where(~has_pos & has_neg, e_neg.squeeze(1), balanced_confidence)
        return balanced_confidence

    else:
        # Default 'bce_loss' strategy: Balanced Self-BCE loss
        # Low loss indicates an easier sample, so we return negative loss.
        self_labels = (probs > 0.5).float()
        elementwise_loss = F.binary_cross_entropy_with_logits(logits, self_labels, reduction='none')
        
        pos_mask = (self_labels == 1.0)
        neg_mask = (self_labels == 0.0)
        
        pos_counts = pos_mask.sum(dim=1, keepdim=True).clamp(min=1)
        neg_counts = neg_mask.sum(dim=1, keepdim=True).clamp(min=1)
        
        l_pos = (elementwise_loss * pos_mask.float()).sum(dim=1, keepdim=True) / pos_counts
        l_neg = (elementwise_loss * neg_mask.float()).sum(dim=1, keepdim=True) / neg_counts
        
        has_pos = (pos_mask.sum(dim=1) > 0)
        has_neg = (neg_mask.sum(dim=1) > 0)
        
        self_loss = 0.5 * (l_pos.squeeze(1) + l_neg.squeeze(1))
        self_loss = torch.where(has_pos & ~has_neg, l_pos.squeeze(1), self_loss)
        self_loss = torch.where(~has_pos & has_neg, torch.tensor(999.0, device=device), self_loss)
        return -self_loss

@torch.no_grad()
def recalibrate_classifier_bias(dataloader, model, ema_model, args, device, source_prior, original_bias, num_em_iters=10):
    """
    Corrects only the (frozen) classifier's bias; does not touch the encoder.

    Under source-free adaptation, the classifier's bias encodes the source domain's
    per-class label prior and cannot adapt once frozen. If the target domain's true
    label marginal differs from source (label shift), the frozen bias keeps predicting
    close to the source rate no matter how well the encoder adapts.

    This applies the classic EM prior-correction (Saerens et al., 2002): starting from
    the classifier reset to its original source-calibrated bias, it iteratively
    re-estimates the target's per-class marginal from the model's own predictions and
    shifts the bias by logit(target_estimate) - logit(source_prior), converging without
    ever using target labels. The correction is self-limiting: where source and target
    priors already match, the shift converges to ~0.

    The resulting bias is written to both the student and the EMA teacher (if present)
    so they stay in sync; otherwise the teacher's copy would drift back toward the
    student's uncalibrated bias on the next EMA update.
    """
    eval_model = ema_model.ema if ema_model is not None else model
    underlying_eval = eval_model.module if hasattr(eval_model, 'module') else eval_model
    underlying_eval.classifier.bias.data = original_bias.clone()

    eval_model.eval()
    all_logits = []
    for batch in dataloader:
        weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
        weak_img = weak_img.to(device)
        logits, _ = eval_model(weak_img, args)
        all_logits.append(logits[0].cpu())
    raw_logits = torch.cat(all_logits, dim=0).to(device)  # [N, C], computed with the reset (original) bias

    source_prior_clamped = source_prior.clamp(1e-4, 1 - 1e-4)
    source_logit = torch.logit(source_prior_clamped)

    shift = torch.zeros_like(source_prior)
    target_prior_est = source_prior_clamped
    for _ in range(num_em_iters):
        adjusted_probs = torch.sigmoid(raw_logits + shift)
        target_prior_est = adjusted_probs.mean(dim=0).clamp(1e-4, 1 - 1e-4)
        shift = torch.logit(target_prior_est) - source_logit

    new_bias = (original_bias + shift).clone()
    underlying_eval.classifier.bias.data = new_bias.clone()

    underlying_model = model.module if hasattr(model, 'module') else model
    underlying_model.classifier.bias.data = new_bias.clone()

    print(f"[Prior Recalibration] estimated target prior={target_prior_est.cpu().numpy().round(3)} | "
          f"shift={shift.cpu().numpy().round(3)}")


@torch.no_grad()
def log_prototype_agreement_diagnostics(dataloader, model, args, device, class_centers, epoch):
    """
    Read-only diagnostic, no effect on training/masks/pseudo-labels.

    Measures how well prototype-feature cosine similarity discriminates:
    1. the classifier's own pseudo-labels (AUC vs classifier), and
    2. ground-truth labels (AUC vs ground truth),
    per class, averaged across classes with both a positive and a negative sample.

    Used to check whether prototype similarity carries signal independent of the
    classifier, or whether apparent agreement is just the contrastive loss pulling
    features toward the label the classifier already assigned.
    """
    from sklearn.metrics import roc_auc_score

    prev_selected_video_list = list(dataloader.dataset.selected_video_list)
    dataloader.dataset._update_video_list(select_all=True)

    model.eval()
    all_probs = []
    all_features = []
    all_gt = []

    for batch in dataloader:
        weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
        weak_img = weak_img.to(device)
        logits, features = model(weak_img, args)
        all_probs.append(torch.sigmoid(logits[0]).cpu())
        all_features.append(features[0].cpu())
        all_gt.append(orig_target)

    probs_all = torch.cat(all_probs, dim=0)
    features_all = torch.cat(all_features, dim=0)
    gt_all = torch.cat(all_gt, dim=0).numpy()

    feat_norm = F.normalize(features_all.to(device), p=2, dim=1)
    centers_norm = F.normalize(class_centers, p=2, dim=1)
    sim_matrix = torch.matmul(feat_norm, centers_norm.t()).cpu().numpy()

    classifier_labels = (probs_all > 0.5).float().numpy()

    aucs_vs_classifier, aucs_vs_gt = [], []
    C = sim_matrix.shape[1]
    for c in range(C):
        if len(np.unique(classifier_labels[:, c])) > 1:
            aucs_vs_classifier.append(roc_auc_score(classifier_labels[:, c], sim_matrix[:, c]))
        if len(np.unique(gt_all[:, c])) > 1:
            aucs_vs_gt.append(roc_auc_score(gt_all[:, c], sim_matrix[:, c]))

    auc_vs_classifier = float(np.mean(aucs_vs_classifier)) if aucs_vs_classifier else float('nan')
    auc_vs_gt = float(np.mean(aucs_vs_gt)) if aucs_vs_gt else float('nan')

    print(f"[Prototype Diagnostic] epoch={epoch} | "
          f"AUC(sim vs classifier pseudo-label)={auc_vs_classifier:.4f} ({len(aucs_vs_classifier)}/{C} classes) | "
          f"AUC(sim vs ground truth)={auc_vs_gt:.4f} ({len(aucs_vs_gt)}/{C} classes)")

    # Read-only: restore whatever sample selection was active before this diagnostic ran.
    dataloader.dataset.selected_video_list = prev_selected_video_list


@torch.no_grad()
def compute_uncertainty_weights(dataloader, model, args, device, class_centers, alpha=1.0):
    """
    Compute per-label uncertainty weights using prototype-feature similarity.
    Instead of binary filtering, this produces continuous weights in [0, 1] that
    modulate the SBCE loss per label per sample.
    
    Weight computation:
    1. cosine_sim(feature, prototype) for each class
    2. Align confidence direction: positives use sim, negatives use -sim
    3. Min-max normalize per class -> [0, 1]
    4. Power smoothing: weight^alpha

    Stores float-valued weights in dataset.selected_labels_mask_dict.
    """
    model.eval()
    all_image_ids = []
    all_probs = []
    all_features = []

    for batch_idx, batch in enumerate(dataloader):
        weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
        weak_img = weak_img.to(device)
        logits, features = model(weak_img, args)
        probs = torch.sigmoid(logits[0])
        all_image_ids.extend(image_ids)
        all_probs.append(probs.cpu())
        all_features.append(features[0].cpu())

    probs_all = torch.cat(all_probs, dim=0)         # [N, C]
    features_all = torch.cat(all_features, dim=0)    # [N, D]
    N, C = probs_all.shape

    # 1. Cosine similarity to each prototype
    feat_norm = F.normalize(features_all.to(device), p=2, dim=1)      # [N, D]
    centers_norm = F.normalize(class_centers, p=2, dim=1)              # [C, D]
    sim_matrix = torch.matmul(feat_norm, centers_norm.t())             # [N, C]

    predicted_labels = (probs_all.to(device) > 0.5).float()            # [N, C]
    
    # 2. Stratified normalization (positives and negatives separately)
    weights = torch.zeros(N, C, device=device)
    for c in range(C):
        pos_idx = (predicted_labels[:, c] == 1).nonzero(as_tuple=True)[0]
        neg_idx = (predicted_labels[:, c] == 0).nonzero(as_tuple=True)[0]
        
        if len(pos_idx) > 0:
            pos_sim = sim_matrix[pos_idx, c]  # high sim = confident positive
            p_min, p_max = pos_sim.min(), pos_sim.max()
            weights[pos_idx, c] = ((pos_sim - p_min) / (p_max - p_min + 1e-8)) ** alpha
        
        if len(neg_idx) > 0:
            neg_sim = -sim_matrix[neg_idx, c]  # flip: low sim = confident negative
            n_min, n_max = neg_sim.min(), neg_sim.max()
            weights[neg_idx, c] = ((neg_sim - n_min) / (n_max - n_min + 1e-8)) ** alpha

    # 5. Store as mask dict (same format as label-wise filtering)
    weights_np = weights.cpu().numpy()
    selected_labels_mask_dict = {}
    for i in range(N):
        selected_labels_mask_dict[all_image_ids[i]] = weights_np[i]
    dataloader.dataset.selected_labels_mask_dict = selected_labels_mask_dict

    # 6. Update pseudo-labels from the clean forward pass (no prototype influence)
    if args.distillation:
        teacher_pseudo_all = probs_all.detach()
    else:
        teacher_pseudo_all = (probs_all > args.teacher_threshold).float()

    updated_pseudo_dict = {}
    for i in range(N):
        updated_pseudo_dict[all_image_ids[i]] = teacher_pseudo_all[i].numpy()

    dataloader.dataset.selected_sample_dict = {img_id: 1 for img_id in all_image_ids}
    dataloader.dataset._update_video_list(select_all=True)
    dataloader.dataset._update_pseudo_labels(updated_pseudo_dict)

    # Stats
    print(f"[Uncertainty Weighting] alpha={alpha:.2f} | "
          f"Weight stats: mean={weights.mean():.4f}, min={weights.min():.4f}, max={weights.max():.4f}")


@torch.no_grad()
def sample_selection_step_multilabel(dataloader, model, args, device, r = 0.8, class_centers = None):
    model.eval()
    confidence_dict = {}
    updated_pseudo_dict = {}
    
    if args.filter_strategy == 'label_energy':
        all_image_ids = []
        all_logits = []
        all_probs = []
        
        model.eval()
        for batch_idx, batch in enumerate(dataloader):
            weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
            weak_img = weak_img.to(device)
            
            logits, _ = model(weak_img, args)
            logits = logits[0]
            probs = torch.sigmoid(logits)
            
            all_image_ids.extend(image_ids)
            all_logits.append(logits.cpu())
            all_probs.append(probs.cpu())
            
        logits_all = torch.cat(all_logits, dim=0) # Shape: [N, C]
        probs_all = torch.cat(all_probs, dim=0)   # Shape: [N, C]
        N = logits_all.shape[0]
        
        # Calculate class-wise positive and negative softplus energy
        self_labels = (probs_all > 0.5).float()
        softplus_pos = F.softplus(logits_all)
        softplus_neg = F.softplus(-logits_all)
        
        # Score is pos softplus for predicted positive, neg softplus for predicted negative
        S = torch.where(self_labels == 1.0, softplus_pos, softplus_neg) # Shape: [N, C]
        
        C = S.shape[1]
        k_col = min(N, max(1, int(round(r * N))))
        _, sorted_indices = torch.sort(S, dim=0, descending=True)
        mask = torch.zeros_like(S)
        for c in range(C):
            top_k_indices = sorted_indices[:k_col, c]
            mask[top_k_indices, c] = 1.0
            
        # Save mask dict to dataset
        mask_np = mask.cpu().numpy()
        selected_labels_mask_dict = {}
        for i in range(N):
            selected_labels_mask_dict[all_image_ids[i]] = mask_np[i]
        dataloader.dataset.selected_labels_mask_dict = selected_labels_mask_dict
        
        if args.distillation:
            teacher_pseudo_all = probs_all.detach()
        else:
            teacher_pseudo_all = (probs_all > args.teacher_threshold).float()
            
        updated_pseudo_dict = {}
        for i in range(N):
            updated_pseudo_dict[all_image_ids[i]] = teacher_pseudo_all[i].cpu().numpy()
            
        # Set all samples to active
        dataloader.dataset.selected_sample_dict = {img_id: 1 for img_id in all_image_ids}
        dataloader.dataset._update_video_list(select_all=True)
        dataloader.dataset._update_pseudo_labels(updated_pseudo_dict)
        
        print(f"[Epoch-level Selection] Label-wise Energy completed. Kept top {k_col}/{N} samples per class.")
        return
        
    elif args.filter_strategy in ['prototype_based', 'label_prototype_based']:
        assert class_centers is not None, "class_centers must be provided for prototype-based filtering"
        all_image_ids = []
        all_probs = []
        all_features = []
        
        model.eval()
        for batch_idx, batch in enumerate(dataloader):
            weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
            weak_img = weak_img.to(device)
            
            logits, features = model(weak_img, args)
            logits = logits[0]
            feat = features[0]
            probs = torch.sigmoid(logits)
            
            all_image_ids.extend(image_ids)
            all_probs.append(probs.cpu())
            all_features.append(feat.cpu())
            
        probs_all = torch.cat(all_probs, dim=0) # Shape: [N, C]
        features_all = torch.cat(all_features, dim=0) # Shape: [N, D]
        N = probs_all.shape[0]
        
        if args.filter_strategy == 'label_prototype_based':
            # Normalize features and class centers
            feat_norm = F.normalize(features_all.to(device), p=2, dim=1) # Shape: [N, D]
            centers_norm = F.normalize(class_centers, p=2, dim=1) # Shape: [C, D]
            
            # Cosine similarity matrix: Shape [N, C]
            sim_matrix = torch.matmul(feat_norm, centers_norm.t())
            
            # Self labels from model predictions: Shape [N, C]
            self_labels = (probs_all.to(device) > 0.5).float()
            
            # Stratified selection: select top-r% from positives and negatives
            # separately per class. This ensures:
            #   - Quality control within each group (removes false positives with low sim,
            #     removes false negatives with high sim)
            #   - Preserves the model's positive/negative ratio per class
            C = sim_matrix.shape[1]
            mask = torch.zeros(N, C, device=sim_matrix.device)
            total_pos_kept, total_neg_kept = 0, 0
            
            for c in range(C):
                pos_idx = (self_labels[:, c] == 1).nonzero(as_tuple=True)[0]
                neg_idx = (self_labels[:, c] == 0).nonzero(as_tuple=True)[0]
                
                # Among positives: keep top r% by sim (high sim = confident positive)
                if len(pos_idx) > 0:
                    k_pos = max(1, int(round(r * len(pos_idx))))
                    _, top_pos = torch.topk(sim_matrix[pos_idx, c], k_pos)
                    mask[pos_idx[top_pos], c] = 1.0
                    total_pos_kept += k_pos
                
                # Among negatives: keep top r% by -sim (low sim = confident negative)
                if len(neg_idx) > 0:
                    k_neg = max(1, int(round(r * len(neg_idx))))
                    _, top_neg = torch.topk(-sim_matrix[neg_idx, c], k_neg)
                    mask[neg_idx[top_neg], c] = 1.0
                    total_neg_kept += k_neg
                
            # Save mask dict to dataset
            mask_np = mask.cpu().numpy()
            selected_labels_mask_dict = {}
            for i in range(N):
                selected_labels_mask_dict[all_image_ids[i]] = mask_np[i]
            dataloader.dataset.selected_labels_mask_dict = selected_labels_mask_dict
            
            if args.distillation:
                teacher_pseudo_all = probs_all.detach()
            else:
                teacher_pseudo_all = (probs_all > args.teacher_threshold).float()
                
            updated_pseudo_dict = {}
            for i in range(N):
                updated_pseudo_dict[all_image_ids[i]] = teacher_pseudo_all[i].numpy()
                
            # Set all samples to active (label-wise selection keeps all samples)
            dataloader.dataset.selected_sample_dict = {img_id: 1 for img_id in all_image_ids}
            dataloader.dataset._update_video_list(select_all=True)
            dataloader.dataset._update_pseudo_labels(updated_pseudo_dict)
            
            print(f"[Epoch-level Selection] Stratified Prototype selection completed. "
                  f"Kept {total_pos_kept} pos + {total_neg_kept} neg labels across {C} classes (r={r:.2f}).")
            return
            
        else: # prototype_based (instance-wise)
            probs_dev = probs_all.to(device)
            ideal_pos = torch.matmul(probs_dev, class_centers) / (probs_dev.sum(dim=1, keepdim=True) + 1e-8)
            
            feat_dev = features_all.to(device)
            self_confidence_all = F.cosine_similarity(feat_dev, ideal_pos, dim=1) # Shape: [N]
            
            if args.distillation:
                teacher_pseudo_all = probs_all.detach()
            else:
                teacher_pseudo_all = (probs_all > args.teacher_threshold).float()
                
            for i in range(N):
                confidence_dict[all_image_ids[i]] = self_confidence_all[i].item()
                updated_pseudo_dict[all_image_ids[i]] = teacher_pseudo_all[i].numpy()
                
    elif args.filter_strategy in ['mc_dropout_ups_normalized', 'label_mc_dropout_ups']:
        all_image_ids = []
        all_mean_probs = []
        all_var_probs = []
        
        # Ensure model is in eval mode but the dropout layer itself is in training mode
        model.eval()
        if hasattr(model, 'module'):
            model.module.dropout.train()
        else:
            model.dropout.train()
            
        T = 8 # Number of Monte Carlo passes
        for batch_idx, batch in enumerate(dataloader):
            weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
            weak_img = weak_img.to(device)
            
            probs_list = []
            for t in range(T):
                logits_t, _ = model(weak_img, args)
                probs_t = torch.sigmoid(logits_t[0])
                probs_list.append(probs_t.unsqueeze(0)) # Shape: [1, B, C]
                
            # Shape: [T, B, C]
            probs_tensor = torch.cat(probs_list, dim=0)
            
            mean_probs = probs_tensor.mean(dim=0) # Shape: [B, C]
            var_probs = torch.var(probs_tensor, dim=0, unbiased=True) # Shape: [B, C]
            
            all_image_ids.extend(image_ids)
            all_mean_probs.append(mean_probs)
            all_var_probs.append(var_probs)
            
        # Compute mean and variance over the entire dataset
        mean_probs_all = torch.cat(all_mean_probs, dim=0) # Shape: [N, C]
        var_probs_all = torch.cat(all_var_probs, dim=0)   # Shape: [N, C]
        N = mean_probs_all.shape[0]
        
        # Generate pseudo-labels from a single clean forward pass (no dropout)
        # MC dropout is only used for confidence estimation, not pseudo-label generation
        model.eval()
        all_clean_probs = []
        clean_image_ids = []
        for batch_idx, batch in enumerate(dataloader):
            weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
            weak_img = weak_img.to(device)
            with torch.no_grad():
                logits, _ = model(weak_img, args)
                probs = torch.sigmoid(logits[0])
            all_clean_probs.append(probs.cpu())
            clean_image_ids.extend(image_ids)
        clean_probs_all = torch.cat(all_clean_probs, dim=0) # Shape: [N, C]
        
        if args.distillation:
            teacher_pseudo_all = clean_probs_all.detach()
        else:
            teacher_pseudo_all = (clean_probs_all > args.teacher_threshold).float()
            
        updated_pseudo_dict = {}
        for i in range(len(clean_image_ids)):
            updated_pseudo_dict[clean_image_ids[i]] = teacher_pseudo_all[i].numpy()
            
        if args.filter_strategy == 'label_mc_dropout_ups':
            # Calculate decisiveness and stability column-wise for label-wise selection
            decisiveness = torch.abs(mean_probs_all - 0.5)
            stability = 0.25 - var_probs_all
            S = decisiveness * stability # Shape: [N, C]
            
            C = S.shape[1]
            k_col = min(N, max(1, int(round(r * N))))
            _, sorted_indices = torch.sort(S, dim=0, descending=True)
            mask = torch.zeros_like(S)
            for c in range(C):
                top_k_indices = sorted_indices[:k_col, c]
                mask[top_k_indices, c] = 1.0
                
            # Save mask dict to dataset
            mask_np = mask.cpu().numpy()
            selected_labels_mask_dict = {}
            for i in range(N):
                selected_labels_mask_dict[all_image_ids[i]] = mask_np[i]
            dataloader.dataset.selected_labels_mask_dict = selected_labels_mask_dict
            
            # Set all samples to active (label-wise selection keeps all samples)
            dataloader.dataset.selected_sample_dict = {img_id: 1 for img_id in all_image_ids}
            dataloader.dataset._update_video_list(select_all=True)
            dataloader.dataset._update_pseudo_labels(updated_pseudo_dict)
            
            print(f"[Epoch-level Selection] Label-wise selection completed. Kept top {k_col}/{N} samples per class.")
            return
            
        else: # mc_dropout_ups_normalized
            # Min-max normalization class-wise
            var_min = var_probs_all.min(dim=0, keepdim=True)[0] # Shape: [1, C]
            var_max = var_probs_all.max(dim=0, keepdim=True)[0] # Shape: [1, C]
            normalized_var = (var_probs_all - var_min) / (var_max - var_min + 1e-8)
            
            # Confidence(x) = 1/C * sum_{c=1}^C (|p_c - 0.5| * (1 - normalized_var_c))
            decisiveness = torch.abs(mean_probs_all - 0.5)
            stability = 1.0 - normalized_var
            self_confidence_all = (decisiveness * stability).mean(dim=1)
            
            for i in range(len(all_image_ids)):
                confidence_dict[all_image_ids[i]] = self_confidence_all[i].item()
            
    else:
        for batch_idx, batch in enumerate(dataloader):
            weak_img, strong_img, pseudo_target, orig_target, image_ids = batch
            weak_img = weak_img.to(device)
    
            if args.filter_strategy in ['mc_dropout', 'mc_dropout_ups']:
                # Ensure model is in eval mode but the dropout layer itself is in training mode
                model.eval()
                if hasattr(model, 'module'):
                    model.module.dropout.train()
                else:
                    model.dropout.train()
                    
                T = 8 # Number of Monte Carlo passes
                probs_list = []
                
                for t in range(T):
                    logits_t, _ = model(weak_img, args)
                    probs_t = torch.sigmoid(logits_t[0])
                    probs_list.append(probs_t.unsqueeze(0)) # Shape: [1, B, C]
                    
                # Shape: [T, B, C]
                probs_tensor = torch.cat(probs_list, dim=0)
                
                # Compute mean and variance over T passes
                mean_probs = probs_tensor.mean(dim=0) # Shape: [B, C]
                var_probs = torch.var(probs_tensor, dim=0, unbiased=True) # Shape: [B, C]
                
                if args.filter_strategy == 'mc_dropout':
                    # Instance difficulty: average variance over all classes
                    # Shape: [B]
                    difficulty = var_probs.mean(dim=1)
                    # Confidence is negative difficulty (lower variance -> higher confidence)
                    self_confidence = -difficulty
                else:
                    # Confidence(x) = 1/C * sum_{c=1}^C (|p_c - 0.5| * (0.25 - var_c))
                    # Shape: [B]
                    decisiveness = torch.abs(mean_probs - 0.5)
                    stability = 0.25 - var_probs
                    self_confidence = (decisiveness * stability).mean(dim=1)
                
                # MC dropout is only used for confidence, not pseudo-labels
            else:
                logits, _ = model(weak_img, args)
                logits = logits[0]
                probs = torch.sigmoid(logits)
    
                # Calculate sample confidence using the selected modular strategy
                self_confidence = multilabel_confidence_calculation(logits, probs, device, strategy=args.filter_strategy)
    
            # Generate pseudo-labels from a single clean forward pass (no dropout)
            model.eval()  # Reset to eval mode to disable dropout
            with torch.no_grad():
                clean_logits, _ = model(weak_img, args)
                clean_probs = torch.sigmoid(clean_logits[0])
            if args.distillation:
                teacher_pseudo = clean_probs.detach()
            else:
                teacher_pseudo = (clean_probs > args.teacher_threshold).float()
    
            for i in range(self_confidence.size(0)):
                confidence_dict[image_ids[i]] = self_confidence[i].item()
                updated_pseudo_dict[image_ids[i]] = teacher_pseudo[i].cpu().numpy()

    N_total = len(confidence_dict)
    k = min(N_total, max(1, int(round(r * N_total))))
    
    # Sort descending to get the highest confidence samples first
    sorted_keys = sorted(confidence_dict.keys(), key=lambda x: confidence_dict[x], reverse=True)
    
    selected_sample_dict = {}
    for idx, key in enumerate(sorted_keys):
        if idx < k:
            selected_sample_dict[key] = 1
        else:
            selected_sample_dict[key] = 0

    dataloader.dataset.selected_sample_dict = selected_sample_dict
    dataloader.dataset._update_video_list(select_all=False)
    dataloader.dataset._update_pseudo_labels(updated_pseudo_dict)

    print(f"[Epoch-level Selection] Selected {k} / {N_total} samples (ratio={r})")



@torch.no_grad()
def sample_selection_step_teacher_student(dataloader, model, args, device, r = 0.8):
    loss_dict = {}
    pseudo_dict = {}
    orig_target_dict = {}
    selected_sample_dict = {} # stores the flag for the selected samples 
    updated_pseudo_dict = {}


    for batch_idx, batch in enumerate(dataloader):

        weak_img, strong_img, pseudo_target, orig_target, _ = batch
        weak_img, strong_img, pseudo_target, orig_target = weak_img.to(device), strong_img.to(device), pseudo_target.to(device), orig_target.to(device)

        logits, _ = model.ema(weak_img, args)

        total_loss = F.cross_entropy(logits[0], pseudo_target, reduction = 'none')
        predictions = torch.argmax(logits[0], dim = 1)

        for i in range(total_loss.size(0)):
            loss_dict[batch[-1][i]] = total_loss[i].item()
            updated_pseudo_dict[batch[-1][i]] = predictions[i].item()
            pseudo_dict[batch[-1][i]] = pseudo_target[i].item()
            orig_target_dict[batch[-1][i]] = orig_target[i].item()

    for cls_idx in range(args.num_classes):

        # select the images with a particulare cls_idx values
        cls_images = [key for key, value in updated_pseudo_dict.items() if value == cls_idx]

        # get the loss values of the images of a particular class
        loss_values = [loss_dict[img] for img in cls_images]

        # define r% percentile samples having low loss values as clean samples
        if len(loss_values) > 0:
            clean_samples = np.where(loss_values <= np.percentile(loss_values, r * 100))[0]
            for img in cls_images:
                if cls_images.index(img) in clean_samples:
                    selected_sample_dict[img] = 1
                else:
                    selected_sample_dict[img] = 0

    
    # ask dataloader to load only clean samples, ignoring the others
    dataloader.dataset.selected_sample_dict = selected_sample_dict
    dataloader.dataset._update_video_list(select_all = False)
    dataloader.dataset._update_pseudo_labels(updated_pseudo_dict)
    
    # this is just to evaluate quality of the selected clean samples
    pseudo_target_list = []
    orig_target_list = []
    updated_pseudo_target_list = []
    for img in list(pseudo_dict.keys()):
        if selected_sample_dict[img] == 1:
            pseudo_target_list.append(pseudo_dict[img])
            updated_pseudo_target_list.append(updated_pseudo_dict[img])
            orig_target_list.append(orig_target_dict[img])    

    accuracy = sum(1 for x,y in zip(pseudo_target_list, orig_target_list) if x == y) / float(len(pseudo_target_list))
    updated_accuracy = sum(1 for x,y in zip(updated_pseudo_target_list, orig_target_list) if x == y) / float(len(updated_pseudo_target_list))
    if args.adaptation_mode == 'SLT':
        print("[r = {}] SLT selected {} samples with {:.4f}% accuracy new PLs".format(r, len(updated_pseudo_target_list), updated_accuracy * 100))    
    
@torch.no_grad()
def sample_selection_step(dataloader, model, args, device, r = 0.8):
    model.eval()
    loss_dict = {}
    pseudo_dict = {}
    orig_target_dict = {}
    selected_sample_dict = {} # stores the flag for the selected samples 
    
    for batch_idx, batch in enumerate(dataloader):

        weak_img, strong_img, pseudo_target, orig_target, _ = batch
        weak_img, pseudo_target, orig_target = weak_img.to(device), pseudo_target.to(device), orig_target.to(device)

        logits, _ = model(weak_img, args)

        total_loss = F.cross_entropy(logits[0], pseudo_target, reduction = 'none')

        for i in range(total_loss.size(0)):
            loss_dict[batch[-1][i]] = total_loss[i].item()
            pseudo_dict[batch[-1][i]] = pseudo_target[i].item()
            orig_target_dict[batch[-1][i]] = orig_target[i].item()

    for cls_idx in range(args.num_classes):

        # select the images with a particulare cls_idx values
        cls_images = [key for key, value in pseudo_dict.items() if value == cls_idx]

        # get the loss values of the images of a particular class
        loss_values = [loss_dict[img] for img in cls_images]
       
        # define r% percentile samples having low loss values as clean samples
        if len(loss_values) > 0:
            clean_samples = np.where(loss_values <= np.percentile(loss_values, r * 100))[0]

            # for clean samples, update the dict
            for img in cls_images:
                if cls_images.index(img) in clean_samples:
                    selected_sample_dict[img] = 1
                else:
                    selected_sample_dict[img] = 0

    
    # ask dataloader to load only clean samples, ignoring the others
    dataloader.dataset.selected_sample_dict = selected_sample_dict
    dataloader.dataset._update_video_list(select_all = False)
    
    
    # this is just to evaluate quality of the selected clean samples
    pseudo_target_list = []
    orig_target_list = []
    updated_pseudo_target_list = []
    for img in list(pseudo_dict.keys()):
        if selected_sample_dict[img] == 1:
            pseudo_target_list.append(pseudo_dict[img])
            orig_target_list.append(orig_target_dict[img])    

    accuracy = sum(1 for x,y in zip(pseudo_target_list, orig_target_list) if x == y) / float(len(pseudo_target_list))
    
    if args.adaptation_mode == 'SLT':
        print("[r = {}] SLT selected {} samples with {:.4f}% accuracy".format(r, len(pseudo_target_list), accuracy * 100))
    

def train_one_epoch(data_loader, model, ema_model, criterion_sbce, criterion_proto_ce, criterion_contrastive, criterion_im, optimizer, epoch, args, device, class_centers):
    batch_time = AverageMeter('Time', ':1.2f')
    data_time = AverageMeter('Data', ':1.2f')
    loss_meter = AverageMeter('Loss', ':1.2f')
    loss_sbce_meter = AverageMeter('SBCE', ':1.2f')
    loss_proto_ce_meter = AverageMeter('ProtoCE', ':1.2f')
    loss_contrastive_meter = AverageMeter('ProtoContra', ':1.2f')
    loss_im_meter = AverageMeter('IMLoss', ':1.2f')
    
    progress = ProgressMeter(len(data_loader), [
        batch_time, data_time, loss_meter, loss_sbce_meter, loss_proto_ce_meter, loss_contrastive_meter, loss_im_meter
    ], prefix="Epoch: [{}]".format(epoch))

    model.train()
    end = time.time()
    
    all_preds = []
    all_targets = []
    all_probs = []
    all_teacher_pseudo = []

    for batch_idx, batch in enumerate(data_loader):
        data_time.update(time.time() - end)

        weak_img, strong_img, static_pseudo_target, orig_target, image_ids = batch
        weak_img, strong_img, static_pseudo_target, orig_target = weak_img.to(device), strong_img.to(device), static_pseudo_target.to(device), orig_target.to(device)

        # Retrieve label mask/weights if label-wise filtering or uncertainty weighting is enabled
        if getattr(args, 'uncertainty_weighting', False) or getattr(args, 'filter_strategy', '').startswith('label_'):
            batch_masks = []
            for img_id in image_ids:
                if hasattr(data_loader.dataset, 'selected_labels_mask_dict') and img_id in data_loader.dataset.selected_labels_mask_dict:
                    batch_masks.append(torch.from_numpy(data_loader.dataset.selected_labels_mask_dict[img_id]))
                else:
                    batch_masks.append(torch.ones(args.num_classes))
            batch_masks = torch.stack(batch_masks).to(device)
        else:
            batch_masks = None

        # -------------------------------------------------------------
        # 1. USE STATIC PSEUDO-LABELS FROM DATASET
        # -------------------------------------------------------------
        pseudo_target = static_pseudo_target
        if args.distillation:
            # If distillation is enabled, target contains soft probabilities;
            # we threshold them here just for metric tracking
            hard_pseudo_target_for_metrics = (static_pseudo_target > args.teacher_threshold).float()
        else:
            hard_pseudo_target_for_metrics = static_pseudo_target
            
        # -------------------------------------------------------------
        # 2. TRAIN STUDENT
        # -------------------------------------------------------------
        if args.use_ema:
            # Student processes the heavily augmented image
            logits, features = model(strong_img, args)
        else:
            logits, features = model(weak_img, args)

        # 1. SBCE Loss
        loss_sbce = criterion_sbce(logits[0], pseudo_target, mask=batch_masks)
        
        # 2. Prototype CE Loss
        if getattr(args, 'static_prototypes', False):
            loss_proto_ce = torch.tensor(0.0, device=device)
        else:
            classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
            proto_logits = classifier(class_centers)
            proto_targets = torch.eye(args.num_classes, device=device)
            loss_proto_ce = criterion_proto_ce(proto_logits, proto_targets)
        
        # 3. Prototype Contrastive Loss
        loss_contrastive = criterion_contrastive(class_centers, features[0], pseudo_target)
        
        # 4. Information Maximization Loss
        loss_im = criterion_im(logits[0])
        
        # Total Loss
        w_proto_ce = 0.0 if getattr(args, 'static_prototypes', False) else args.weight_proto_ce
        loss = args.weight_sbce * loss_sbce + w_proto_ce * loss_proto_ce + args.weight_contrastive * loss_contrastive + args.weight_im * loss_im
        
        loss_meter.update(loss.item())
        loss_sbce_meter.update(loss_sbce.item())
        loss_proto_ce_meter.update(loss_proto_ce.item())
        loss_contrastive_meter.update(loss_contrastive.item())
        loss_im_meter.update(loss_im.item())
        
        probs = torch.sigmoid(logits[0])
        preds = (probs > 0.5).int()

        all_probs.append(probs.detach().cpu().numpy())
        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(orig_target.detach().cpu().numpy())
        all_teacher_pseudo.append(hard_pseudo_target_for_metrics.detach().cpu().numpy())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if args.use_ema:
            ema_model.update(model)

        if batch_idx % args.print_freq == 0:
            progress.display(batch_idx)

    import numpy as np
    from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score

    y_true = np.vstack(all_targets)
    y_prob = np.vstack(all_probs)
    y_pred = np.vstack(all_preds)
    y_teacher_pseudo = np.vstack(all_teacher_pseudo)

    # Filter out classes with no positive annotations in y_true to avoid NaN metrics
    valid_cols = np.any(y_true == 1, axis=0)
    if not np.all(valid_cols):
        y_true_filtered = y_true[:, valid_cols]
        y_prob_filtered = y_prob[:, valid_cols]
        y_pred_filtered = y_pred[:, valid_cols]
        y_teacher_pseudo_filtered = y_teacher_pseudo[:, valid_cols]
    else:
        y_true_filtered = y_true
        y_prob_filtered = y_prob
        y_pred_filtered = y_pred
        y_teacher_pseudo_filtered = y_teacher_pseudo

    mAP = average_precision_score(y_true_filtered, y_prob_filtered, average='macro') * 100
    
    precision_label = precision_score(y_true_filtered, y_pred_filtered, average='macro', zero_division=0) * 100
    recall_label = recall_score(y_true_filtered, y_pred_filtered, average='macro', zero_division=0) * 100
    f1_label = f1_score(y_true_filtered, y_pred_filtered, average='macro', zero_division=0) * 100
    
    precision_overall = precision_score(y_true_filtered, y_pred_filtered, average='micro', zero_division=0) * 100
    recall_overall = recall_score(y_true_filtered, y_pred_filtered, average='micro', zero_division=0) * 100
    f1_overall = f1_score(y_true_filtered, y_pred_filtered, average='micro', zero_division=0) * 100
    
    teacher_pseudo_f1_label = f1_score(y_true_filtered, y_teacher_pseudo_filtered, average='macro', zero_division=0) * 100
    teacher_pseudo_f1_overall = f1_score(y_true_filtered, y_teacher_pseudo_filtered, average='micro', zero_division=0) * 100

    print(f"Adaptation [Epoch {epoch}] - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f} | Pseudo-F1 Label: {teacher_pseudo_f1_label:.4f}, Pseudo-F1 Overall: {teacher_pseudo_f1_overall:.4f}")

    return {
        'mAP': mAP, 
        'precision_label': precision_label, 'recall_label': recall_label, 'f1_label': f1_label, 
        'precision_overall': precision_overall, 'recall_overall': recall_overall, 'f1_overall': f1_overall,
        'teacher_pseudo_f1_label': teacher_pseudo_f1_label, 'teacher_pseudo_f1_overall': teacher_pseudo_f1_overall
    }, [loss_meter.avg, loss_sbce_meter.avg, loss_proto_ce_meter.avg, loss_contrastive_meter.avg, loss_im_meter.avg]

@torch.no_grad()
def init_class_centers(dataloader, model, args, device, threshold=0.5, momentum=0.8):                   # Thresholding is important since if a batch has no instances of class i, c_i would be updated by noise without thresholding
    model.eval()
    
    # Store global centers: shape (num_classes, feature_dim)
    centers = None
    
    for batch_idx, batch in enumerate(dataloader):
        weak_img = batch[0].to(device)
        
        logits, features = model(weak_img, args)
        pred_logits = logits[0]
        feat = features[0] # Shape: (B, D)
        
        probs = torch.sigmoid(pred_logits) # Shape: (B, C)
        
        if centers is None:
            centers = torch.zeros((args.num_classes, feat.shape[1]), device=device)
            initialized = torch.zeros(args.num_classes, dtype=torch.bool, device=device)
        
        # Calculate centers per class
        for k in range(args.num_classes):
            class_probs = probs[:, k]
            
            # 1. Thresholding
            confident_mask = class_probs > threshold
            
            if confident_mask.sum() > 0:
                # 2. Get features and weights of confident samples
                conf_features = feat[confident_mask]
                conf_weights = class_probs[confident_mask]
                
                # 3. Weighted mean for batch center c'_k
                conf_weights = conf_weights / conf_weights.sum() # Normalize weights
                c_k_batch = torch.sum(conf_weights.unsqueeze(1) * conf_features, dim=0)
                
                # 4. EMA Update
                if not initialized[k]:
                    centers[k] = c_k_batch
                    initialized[k] = True
                else:
                    centers[k] = momentum * centers[k] + (1 - momentum) * c_k_batch

    return centers

@torch.no_grad()
def init_class_centers_cpd_faithful(dataloader, model, args, device, momentum=0.8):
    """
    Class Prototype Discovery (Zhou et al., 2024) Eq. (1)-(2) applied verbatim,
    with sigmoid scores substituted for the softmax scores the original assumes.

    Differs from init_class_centers in exactly the ways the paper's formulation
    specifies and ours does not:
      - weights are exp(p_ik) normalized over the whole batch, not raw p_ik;
      - the denominator runs over all B samples, not the confident subset;
      - there is no threshold, so every sample contributes to every prototype.
    Used only for the ablation in Section 'Ablation of design choices'.
    """
    model.eval()
    centers = None
    initialized = None

    for batch in dataloader:
        weak_img = batch[0].to(device)
        logits, features = model(weak_img, args)
        probs = torch.sigmoid(logits[0])          # [B, C]
        feat = features[0]                        # [B, D]

        if centers is None:
            centers = torch.zeros((args.num_classes, feat.shape[1]), device=device)
            initialized = torch.zeros(args.num_classes, dtype=torch.bool, device=device)

        # Eq. (1): w_{i,k} = exp(p_{i,k}) / sum_{b=1..B} exp(p_{b,k})
        # i.e. a softmax taken along the batch dimension, independently per class.
        w = torch.softmax(probs, dim=0)           # [B, C]

        # Eq. (2): c'_k = sum_i w_{i,k} f_i,  then EMA into c_k
        c_batch = w.t() @ feat                    # [C, D]

        for k in range(args.num_classes):
            if not initialized[k]:
                centers[k] = c_batch[k]
                initialized[k] = True
            else:
                centers[k] = momentum * centers[k] + (1 - momentum) * c_batch[k]

    return centers

@torch.no_grad()
def init_class_centers_shot(dataloader, model, args, device, num_rounds=3):
    """
    Multi-round soft-prediction weighted prototype initialization (SHOT-style for multi-label).
    
    Round 0: Initialize centroids using prediction-weighted feature averaging:
        c_k = Σ p_k(x) · g(x) / Σ p_k(x)
        
    Rounds 1..num_rounds-1: Refine centroids using binary KL affinity:
        Evaluate centroid classifier probabilities q_k = sigmoid(classifier(c_k))
        Compute pairwise binary KL: KL(p_i || q_k)
        Update weights via affinity: w_{i,k} = exp(-KL(p_i || q_k)) * p_{i,k}
        c_k = Σ w_{i,k} · g(x) / Σ w_{i,k}
    """
    model.eval()
    all_features = []
    all_probs = []
    
    for batch_idx, batch in enumerate(dataloader):
        weak_img = batch[0].to(device)
        logits, features = model(weak_img, args)
        probs = torch.sigmoid(logits[0])  # [B, C]
        feat = features[0]                 # [B, D]
        
        all_features.append(feat)
        all_probs.append(probs)
        
    features_all = torch.cat(all_features, dim=0)  # [N, D]
    probs_all = torch.cat(all_probs, dim=0)         # [N, C]
    
    N, C = probs_all.shape
    D = features_all.shape[1]
    
    # Round 0: soft prediction weighting
    centroids = torch.zeros((C, D), device=device)
    for k in range(C):
        weights = probs_all[:, k]  # [N]
        weight_sum = weights.sum()
        if weight_sum > 1e-8:
            centroids[k] = (weights.unsqueeze(1) * features_all).sum(dim=0) / weight_sum
        else:
            centroids[k] = features_all.mean(dim=0)
            
    print(f"==> [SHOT Proto Init] Round 1/{num_rounds} global centroids computed for {C} classes over {N} target samples.")
    
    # Iterative refinement for rounds 2..num_rounds
    classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
    
    for r in range(1, num_rounds):
        centroid_logits = classifier(centroids)          # [C, C]
        centroid_probs = torch.sigmoid(centroid_logits) # [C, C]
        
        p_clamped = torch.clamp(probs_all, min=1e-7, max=1 - 1e-7)
        q_clamped = torch.clamp(centroid_probs, min=1e-7, max=1 - 1e-7)
        
        # Binary KL divergence between target predictions and centroid predictions
        kl_matrix = torch.zeros(N, C, device=device)
        for k in range(C):
            q_k = q_clamped[k].unsqueeze(0)  # [1, C]
            kl = p_clamped * torch.log(p_clamped / q_k) + \
                 (1 - p_clamped) * torch.log((1 - p_clamped) / (1 - q_k))
            kl_matrix[:, k] = kl.sum(dim=1)
            
        # Convert KL distance into soft multi-label affinity weights
        affinity = torch.exp(-kl_matrix) * probs_all  # [N, C]
        
        new_centroids = torch.zeros((C, D), device=device)
        for k in range(C):
            weights = affinity[:, k]
            weight_sum = weights.sum()
            if weight_sum > 1e-8:
                new_centroids[k] = (weights.unsqueeze(1) * features_all).sum(dim=0) / weight_sum
            else:
                new_centroids[k] = centroids[k]
                
        centroids = new_centroids
        print(f"==> [SHOT Proto Init] Round {r + 1}/{num_rounds} soft multi-label refinement complete.")
        
    return centroids

