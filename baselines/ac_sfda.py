"""
AC-SFDA: Adaptive Confidence-driven Source-free Domain Adaptation
Reimplemented for Multi-Label Classification
"""

import time
import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.utils import AverageMeter, ProgressMeter
from torchvision.models.resnet import ResNet

def replace_bn_with_gn(module, num_groups=32):
    """
    Recursively replaces all BatchNorm2d layers in the network with GroupNorm.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            # PyTorch GroupNorm: num_groups, num_channels
            # We set num_groups to min(32, num_features) to avoid errors if channels < 32
            groups = min(num_groups, child.num_features)
            gn = nn.GroupNorm(groups, child.num_features)
            # We don't necessarily copy weights since they might not be directly compatible
            setattr(module, name, gn)
        else:
            replace_bn_with_gn(child, num_groups)

class ACSFDAModelWrapper(nn.Module):
    """
    Wraps the base AdaptationModel to add the Confidence Head.
    """
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        
        # Determine feature dim from the classifier
        classifier = self.base_model.module.classifier if hasattr(self.base_model, 'module') else self.base_model.classifier
        feature_dim = classifier.in_features
        
        # Confidence head: several fully connected layers as per paper
        self.conf_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.LeakyReLU(inplace=True),
            nn.Linear(feature_dim // 2, 1)
        )
        
    def forward(self, x, args=None):
        logits, features = self.base_model(x, args)
        
        # Confidence score (alpha)
        # Using feature from the bottleneck (features[0])
        conf_logits = self.conf_head(features[0])
        alpha = torch.sigmoid(conf_logits)
        
        return logits, features, alpha

class ACSFDAMemory:
    """
    Memory bank for AC-SFDA to store the target distribution v_(i).
    """
    def __init__(self, all_image_ids, num_classes, device):
        self.num_samples = len(all_image_ids)
        self.device = device
        self.id_to_idx = {img_id: i for i, img_id in enumerate(all_image_ids)}
        
        # Initialize target distribution bank v_(i)
        self.v_bank = torch.zeros(self.num_samples, num_classes).to(device)
        self.iteration = 0
        
    def get_v(self, image_ids):
        indices = [self.id_to_idx[img_id] for img_id in image_ids]
        return self.v_bank[indices]
        
    @torch.no_grad()
    def update_v(self, image_ids, pseudo_targets, probs, alpha, args):
        indices = [self.id_to_idx[img_id] for img_id in image_ids]
        
        # Phase 1: Initialization Phase (I_c < I_s)
        if self.iteration < args.I_s:
            self.v_bank[indices] = pseudo_targets.detach()
        # Phase 2: Refinement Phase (I_c >= I_s)
        else:
            v_current = self.v_bank[indices]
            # Update only where confidence alpha >= eta
            mask = (alpha >= args.eta).float() # [B, 1]
            
            # v_new = beta * v_old + (1 - beta) * p_i
            v_updated = args.beta * v_current + (1 - args.beta) * probs.detach()
            
            # Apply mask
            v_new = mask * v_updated + (1 - mask) * v_current
            self.v_bank[indices] = v_new
            
        self.iteration += 1

def update_ema_variables(model, ema_model, mu):
    """
    Update EMA teacher model.
    """
    with torch.no_grad():
        for param, ema_param in zip(model.parameters(), ema_model.parameters()):
            ema_param.data.mul_(mu).add_(param.data, alpha=1 - mu)

def train_one_epoch_ac_sfda(loader, model_online, model_offline, memory, optimizer, epoch, total_epochs, args, device):
    """
    One epoch of AC-SFDA training.
    Contains the Warmup standard pseudo-labeling phase and the interactive learning phase.
    """
    batch_time = AverageMeter('Time', ':1.2f')
    data_time = AverageMeter('Data', ':1.2f')
    loss_meter = AverageMeter('Loss', ':1.2f')
    un_loss_meter = AverageMeter('Un_Loss', ':1.2f')
    cce_loss_meter = AverageMeter('CCE_Loss', ':1.2f')
    pen_loss_meter = AverageMeter('Penalty_Loss', ':1.2f')
    
    progress = ProgressMeter(len(loader), [
        batch_time, data_time, loss_meter, 
        un_loss_meter, cce_loss_meter, pen_loss_meter
    ], prefix="Epoch: [{}]".format(epoch))
    
    # Standard SFDA setup: Classifier frozen, backbone trainable
    # We train the online model
    model_online.train()
    if hasattr(model_online, 'module'):
        classifier = model_online.module.base_model.classifier
        conf_head = model_online.module.conf_head
    else:
        classifier = model_online.base_model.classifier
        conf_head = model_online.conf_head
        
    classifier.eval()
    model_offline.eval()
    
    # Calculate EMA momentum mu for this epoch
    # I is total iterations. Let's assume total_epochs * len(loader)
    # The paper computes mu based on total iterations to reach mu_I=0.5
    I_total = (total_epochs - args.warmup_epochs) * len(loader) if total_epochs > args.warmup_epochs else 1000
    if I_total <= 0:
        I_total = 1000
    mu = math.exp((1.0 / I_total) * math.log(args.mu_I))
    
    end = time.time()
    all_preds, all_targets, all_probs = [], [], []
    
    # Warmup Phase Logic
    is_warmup = epoch < args.warmup_epochs
    
    for batch_idx, batch in enumerate(loader):
        data_time.update(time.time() - end)
        
        weak_img, strong_img, _, orig_target, image_ids = batch
        weak_img = weak_img.to(device)
        strong_img = strong_img.to(device)
        orig_target = orig_target.to(device)
        
        # ==========================================================
        # 1. Warmup Phase: Standard Pseudo-labeling
        # ==========================================================
        if is_warmup:
            # Generate pseudo-labels from online model (self-training)
            with torch.no_grad():
                logits_weak, _, _ = model_online(weak_img, args)
                probs_weak = torch.sigmoid(logits_weak[0])
                pseudo_targets = (probs_weak > 0.5).float()
                
            # Train with strong augmentations
            logits_strong, _, _ = model_online(strong_img, args)
            loss = F.binary_cross_entropy_with_logits(logits_strong[0], pseudo_targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            loss_meter.update(loss.item())
            all_probs.append(probs_weak.detach().cpu().numpy())
            all_preds.append(pseudo_targets.detach().cpu().numpy())
            all_targets.append(orig_target.cpu().numpy())
            
            batch_time.update(time.time() - end)
            end = time.time()
            
            if batch_idx % args.print_freq == 0:
                progress.display(batch_idx)
                
            continue # Skip the rest of the loop for warmup
            
        # ==========================================================
        # 2. Interactive Phase: AC-SFDA
        # ==========================================================
        
        # Offline (Teacher) Forward Pass on Weak Augmentations
        with torch.no_grad():
            logits_offline, _, _ = model_offline(weak_img, args)
            probs_offline = torch.sigmoid(logits_offline[0])
            pseudo_targets = (probs_offline > 0.5).float()
            
        # Online (Student) Forward Pass on Strong Augmentations
        logits_online, _, alpha = model_online(strong_img, args)
        probs_online = torch.sigmoid(logits_online[0])
        
        # Update Target Distribution Bank v_(i)
        memory.update_v(image_ids, pseudo_targets, probs_online, alpha, args)
        v_i = memory.get_v(image_ids).detach()
        
        # 1. Interactive Label-Noise Learning Loss (L_un)
        # Standard BCE between student strong logits and teacher weak pseudo-labels
        un_loss = F.binary_cross_entropy_with_logits(logits_online[0], pseudo_targets)
        
        # 2. Confidence-driven Cross Entropy Loss (L_cce)
        # q_i = alpha * p_i + (1 - alpha) * v_i
        q_i = alpha * probs_online + (1 - alpha) * v_i
        
        # Clamp to avoid log(0)
        q_i = torch.clamp(q_i, 1e-7, 1 - 1e-7)
        v_i_clamped = torch.clamp(v_i, 1e-7, 1 - 1e-7)
        
        # BCE(q_i, v_i)
        bce_cce = -(v_i * torch.log(q_i) + (1 - v_i) * torch.log(1 - q_i))
        cce_loss = torch.mean(bce_cce) # mean over both batch and classes to match un_loss scale
        
        # 3. Penalty Loss (L_c)
        # Prevent alpha from trivially collapsing to 0
        pen_loss = -torch.mean(torch.log(torch.clamp(alpha, 1e-7, 1.0)))
        
        # Total Loss
        loss = un_loss + args.lambda_tradeoff * (cce_loss + pen_loss)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update Offline (Teacher) Model via EMA
        update_ema_variables(model_online, model_offline, mu)
        
        # Meters
        loss_meter.update(loss.item())
        un_loss_meter.update(un_loss.item())
        cce_loss_meter.update(cce_loss.item())
        pen_loss_meter.update(pen_loss.item())
        
        # Metrics using Online model weak predictions for fair evaluation
        with torch.no_grad():
            logits_eval, _, _ = model_online(weak_img, args)
            probs_eval = torch.sigmoid(logits_eval[0])
            
        all_probs.append(probs_eval.detach().cpu().numpy())
        all_preds.append((probs_eval.detach().cpu().numpy() > 0.5).astype(int))
        all_targets.append(orig_target.cpu().numpy())
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        if batch_idx % args.print_freq == 0:
            progress.display(batch_idx)
            
    # Copy online model to offline model right after warmup finishes
    if is_warmup and epoch == args.warmup_epochs - 1:
        print(f"==> Warmup complete. Copying Online Model to Offline Model and starting Interactive phase.")
        model_offline.load_state_dict(model_online.state_dict())
            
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
    
    phase_str = "Warmup" if is_warmup else "Interactive"
    print(f"AC-SFDA [{phase_str} Epoch {epoch}] - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f}")
          
    return {
        'mAP': mAP, 
        'precision_label': precision_label, 'recall_label': recall_label, 'f1_label': f1_label, 
        'precision_overall': precision_overall, 'recall_overall': recall_overall, 'f1_overall': f1_overall
    }, \
           [loss_meter.avg, un_loss_meter.avg, cce_loss_meter.avg, pen_loss_meter.avg]
