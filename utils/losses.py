


import torch 
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import torch.nn.functional as F

class SCELoss(torch.nn.Module):
    def __init__(self, alpha, beta, num_classes=10):
        super(SCELoss, self).__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes
        self.cross_entropy = torch.nn.CrossEntropyLoss(reduce = 'none')

    def forward(self, pred, labels):
        # CCE
        ce = self.cross_entropy(pred, labels)

        # RCE
        pred = F.softmax(pred, dim=1)
        pred = torch.clamp(pred, min=1e-7, max=1.0)
        label_one_hot = torch.nn.functional.one_hot(labels, self.num_classes).float().to(self.device)
        label_one_hot = torch.clamp(label_one_hot, min=1e-4, max=1.0)
        rce = (-1*torch.sum(pred * torch.log(label_one_hot), dim=1))

        # Loss
        loss = self.alpha * ce + self.beta * rce
        return loss

class BCE_SCE_Loss(torch.nn.Module):            # Taken from https://github.com/UCSB-VRL/GTNet/blob/main/scripts/custom_losses.py
    def __init__(self, alpha=0.5, beta=0.5):
        super(BCE_SCE_Loss, self).__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.alpha = alpha
        self.beta = beta
        self.binary_cross_entropy=torch.nn.BCELoss(reduction='none')   

    def forward(self, predictions,ground_truths):
        # CCE
        ce = torch.sum(self.binary_cross_entropy(predictions, ground_truths))

        # RCE
        ground_truths_clamped=torch.where(ground_truths==0,torch.Tensor([1e-4]).cuda(),ground_truths) 
        rce = -1*torch.sum(predictions * torch.log(ground_truths_clamped))

        # Loss
        loss = self.alpha * ce + self.beta * rce

        return loss

class SBCELoss(nn.Module):                # A refined version of BCE_SCE_Loss
    def __init__(self, alpha=1.0, beta=1.0, use_bce=False):
        super(SBCELoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.use_bce = use_bce

    def forward(self, logits, ground_truths, mask=None):
        if mask is not None:
            # 1. Forward BCE: Use "with_logits" for numerical stability
            ce_elements = F.binary_cross_entropy_with_logits(logits, ground_truths, reduction='none')
            # Per-class normalization: average loss within each class column, then average across classes
            per_class_ce = (ce_elements * mask).sum(dim=0) / (mask.sum(dim=0) + 1e-8)  # [C]
            ce = per_class_ce.mean()
            
            if self.use_bce:
                return ce

            # 2. Prepare for Reverse BCE
            pred_probs = torch.sigmoid(logits)
            pred_probs = torch.clamp(pred_probs, min=1e-7, max=1.0)
            
            gt_clamped = torch.clamp(ground_truths, min=1e-4, max=1.0)
            
            # 3. Full Reverse Binary Cross Entropy
            rce_pos = pred_probs * torch.log(gt_clamped)
            rce_neg = (1.0 - pred_probs) * torch.log(1.0 - gt_clamped + 1e-4)
            
            rce_elements = -(rce_pos + rce_neg)
            
            # Per-class normalization for RCE
            per_class_rce = (rce_elements * mask).sum(dim=0) / (mask.sum(dim=0) + 1e-8)  # [C]
            rce = per_class_rce.mean()
            
            # Loss
            loss = self.alpha * ce + self.beta * rce
            return loss
        else:
            # 1. Forward BCE: Use "with_logits" for numerical stability
            # ground_truths: [batch, classes], logits: [batch, classes]
            ce = F.binary_cross_entropy_with_logits(logits, ground_truths, reduction='mean')
            
            if self.use_bce:
                return ce

            # 2. Prepare for Reverse BCE
            # Convert logits to probabilities for the RCE part
            pred_probs = torch.sigmoid(logits)
            pred_probs = torch.clamp(pred_probs, min=1e-7, max=1.0)
            
            # Reverse logic: We take the log of the GROUND TRUTH.
            # We must clamp labels because log(0) is undefined.
            gt_clamped = torch.clamp(ground_truths, min=1e-4, max=1.0)
            
            # 3. Full Reverse Binary Cross Entropy
            # This handles both the presence (gt) and absence (1-gt) of labels
            rce_pos = pred_probs * torch.log(gt_clamped)
            rce_neg = (1.0 - pred_probs) * torch.log(1.0 - gt_clamped + 1e-4)
            
            rce = -(rce_pos + rce_neg).sum(dim=1).mean()

        # 4. Final Weighted Loss
        return self.alpha * ce + self.beta * rce


# Multilabel Contrastive Loss, to be used to attract prototypes & features, taken from https://github.com/salihnuman/Multilabel-Contrastive-Learning-For-Remote-Sensing (updated)

class PrototypeContrastiveLoss(torch.nn.Module):
    def __init__(self, t, device="cuda:0") -> None:
        super().__init__()
        self.t = t
        self.device = device

    def forward(self, prototypes, embeddings, labels):
        # prototypes: [num_classes, feature_dim]
        # embeddings: [batch_size, feature_dim]
        # labels:     [batch_size, num_classes] (multi-hot)
        
        num_classes = prototypes.size(0)
        batch_size = embeddings.size(0)

        # Prototype labels are an identity matrix (Prototype k represents class k)
        proto_labels = torch.eye(num_classes).to(self.device) # Shape: [num_classes, num_classes]

        # Compute cosine similarities between ALL prototypes and ALL embeddings
        cosine_sim_matrix = F.cosine_similarity(
            prototypes.unsqueeze(1), embeddings.unsqueeze(0), dim=2
        )  # Shape: [num_classes, batch_size]
        
        exp_cosine_sim_matrix = torch.exp(cosine_sim_matrix / self.t)
        
        # Denominator for all instances (for a given prototype anchor)
        denominator = exp_cosine_sim_matrix.sum(dim=1, keepdim=True)  # Shape: [num_classes, 1]
        
        # Compute weights based on label similarities
        label_sim_matrix = F.cosine_similarity(
            proto_labels.unsqueeze(1), labels.unsqueeze(0), dim=2
        )  # Shape: [num_classes, batch_size]
        
        # Weighted log-probability loss
        numerator = exp_cosine_sim_matrix + 1e-12  # Avoid zero for log (out-of-place)
        
        weighted_log_prob = -torch.log(numerator / denominator) * label_sim_matrix
        
        # Normalize each prototype's loss by its total label similarity weight
        total_weights = label_sim_matrix.sum(dim=1, keepdim=True)  # Shape: [num_classes, 1]
        total_weights = total_weights + 1e-12  # Avoid division by zero
        
        normalized_loss = weighted_log_prob.sum(dim=1) / total_weights.squeeze()

        # Average over all prototypes
        loss = normalized_loss.mean()

        return loss

class MultiLabelIMLoss(nn.Module):
    def __init__(self):
        super(MultiLabelIMLoss, self).__init__()

    def forward(self, logits):
        # Convert logits to probabilities
        probs = torch.sigmoid(logits)
        
        # 1. Individual Entropy (Minimize this)
        # Calculate binary entropy for every class and every instance
        ent = - probs * torch.log(probs + 1e-6) - (1.0 - probs) * torch.log(1.0 - probs + 1e-6)
        mean_entropy = ent.mean()
        
        # 2. Batch Diversity (Maximize this)
        # Calculate the mean probability for each class across the batch
        batch_probs = probs.mean(dim=0)
        # Calculate the entropy of the mean probability
        div = - batch_probs * torch.log(batch_probs + 1e-6) - (1.0 - batch_probs) * torch.log(1.0 - batch_probs + 1e-6)
        mean_diversity = div.mean()
        
        # IM Loss = Minimize Individual Entropy AND Maximize Diversity
        im_loss = mean_entropy - mean_diversity
        
        return im_loss

class MultiPositiveProtoInfoNCE(torch.nn.Module):
    """Conventional multi-positive prototype InfoNCE, as a comparison arm for
    PrototypeContrastiveLoss.

    Same prototypes, same temperature and the same label-agreement weights
    w_cj = cos(e_c, y_j); only the softmax axis differs. PrototypeContrastiveLoss
    normalises over the B samples for each prototype ("given class c, which
    samples are it?"). This one normalises over the C prototypes for each
    sample ("given this sample, which classes is it?"), which is the standard
    form and the one in which a sample's C memberships are shares of a single
    unit of probability mass.

        L = -(1/B) sum_j [ sum_c w_cj log rho_jc ] / [ sum_c w_cj ]
        rho_jc = softmax_c( sim(z_j, mu_c) / t )

    Note the per-sample denominator cancels the ||y_j||_2 inside w_cj, so this
    arm also drops the label-density weighting that the per-prototype form
    carries. That is inherent to the conventional formulation rather than an
    extra change, but it means the comparison differs in two respects.
    """

    def __init__(self, t, device="cuda:0") -> None:
        super().__init__()
        self.t = t
        self.device = device

    def forward(self, prototypes, embeddings, labels):
        # prototypes: [num_classes, feature_dim]
        # embeddings: [batch_size, feature_dim]
        # labels:     [batch_size, num_classes] (multi-hot or soft)

        num_classes = prototypes.size(0)
        proto_labels = torch.eye(num_classes).to(self.device)  # [C, C]

        # [C, B], same orientation as PrototypeContrastiveLoss
        cosine_sim_matrix = F.cosine_similarity(
            prototypes.unsqueeze(1), embeddings.unsqueeze(0), dim=2
        )

        # log-softmax over the prototype axis (dim 0) rather than the sample axis
        logits = cosine_sim_matrix / self.t
        log_rho = logits - torch.logsumexp(logits, dim=0, keepdim=True)  # [C, B]

        # identical label-agreement weights to the per-prototype form
        label_sim_matrix = F.cosine_similarity(
            proto_labels.unsqueeze(1), labels.unsqueeze(0), dim=2
        )  # [C, B]

        weighted = (-log_rho * label_sim_matrix).sum(dim=0)        # [B]
        total_weights = label_sim_matrix.sum(dim=0) + 1e-12        # [B]

        return (weighted / total_weights).mean()
