import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score

from utils.utils import AverageMeter

def validate(loader, model, epoch, args, device):
    
    model.eval()
    
    loss = 0
    total = 0
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            
            img, targets, _ = batch
            img, targets = img.to(device), targets.to(device)
                   
            logits, _ = model(img, args)
            pred_logits = logits[0]
                
            probs = torch.sigmoid(pred_logits)
            preds = (probs > 0.5).int()
            
            total += targets.size(0)
            loss += F.binary_cross_entropy_with_logits(pred_logits, targets.float(), reduction='sum')
            
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

        loss = loss / float(total)        
        
        y_true = np.vstack(all_targets)
        y_prob = np.vstack(all_probs)
        y_pred = np.vstack(all_preds)

        # Filter out classes with no positive annotations in y_true to avoid NaN metrics
        valid_cols = np.any(y_true == 1, axis=0)
        y_true_filtered = y_true[:, valid_cols] if not np.all(valid_cols) else y_true
        y_prob_filtered = y_prob[:, valid_cols] if not np.all(valid_cols) else y_prob
        y_pred_filtered = y_pred[:, valid_cols] if not np.all(valid_cols) else y_pred

        mAP = average_precision_score(y_true_filtered, y_prob_filtered, average='macro') * 100
        
        precision_label = precision_score(y_true_filtered, y_pred_filtered, average='macro', zero_division=0) * 100
        recall_label = recall_score(y_true_filtered, y_pred_filtered, average='macro', zero_division=0) * 100
        f1_label = f1_score(y_true_filtered, y_pred_filtered, average='macro', zero_division=0) * 100
        
        precision_overall = precision_score(y_true_filtered, y_pred_filtered, average='micro', zero_division=0) * 100
        recall_overall = recall_score(y_true_filtered, y_pred_filtered, average='micro', zero_division=0) * 100
        f1_overall = f1_score(y_true_filtered, y_pred_filtered, average='micro', zero_division=0) * 100
        
        print(f"Validation [Epoch {epoch}] - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f}")
        
    return {
        'mAP': mAP, 
        'precision_label': precision_label, 'recall_label': recall_label, 'f1_label': f1_label, 
        'precision_overall': precision_overall, 'recall_overall': recall_overall, 'f1_overall': f1_overall
    }, loss.item()
