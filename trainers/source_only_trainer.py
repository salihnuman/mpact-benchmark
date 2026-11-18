import time
import torch
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score

from utils.utils import AverageMeter, ProgressMeter
from utils import optimizer as optim

def train_one_epoch(data_loader, model, criterion, optimizer, epoch, args, device):

    '''
    executes one epoch of training on the train data
    '''

    batch_time = AverageMeter('Time', ':1.2f')
    data_time = AverageMeter('Data', ':1.2f')
    ce_loss = AverageMeter('BCE', ':1.2f')

    progress = ProgressMeter(
        len(data_loader),
        [batch_time, data_time, ce_loss],
        prefix="Epoch: [{}]".format(epoch)
    )

    model.train()
    end = time.time()
    optimizer.zero_grad()
    
    all_preds = []
    all_targets = []
    all_probs = []

    for batch_idx, batch in enumerate(data_loader):
        data_time.update(time.time() - end)

        img, targets, _ = batch
        img, targets = img.to(device), targets.to(device)

        logits, _ = model(img, args)
        pred_logits = logits[0]

        # Use BCEWithLogitsLoss
        loss = F.binary_cross_entropy_with_logits(pred_logits, targets.float())

        probs = torch.sigmoid(pred_logits)
        preds = (probs > 0.5).int()

        all_probs.append(probs.detach().cpu().numpy())
        all_preds.append(preds.detach().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())

        ce_loss.update(loss.item(), targets.size(0))

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        batch_time.update(time.time() - end)
        end = time.time()

        if batch_idx % args.print_freq == 0:
            progress.display(batch_idx)

    y_true = np.vstack(all_targets)
    y_prob = np.vstack(all_probs)
    y_pred = np.vstack(all_preds)

    mAP = average_precision_score(y_true, y_prob, average='macro') * 100
    
    precision_label = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
    recall_label = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
    f1_label = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100
    
    precision_overall = precision_score(y_true, y_pred, average='micro', zero_division=0) * 100
    recall_overall = recall_score(y_true, y_pred, average='micro', zero_division=0) * 100
    f1_overall = f1_score(y_true, y_pred, average='micro', zero_division=0) * 100

    print(f"Train [Epoch {epoch}] - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f}")

    return mAP, ce_loss.avg

