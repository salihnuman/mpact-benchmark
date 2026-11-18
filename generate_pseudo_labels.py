"""
This step generates pseudo-labels based on the cleaning method
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import datetime
import os
import sys
import random
import json
from tqdm import tqdm
import pickle as pickle

import torch
import torch.nn.functional as F
from torchvision import transforms

from parse_args import create_parser
from models.model import SourceOnlyModel
from dataset.get_datasets import get_data, get_weak_transforms, get_dataloader, get_strong_transforms
from utils.utils import set_seed, AverageMeter, accuracy
import dataset.transforms as T


def main(args):

    # Check if GPU is available (CUDA)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==> Using device: {device}")
    torch.backends.cudnn.benchmark = True
    if args.seed != -1:
        set_seed(args.seed)

    # Save and log directory creation
    result_dir = os.path.join(args.save_dir, '_'.join(
        (args.source_dataset, args.target_dataset, args.arch)))

    os.makedirs(result_dir, exist_ok=True)

    # get the target training dataset (we use the test time transforms for PL generation)
    transform_train = get_weak_transforms(args, 'val')
    print("==> Constructing the target dataloaders..")
    target_train_dataset = get_data(transform_train, args, 'generate-pseudo-label', args.target_dataset)
    target_train_loader = get_dataloader(args, 'generate-pseudo-label', target_train_dataset)

    print("==> Loading the {} backbone".format(args.arch))
    model = SourceOnlyModel(args, network=args.arch).to(device)
    print("==> Model loaded successfully.")
    
    if args.pretrained_weight_path is not None:
        print("==> Loading pretrained weights from {}".format(args.pretrained_weight_path))
        checkpoint = torch.load(args.pretrained_weight_path, map_location='cpu')
        state_dict = checkpoint['state_dict']
        state_dict = {key.replace("module.", ""): value for key, value in state_dict.items()}
        model.load_state_dict(state_dict)
    else:
        print("==> Please give a valid checkpoint..")
        sys.exit(0)

    # print("AdaBN phase..")
    # model.train()

    # # with torch.no_grad():
    # for batch_idx, batch in enumerate(target_train_loader):
    #     _, _, _, _ = model.no_clean(batch, transform_normalize, args)

    # print("AdaBN phase done!")

    print("Label generation phase begins..")

    model.eval()

    if args.target_dataset in ["D1", "D2", "D3"]:
        full_split_file_path = os.path.join(args.split_path, "{}_{}.pkl".format(args.target_dataset, 'train'))
        
        with open(full_split_file_path, 'rb') as f:
            pseudo_label_dict = pickle.load(f)

        pseudo_label_dict['rgb_pseudo_labels'] = 0
        pseudo_label_dict['flow_pseudo_labels'] = 0
    else:
        pseudo_label_dict = {}

    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():

        for batch_idx, batch in enumerate(tqdm(target_train_loader)):
            
            img, targets, idx = batch
            img, targets = img.to(device), targets.to(device)
            
            logits, _ = model(img, args)
            pred_logits = logits[0]
            
            probs = torch.sigmoid(pred_logits)
            prediction = (probs > 0.5).int()
            
            if args.target_dataset in ["D1", "D2", "D3"]:
                pseudo_label_dict.loc[int(idx[0]), 'pseudo_labels'] = prediction.cpu().numpy().tolist()
            else:
                pseudo_label_dict[batch[-1][0]] = prediction[0].cpu().numpy().tolist()
            
            all_probs.append(probs.cpu().numpy())
            all_preds.append(prediction.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    import numpy as np
    from sklearn.metrics import f1_score, average_precision_score, precision_score, recall_score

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

    print(f"Pseudo-Label Generation - mAP: {mAP:.4f}, Label-F1: {f1_label:.4f}, Overall-F1: {f1_overall:.4f}")

    if args.target_dataset in ["D1", "D2", "D3"]:
        pl_file_name = os.path.join(result_dir, 'pseudo_annotations.pkl')
        pseudo_label_dict.to_pickle(pl_file_name)
    else:
        pl_file_name = os.path.join(result_dir, 'pseudo_annotations.json')
        json.dump(pseudo_label_dict, open(pl_file_name, 'w'))
    print("==> pseudo-label annotations are saved to: {} w/ mAP {:.4f} w/ {} samples"
    .format(pl_file_name, mAP, len(all_targets)))
    # print("==> [RGB] pseudo-label annotations are saved to: {} w/ accuracy {} w/ {} samples"
    # .format(pl_file_name, rgb_top1_acc.avg * 100, rgb_top1_acc.count))
    # print("==> [Flow] pseudo-label annotations are saved to: {} w/ accuracy {} w/ {} samples"
    # .format(pl_file_name, flow_top1_acc.avg * 100, flow_top1_acc.count))

if __name__ == "__main__":

    parser = create_parser()
    args = parser.parse_args()
    main(args)
