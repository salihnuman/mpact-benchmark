import os
import sys
import glob
import torch
from types import SimpleNamespace

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.model import AdaptationModel
from dataset.get_datasets import get_data, get_weak_transforms, get_strong_transforms, get_dataloader
from trainers import validation
from utils.gcs_logger import append_to_sheet

def parse_dir_name(dir_name):
    # Method suffixes
    methods_map = {
        '_SLT': 'label_prototype_based (ours)',
        '_ac_sfda': 'AC_SFDA',
        '_nvc': 'NVC_LLN',
        '_shot': 'SHOT',
        '_ucon': 'UCON_SFDA',
        '_source_only': 'Source-Only'
    }
    
    method_name = None
    prefix = dir_name
    for suffix, m_name in methods_map.items():
        if dir_name.endswith(suffix):
            method_name = m_name
            prefix = dir_name[:-len(suffix)]
            break
            
    if method_name is None:
        return None, None, None
        
    # The prefix is "{source}_{target}". Let's find known datasets to split it.
    datasets = ['voc', 'clipart_real', 'comic_real', 'watercolor_real', 'clipart', 'comic', 'ucm', 'aid', 'UCM', 'AID']

    source = None
    target = None
    for d1 in datasets:
        for d2 in datasets:
            if prefix == f"{d1}_{d2}":
                source = d1
                target = d2
                break
        if source is not None:
            break
            
    # Some older runs might be just "clipart_real_voc" which is a source_target pair without method, skipping those if method wasn't matched.
    if source is None or target is None:
        return None, None, None
        
    return source, target, method_name

def get_dataset_info(source_name, target_name):
    ds_upper = target_name.upper()
    data_root = os.environ.get("MPACT_DATA_ROOT", "./data")
    data_path = f"{data_root}/{ds_upper}"
    
    source_upper = source_name.upper()
    
    if source_upper in ['COMIC_REAL', 'WATERCOLOR_REAL'] or \
       ds_upper in ['COMIC_REAL', 'WATERCOLOR_REAL']:
        num_classes = 6
    elif ds_upper in ['UCM', 'AID'] or source_upper in ['UCM', 'AID']:
        num_classes = 17
    else:
        num_classes = 20 # default
        
    return data_path, num_classes

def main():
    results_dir = "./results"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Iterate over all directories in results
    for d in os.listdir(results_dir):
        full_path = os.path.join(results_dir, d)
        if not os.path.isdir(full_path):
            continue
            
        ckpt_path = os.path.join(full_path, "checkpoints", "model_best.pth.tar")
        if not os.path.exists(ckpt_path):
            ckpt_path = os.path.join(full_path, "checkpoints-ts", "model_best.pth.tar")
            if not os.path.exists(ckpt_path):
                # Maybe check just model_best.pth.tar in the root of the method dir
                ckpt_path = os.path.join(full_path, "model_best.pth.tar")
                if not os.path.exists(ckpt_path):
                    continue
                
        source, target, method = parse_dir_name(d)
        if source is None:
            continue
            
        print(f"============================================================")
        print(f"Evaluating: {d}")
        print(f"Source: {source} | Target: {target} | Method: {method}")
        print(f"Checkpoint: {ckpt_path}")
        
        data_path, num_classes = get_dataset_info(source, target)
        
        # We need mock args to build the model and dataloader
        args = SimpleNamespace(
            source_dataset=source,
            target_dataset=target,
            data_path=data_path,
            num_classes=num_classes,
            batch_size=64,
            num_workers=4,
            dropout=0.0,
            modality="RGB"
        )
        
        # Setup model
        model = AdaptationModel(args, device)
        model = model.to(device)
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        model.eval()
        
        # Setup dataloader for validation
        transform_val = get_weak_transforms(args, 'val')
        target_val_dataset = get_data(transform_val, args, 'val', args.target_dataset)
        target_val_loader = get_dataloader(args, 'val', target_val_dataset)
        
        # Run validation
        val_metrics, _ = validation.validate(target_val_loader, model, 0, args, device)
        
        # Log to sheet
        sheet_name_str = f"{source}_{target}"
        print(f"Uploading to sheet: {sheet_name_str}")
        append_to_sheet(
            sheet_name_str,
            method,
            val_metrics.get('mAP', 0),
            val_metrics.get('precision_label', 0),
            val_metrics.get('recall_label', 0),
            val_metrics.get('f1_label', 0),
            val_metrics.get('precision_overall', 0),
            val_metrics.get('recall_overall', 0),
            val_metrics.get('f1_overall', 0)
        )
        print(f"Done evaluating {d}.")
        
if __name__ == "__main__":
    main()
