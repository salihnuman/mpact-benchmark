"""
Shared entry point for running SFDA baseline methods on multi-label datasets.

Handles the common setup (model, data, optimizer, evaluation) and dispatches
to method-specific training functions.

Usage:
    python baselines/adapt_baseline.py --method shot --source_dataset voc \
        --target_dataset watercolor_real --data_path /path/to/data \
        --pretrained_weight_path /path/to/checkpoint.pth.tar
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import warnings
warnings.filterwarnings("ignore")

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parse_args import create_parser
from models.model import AdaptationModel
from dataset.get_datasets import get_data, get_weak_transforms, get_strong_transforms, get_dataloader
from utils.utils import set_seed, adjust_learning_rate, save_checkpoint, count_parameters
from utils.gcs_logger import append_to_sheet
from trainers import validation
from utils.losses import MultiLabelIMLoss


def create_baseline_parser():
    """Extend the existing parser with baseline-specific arguments."""
    parser = create_parser()
    
    # Baseline method selection
    parser.add_argument('--method', type=str, required=True,
                        choices=['shot', 'ucon', 'ac_sfda', 'nvc', 'notela'],
                        help='Baseline SFDA method to run')
    
    # UCon-specific arguments
    parser.add_argument('--K', type=int, default=5,
                        help='Number of nearest neighbors for pos loss (used in UCon)')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Weight for neg loss (used in UCon)')
    parser.add_argument('--dc_coef', type=float, default=1.0,
                        help='Weight for dispersion control loss (used in UCon)')
    parser.add_argument('--partial_coef', type=float, default=1.0,
                        help='Weight for partial label loss (used in UCon)')
    
    # NOTELA-specific arguments (Boudiaf et al., ICML 2023).
    # Defaults follow the authors' *audio* config, which is the multi-label
    # setting in their paper; their image config (single-label benchmarks)
    # uses knn=15 and lambda=2.0.
    parser.add_argument('--notela_knn', type=int, default=5,
                        help='Nearest neighbours for the Laplacian term (NOTELA)')
    parser.add_argument('--notela_lambda', type=float, default=1.0,
                        help='Weight of the Laplacian regularisation (NOTELA)')
    parser.add_argument('--notela_alpha', type=float, default=1.0,
                        help='Softness regularisation weight (NOTELA)')
    parser.add_argument('--notela_mutual_nn', action='store_true', default=True,
                        help='Use mutual nearest neighbours (NOTELA default)')
    parser.add_argument('--no-notela_mutual_nn', dest='notela_mutual_nn',
                        action='store_false', help='Plain nearest neighbours')
    parser.add_argument('--notela_trainable', type=str, default='bn',
                        choices=['bn', 'backbone', 'all'],
                        help="Which parameters adapt. 'bn' reproduces the paper; "
                             "'backbone' matches this study's common protocol")
    parser.add_argument('--notela_update_bn_stats', action='store_true', default=False,
                        help='Refresh BN statistics during the teacher pass (NOTELA)')

    # SHOT-specific arguments
    parser.add_argument('--beta', type=float, default=0.3,
                        help='Weight for pseudo-label loss (used in SHOT)')
    parser.add_argument('--pseudo_label_rounds', type=int, default=3,
                        help='Number of centroid refinement rounds (used in SHOT)')
    parser.add_argument('--pseudo_label_interval', type=int, default=1,
                        help='Epoch interval for updating pseudo-labels (used in SHOT)')
                        
    # AC-SFDA-specific arguments
    parser.add_argument('--lambda_tradeoff', type=float, default=10.0,
                        help='Tradeoff hyper-parameter for CCE and Penalty loss (used in AC-SFDA)')
    parser.add_argument('--I_s', type=int, default=100,
                        help='Iteration start value for target estimation (used in AC-SFDA)')
    parser.add_argument('--eta', type=float, default=0.0,
                        help='Confidence threshold (used in AC-SFDA)')
    parser.add_argument('--mu_I', type=float, default=0.5,
                        help='Momentum parameter weight (used in AC-SFDA)')
    # Note: --warmup_epochs is inherited from parse_args.py and used by AC-SFDA.
    
    # NVC-LLN-specific arguments
    parser.add_argument('--is_ca', action='store_true',
                        help='Whether to use Contrastive Alignment loss')
    parser.add_argument('--smooth_ca', type=float, default=0.0,
                        help='Smoothing factor for memory bank in CA')
    parser.add_argument('--is_data_aug', action='store_true',
                        help='Whether to use Augmentation Consistency loss')
    parser.add_argument('--data_aug_coef', type=float, default=0.5,
                        help='Coefficient for Augmentation Consistency loss')
    parser.add_argument('--data_aug_temp', type=float, default=2.0,
                        help='Temperature for sharpening in Augmentation Consistency')
    parser.add_argument('--train_classifier', action='store_true', default=False,
                        help='Adapt the classifier head in addition to the backbone. '
                             'UCON, NVC-LLN and AC-SFDA all train the classifier in their '
                             'published configurations; SHOT genuinely freezes it. '
                             'Default False reproduces the frozen-classifier results.')
    parser.add_argument('--lln_coef', type=float, default=0.1,
                        help='Coefficient for LLN Sample Denoising loss')
    
    return parser


def build_optimizer(backbone_params, head_params, args):
    """Optimizer for the baselines whose published settings differ from the
    study-wide convention (Section 5.2).

    Defaults reproduce the previous behaviour exactly: --opt defaults to sgd
    and --backbone_lr defaults to None, which puts every parameter in one
    group at --lr, which is what optim.SGD(params, lr=args.lr, ...) did.
    """
    if getattr(args, 'backbone_lr', None) is not None:
        groups = [{'params': backbone_params, 'lr': args.backbone_lr},
                  {'params': head_params, 'lr': args.lr}]
        print(f"==> Per-group rates: backbone {args.backbone_lr:g}, head {args.lr:g}")
    else:
        groups = [{'params': list(backbone_params) + list(head_params), 'lr': args.lr}]
    name = getattr(args, 'opt', 'sgd').lower()
    if name == 'adam':
        print(f"==> Optimizer: Adam")
        return optim.Adam(groups, lr=args.lr, weight_decay=args.weight_decay)
    if name == 'adamw':
        print(f"==> Optimizer: AdamW")
        return optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    return optim.SGD(groups, lr=args.lr, weight_decay=args.weight_decay,
                     momentum=args.momentum)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==> Using device: {device}")
    
    if args.seed != -1:
        set_seed(args.seed)
    
    print("\n" + "=" * 70)
    print(f"  Baseline: {args.method.upper()}")
    print(f"  Source: {args.source_dataset} -> Target: {args.target_dataset}")
    print("=" * 70 + "\n")
    print("Experimental Configs:", args)
    
    # =========================================================================
    # Directory setup
    # =========================================================================
    result_dir = os.path.join(args.save_dir, '_'.join(
        (args.source_dataset, args.target_dataset, args.method, args.arch)))
    log_dir = os.path.join(result_dir, 'logs')
    save_dir = os.path.join(result_dir, 'checkpoints')
    
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    
    # Wandb
    run_name = f"{args.method}-{args.source_dataset}-{args.target_dataset}"
    wandb.login()
    run = wandb.init(
        project="sfda-baselines",
        config=args,
        dir=log_dir,
        name=run_name
    )
    
    # =========================================================================
    # Data setup — use weak transforms only (SHOT doesn't use strong augmentation)
    # =========================================================================
    transform_train = get_weak_transforms(args, 'train')
    transform_val = get_weak_transforms(args, 'val')
    
    print("==> Constructing target dataloaders..")
    # For SHOT, we don't load external pseudo-labels — it generates its own
    from dataset.get_datasets import get_strong_transforms
    transform_train_strong = get_strong_transforms(args, 'train')
    train_transforms = [transform_train, transform_train_strong]
        
    target_train_dataset = get_data(train_transforms, args,
                                    'train', args.target_dataset, args.pseudo_label_path)
    target_val_dataset = get_data(transform_val, args, 'val', args.target_dataset)
    
    target_train_loader = get_dataloader(args, 'train', target_train_dataset)
    target_val_loader = get_dataloader(args, 'val', target_val_dataset)
    
    # =========================================================================
    # Model setup
    # =========================================================================
    print(f"==> Loading AdaptationModel ({args.arch} backbone)")
    model = AdaptationModel(args, device, network=args.arch)
    
    if args.gpus > 1:
        model = torch.nn.parallel.DataParallel(model, device_ids=list(range(args.gpus))).to(device)
    else:
        model = model.to(device)
    
    print(f"==> Loading pretrained weights from {args.pretrained_weight_path}")
    checkpoint = torch.load(args.pretrained_weight_path, map_location='cpu')
    state_dict = checkpoint['state_dict']
    model.load_state_dict(state_dict)
    
    # =========================================================================
    # Method-specific setup
    # =========================================================================
    if args.method == 'shot':
        from baselines.shot import obtain_pseudo_labels, train_one_epoch as shot_train
        
        # SHOT: freeze the hypothesis (classifier) and train the feature encoder (backbone)
        # This is the core idea of Source Hypothesis Transfer: align target features
        # to the frozen source decision boundaries.
        classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
        classifier.requires_grad_(False)
        
        # Only optimize backbone parameters
        backbone = model.module.rgb_backbone if hasattr(model, 'module') else model.rgb_backbone
        optimizer = optim.SGD(backbone.parameters(),
                              lr=args.lr, weight_decay=args.weight_decay,
                              momentum=args.momentum)
        
        # Also include any other trainable parts (though usually just backbone)
        if hasattr(model, 'module'):
            trainable_params = list(model.module.rgb_backbone.parameters())
        else:
            trainable_params = list(model.rgb_backbone.parameters())
        
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"==> Frozen params: {frozen_params / 1e6:.2f}M, Trainable params: {trainable_count / 1e6:.2f}M")
        
        criterion_im = MultiLabelIMLoss().to(device)
        criterion_bce = nn.BCEWithLogitsLoss().to(device)
        
        train_fn = lambda loader, model, optimizer, epoch: \
            shot_train(loader, model, criterion_im, criterion_bce, optimizer,
                       epoch, args, device)
        
        pseudo_label_fn = lambda loader, model: \
            obtain_pseudo_labels(loader, model, args, device,
                                 num_rounds=args.pseudo_label_rounds)
    elif args.method == 'ucon':
        from baselines.ucon_sfda import UConMemory, train_one_epoch_ucon
        
        # UCon: train the backbone; the classifier is adapted too unless frozen
        classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
        backbone = model.module.rgb_backbone if hasattr(model, 'module') else model.rgb_backbone
        if args.train_classifier:
            print("==> Classifier head is TRAINABLE (published UCON configuration)")
            ucon_params = list(backbone.parameters()) + list(classifier.parameters())
        else:
            classifier.requires_grad_(False)
            ucon_params = list(backbone.parameters())

        optimizer = optim.SGD(ucon_params,
                              lr=args.lr, weight_decay=args.weight_decay,
                              momentum=args.momentum)
                              
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"==> Frozen params: {frozen_params / 1e6:.2f}M, Trainable params: {trainable_count / 1e6:.2f}M")
        
        # Initialize memory bank
        print("==> Initializing UCon memory bank...")
        all_image_ids = [sample['image_id'] for sample in target_train_dataset.selected_video_list]
        feature_dim = model.module.classifier.in_features if hasattr(model, 'module') else model.classifier.in_features
        ucon_memory = UConMemory(all_image_ids, feature_dim, args.num_classes, device)
        ucon_memory.initialize(target_train_loader, model, args)
        
        train_fn = lambda loader, model, optimizer, epoch: \
            train_one_epoch_ucon(loader, model, ucon_memory, optimizer, epoch, args, device)
            
        pseudo_label_fn = None  # UCon updates memory bank intrinsically during training
        
    elif args.method == 'ac_sfda':
        from baselines.ac_sfda import ACSFDAModelWrapper, ACSFDAMemory, train_one_epoch_ac_sfda
        import copy
        
        # Wrap the model with the confidence head (Online model)
        model_online = ACSFDAModelWrapper(model).to(device)
        if args.gpus > 1:
            model_online = torch.nn.DataParallel(model_online, device_ids=list(range(args.gpus)))
            
        # Create Offline (Teacher) model
        model_offline = copy.deepcopy(model_online)
        model_offline.eval()
        
        # Only optimize backbone and confidence head of the online model (classifier frozen)
        if hasattr(model_online, 'module'):
            classifier = model_online.module.base_model.module.classifier if hasattr(model_online.module.base_model, 'module') else model_online.module.base_model.classifier
        else:
            classifier = model_online.base_model.module.classifier if hasattr(model_online.base_model, 'module') else model_online.base_model.classifier
        if not args.train_classifier:
            classifier.requires_grad_(False)
        else:
            print("==> Classifier head is TRAINABLE (published AC-SFDA configuration)")

        # Collect trainable parameters (backbone + conf_head, plus classifier if adapted)
        trainable_params = []
        if hasattr(model_online, 'module'):
            trainable_params.extend(list(model_online.module.base_model.rgb_backbone.parameters()))
            trainable_params.extend(list(model_online.module.conf_head.parameters()))
        else:
            trainable_params.extend(list(model_online.base_model.rgb_backbone.parameters()))
            trainable_params.extend(list(model_online.conf_head.parameters()))
        ac_head = list(classifier.parameters()) if args.train_classifier else []

        optimizer = build_optimizer(trainable_params, ac_head, args)
                              
        frozen_params = sum(p.numel() for p in model_online.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in model_online.parameters() if p.requires_grad)
        print(f"==> Frozen params: {frozen_params / 1e6:.2f}M, Trainable params: {trainable_count / 1e6:.2f}M")
        
        # Initialize memory bank
        print("==> Initializing AC-SFDA memory bank...")
        all_image_ids = [sample['image_id'] for sample in target_train_dataset.selected_video_list]
        ac_memory = ACSFDAMemory(all_image_ids, args.num_classes, device)
        
        train_fn = lambda loader, model, optimizer, epoch: \
            train_one_epoch_ac_sfda(loader, model_online, model_offline, ac_memory, optimizer, epoch, args.num_epochs, args, device)
            
        pseudo_label_fn = None  # AC-SFDA handles pseudo-labels intrinsically
        
    elif args.method == 'nvc':
        from baselines.nvc_lln import NVC_Memory, train_one_epoch_nvc
        from baselines.shot import obtain_pseudo_labels
        
        # NVC-LLN: train the backbone; the classifier is adapted too unless frozen
        classifier = model.module.classifier if hasattr(model, 'module') else model.classifier
        backbone = model.module.rgb_backbone if hasattr(model, 'module') else model.rgb_backbone
        if args.train_classifier:
            print("==> Classifier head is TRAINABLE (published NVC-LLN configuration)")
            nvc_head = list(classifier.parameters())
        else:
            classifier.requires_grad_(False)
            nvc_head = []

        optimizer = build_optimizer(list(backbone.parameters()), nvc_head, args)
                              
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"==> Frozen params: {frozen_params / 1e6:.2f}M, Trainable params: {trainable_count / 1e6:.2f}M")
        
        # Initialize memory bank
        all_image_ids = [sample['image_id'] for sample in target_train_dataset.selected_video_list]
        feature_dim = model.module.classifier.in_features if hasattr(model, 'module') else model.classifier.in_features
        nvc_memory = NVC_Memory(all_image_ids, feature_dim, args.num_classes, device)
        nvc_memory.initialize(target_train_loader, model, args)
        
        train_fn = lambda loader, model, optimizer, epoch: \
            train_one_epoch_nvc(loader, model, optimizer, epoch, nvc_memory, args)
            
        # NVC uses SHOT-style pseudo-labels periodically
        pseudo_label_fn = lambda loader, model: \
            obtain_pseudo_labels(loader, model, args, device,
                                 num_rounds=args.pseudo_label_rounds)
        
    elif args.method == 'notela':
        from baselines.notela import (train_one_epoch_notela,
                                      obtain_notela_pseudo_labels,
                                      select_notela_parameters)

        notela_params = select_notela_parameters(model, args.notela_trainable)
        print(f"==> NOTELA adapting '{args.notela_trainable}' parameters "
              f"(knn={args.notela_knn}, lambda={args.notela_lambda}, "
              f"alpha={args.notela_alpha}, mutual_nn={args.notela_mutual_nn})")
        optimizer = optim.SGD(notela_params, lr=args.lr,
                              weight_decay=args.weight_decay, momentum=args.momentum)

        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"==> Frozen params: {frozen_params / 1e6:.2f}M, Trainable params: {trainable_count / 1e6:.2f}M")

        train_fn = lambda loader, model, optimizer, epoch: \
            train_one_epoch_notela(loader, model, optimizer, epoch, args)

        pseudo_label_fn = lambda loader, model: \
            obtain_notela_pseudo_labels(loader, model, args, device)

    else:
        raise ValueError(f"Unknown method: {args.method}")
    
    # =========================================================================
    # Baseline evaluation (source-only)
    # =========================================================================
    print("==> Evaluating source-only baseline performance on target domain...")
    baseline_metrics, baseline_loss = validation.validate(
        target_val_loader, model, 0, args, device)
    print("==> [Baseline] Source-Only Target mAP: {:.4f}, Label-F1: {:.4f}, Overall-F1: {:.4f}".format(
              baseline_metrics['mAP'], baseline_metrics['f1_label'], baseline_metrics['f1_overall']))
    
    # =========================================================================
    # Generate initial pseudo-labels before training loop
    # The dataset needs pseudo-labels to return the 5-item tuple format
    # =========================================================================
    if pseudo_label_fn is not None:
        print("==> Generating initial pseudo-labels...")
        initial_pseudo_labels = pseudo_label_fn(target_train_loader, model)
        target_train_loader.dataset._update_pseudo_labels(initial_pseudo_labels)
        
        pl_array = np.array(list(initial_pseudo_labels.values()))
        pl_counts = pl_array.sum(axis=0)
        print(f"  Initial pseudo-label class counts: {pl_counts.astype(int).tolist()}")
    elif args.method in ['ucon', 'ac_sfda']:
        # Provide dummy pseudo labels so MultiLabelDataset returns 5 items (weak, strong, dummy_pl, target, id)
        dummy_pl = {sample['image_id']: np.zeros(args.num_classes) for sample in target_train_dataset.selected_video_list}
        target_train_loader.dataset._update_pseudo_labels(dummy_pl)
    
    # =========================================================================
    # Training loop
    # =========================================================================
    best_selected_epoch = 0
    best_selected_metrics = {}
    min_train_loss = float('inf')
    
    for epoch in range(args.num_epochs):
        adjust_learning_rate(optimizer, epoch, args)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch: [{epoch}/{args.num_epochs}] - Learning Rate: {current_lr:.6f}")
        
        # Update pseudo-labels (only for methods that use explicit external pseudo-labels)
        if pseudo_label_fn is not None and epoch % args.pseudo_label_interval == 0:
            print(f"==> Generating pseudo-labels (round {args.pseudo_label_rounds})...")
            # Reset dataset to use all samples for pseudo-label generation
            target_train_loader.dataset._update_video_list(select_all=True)
            pseudo_labels = pseudo_label_fn(target_train_loader, model)
            target_train_loader.dataset._update_pseudo_labels(pseudo_labels)
            
            # Log pseudo-label distribution
            pl_array = np.array(list(pseudo_labels.values()))
            pl_counts = pl_array.sum(axis=0)
            print(f"  Pseudo-label class counts: {pl_counts.astype(int).tolist()}")
        
        # Train one epoch
        train_metrics, train_losses = train_fn(
            target_train_loader, model, optimizer, epoch)
        
        # Validate
        val_metrics, val_loss = validation.validate(
            target_val_loader, model, epoch, args, device)
        
        print(f"Epoch: [{epoch}/{args.num_epochs}] [Validation] "
              f"mAP: {val_metrics['mAP']:.4f}, Label-F1: {val_metrics['f1_label']:.4f}, "
              f"Overall-F1: {val_metrics['f1_overall']:.4f}")
        
        # Logging
        if run is not None:
            run.log({
                f"{args.method}/train_total_loss": train_losses[0],
                f"{args.method}/train_mAP": train_metrics['mAP'],
                f"{args.method}/train_f1_label": train_metrics.get('f1_label', 0),
                f"{args.method}/train_f1_overall": train_metrics.get('f1_overall', 0),
                f"{args.method}/val_mAP": val_metrics['mAP'],
                f"{args.method}/val_f1_label": val_metrics['f1_label'],
                f"{args.method}/val_f1_overall": val_metrics.get('f1_overall', 0),
                f"{args.method}/lr": current_lr,
                "epoch": epoch
            }, step=epoch)
        
        # Save checkpoint
        state_to_save = model.state_dict()
        current_state = {
            'epoch': epoch + 1,
            'arch': args.arch,
            'state_dict': state_to_save,
            'optimizer': optimizer.state_dict(),
        }
        save_checkpoint(current_state, False, checkpoint_dir=save_dir, epoch=epoch + 1)
        
        # Model selection for saving model_best.pth.tar
        best_filename = f'{save_dir}/model_best.pth.tar'
        if args.model_selection == 'last_epoch':
            torch.save(current_state, best_filename)
            best_selected_epoch = epoch
            best_selected_metrics = val_metrics.copy()
            
        elif args.model_selection == 'min_loss':
            current_train_loss = train_losses[0]
            if current_train_loss < min_train_loss:
                min_train_loss = current_train_loss
                print(f"==> Found new minimum training loss {min_train_loss:.4f} at epoch {epoch}. Saving best model...")
                torch.save(current_state, best_filename)
                best_selected_epoch = epoch
                best_selected_metrics = val_metrics.copy()
    
    # =========================================================================
    # Final summary
    # =========================================================================
    print("\n" + "=" * 70)
    print(f"  {args.method.upper()} Training Complete")
    print("=" * 70)
    print(f"[Baseline Source-Only]\n"
          f"  mAP:               {baseline_metrics['mAP']:.4f}\n"
          f"  Label Precision:   {baseline_metrics.get('precision_label', 0):.4f}\n"
          f"  Label Recall:      {baseline_metrics.get('recall_label', 0):.4f}\n"
          f"  Label F1:          {baseline_metrics.get('f1_label', 0):.4f}\n"
          f"  Overall Precision: {baseline_metrics.get('precision_overall', 0):.4f}\n"
          f"  Overall Recall:    {baseline_metrics.get('recall_overall', 0):.4f}\n"
          f"  Overall F1:        {baseline_metrics.get('f1_overall', 0):.4f}")
    
    print(f"[Best {args.method.upper()} (selected via {args.model_selection} at epoch {best_selected_epoch})]\n"
          f"  mAP:               {best_selected_metrics.get('mAP', 0):.4f}\n"
          f"  Label Precision:   {best_selected_metrics.get('precision_label', 0):.4f}\n"
          f"  Label Recall:      {best_selected_metrics.get('recall_label', 0):.4f}\n"
          f"  Label F1:          {best_selected_metrics.get('f1_label', 0):.4f}\n"
          f"  Overall Precision: {best_selected_metrics.get('precision_overall', 0):.4f}\n"
          f"  Overall Recall:    {best_selected_metrics.get('recall_overall', 0):.4f}\n"
          f"  Overall F1:        {best_selected_metrics.get('f1_overall', 0):.4f}")
    
    sheet_name_str = f"{args.source_dataset}_{args.target_dataset}"
    append_to_sheet(
        sheet_name_str,
        "Source-Only", 
        baseline_metrics['mAP'], baseline_metrics.get('precision_label', 0), baseline_metrics.get('recall_label', 0), 
        baseline_metrics.get('f1_label', 0), baseline_metrics.get('precision_overall', 0), 
        baseline_metrics.get('recall_overall', 0), baseline_metrics.get('f1_overall', 0)
    )
    
    append_to_sheet(
        sheet_name_str,
        args.method.upper(), 
        best_selected_metrics.get('mAP', 0), best_selected_metrics.get('precision_label', 0), 
        best_selected_metrics.get('recall_label', 0), best_selected_metrics.get('f1_label', 0), 
        best_selected_metrics.get('precision_overall', 0), best_selected_metrics.get('recall_overall', 0), 
        best_selected_metrics.get('f1_overall', 0)
    )
    
    if run is not None:
        run.summary["baseline/mAP"] = baseline_metrics['mAP']
        run.summary["baseline/precision_label"] = baseline_metrics.get('precision_label', 0)
        run.summary["baseline/recall_label"] = baseline_metrics.get('recall_label', 0)
        run.summary["baseline/f1_label"] = baseline_metrics.get('f1_label', 0)
        run.summary["baseline/precision_overall"] = baseline_metrics.get('precision_overall', 0)
        run.summary["baseline/recall_overall"] = baseline_metrics.get('recall_overall', 0)
        run.summary["baseline/f1_overall"] = baseline_metrics.get('f1_overall', 0)
        
        run.summary[f"{args.method}/best_epoch"] = best_selected_epoch
        run.summary[f"{args.method}/best_mAP"] = best_selected_metrics.get('mAP', 0)
        run.summary[f"{args.method}/best_precision_label"] = best_selected_metrics.get('precision_label', 0)
        run.summary[f"{args.method}/best_recall_label"] = best_selected_metrics.get('recall_label', 0)
        run.summary[f"{args.method}/best_f1_label"] = best_selected_metrics.get('f1_label', 0)
        run.summary[f"{args.method}/best_precision_overall"] = best_selected_metrics.get('precision_overall', 0)
        run.summary[f"{args.method}/best_recall_overall"] = best_selected_metrics.get('recall_overall', 0)
        run.summary[f"{args.method}/best_f1_overall"] = best_selected_metrics.get('f1_overall', 0)
    
    with open(f"output-{args.source_dataset}-{args.target_dataset}-{args.method}.txt", "a") as f:
        f.write(f"lr: {args.lr}, beta: {args.beta}, Selection: {args.model_selection}, Best mAP: {best_selected_metrics.get('mAP', 0):.4f}\n")


if __name__ == "__main__":
    parser = create_baseline_parser()
    args = parser.parse_args()
    main(args)
