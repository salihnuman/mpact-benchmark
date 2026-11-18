import numpy as np
import datetime
import os
import sys
import random
import pickle
import builtins
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import wandb

import warnings
warnings.filterwarnings("ignore")

from parse_args import create_parser
from models.model import AdaptationModel
from dataset.get_datasets import get_data, get_weak_transforms, get_strong_transforms, get_dataloader
from utils.gcs_logger import append_to_sheet
from utils.utils import set_seed, adjust_learning_rate, save_checkpoint, count_parameters, update_ema_variables
from trainers import adapter_trainer, validation
from utils.losses import SCELoss, SBCELoss, PrototypeContrastiveLoss, MultiLabelIMLoss, MultiPositiveProtoInfoNCE


idx2cls = {0: "climb", 1: "fencing", 2: "golf", 3: "kick_ball",
            4: "pullup", 5: "punch", 6: "pushup", 7: "ride_bike", 8: "ride_horse",
            9: "shoot_ball", 10: "shoot_bow", 11: "walk"}


def compute_source_label_prior(args):
    """
    Per-class positive-label rate on the source training set, used only as a small
    cached statistic (a length-num_classes vector) for --prior_recalibration; no
    source images are loaded during adaptation, only label counts.
    """
    source_data_path = os.path.join(
        os.path.dirname(os.path.normpath(args.data_path)), args.source_dataset.upper()
    )
    saved_data_path = args.data_path
    args.data_path = source_data_path
    weak_transform_train = get_weak_transforms(args, 'train')
    source_dataset = get_data(weak_transform_train, args, 'train', args.source_dataset, pseudo_label_path=None)
    args.data_path = saved_data_path

    labels = np.array([s['label'] for s in source_dataset.samples], dtype=np.float32)
    return torch.tensor(labels.mean(axis=0), dtype=torch.float32)


def main(args):
    

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==> Using device: {device}")
    
    # Fixing seed is necessary in order select same sample set from target domain data
    if args.seed != -1:
        set_seed(args.seed)

    # if args.adaptation_mode == 'SLT-COT':
    #     assert args.r != 1., "Value of r should be < 1. for SLT-COT mode!"

    print("\n############################################################################\n")
    print("Experimental Configs: ", args)
    print("\n############################################################################\n")

    print("==> Training for Label Correction..")

    # Save and log directory creation
    result_dir = os.path.join(args.save_dir, '_'.join(
        (args.source_dataset, args.target_dataset, args.adaptation_mode, args.arch)))
    log_dir = os.path.join(result_dir, 'logs')
    
    if args.use_ema:
        save_dir = os.path.join(result_dir, 'checkpoints-ts')
    else:
        save_dir = os.path.join(result_dir, 'checkpoints')

    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(log_dir,    exist_ok=True)
    os.makedirs(save_dir,   exist_ok=True)

    run_name = "-".join(
            ["r", str(args.r), "pt", str(args.proto_threshold), args.source_dataset, args.target_dataset]
        )
    wandb.login()
    run = wandb.init(
        project = "video-domain-adaptation",
        config = args,
        dir = log_dir,
        name = run_name
    )

    best_target_acc_t = 0
    best_target_acc_s = 0
    best_source_acc = 0. 
    best_epoch = 0

    # Dataloader creation
    weak_transform_train = get_weak_transforms(args, 'train')
    strong_transform_train = get_strong_transforms(args, 'train')
    transform_val = get_weak_transforms(args, 'val')
    print("==> Constructing the target dataloaders..")
    target_train_dataset = get_data([weak_transform_train, strong_transform_train], args,\
        'train', args.target_dataset, args.pseudo_label_path)
    target_val_dataset = get_data(transform_val, args, 'val', args.target_dataset)

    target_train_loader = get_dataloader(args, 'train', target_train_dataset)
    target_val_loader = get_dataloader(args, 'val', target_val_dataset)

    print("==> Loading the AdaptationModel ({} backbone)".format(args.arch))
    model = AdaptationModel(args, device, network=args.arch)
    
    print(f"==> Moving model to {device}...")
    if args.gpus > 1:
        model = torch.nn.parallel.DataParallel(model, device_ids = list(range(args.gpus))).to(device)
    else:
        model = model.to(device)
    print("==> Model loaded successfully.")
    print("==> Loading pretrained weights from {}".format(args.pretrained_weight_path))
    checkpoint = torch.load(args.pretrained_weight_path, map_location='cpu')
    state_dict = checkpoint['state_dict']
    model.load_state_dict(state_dict)

    prior_recalibration = getattr(args, 'prior_recalibration', False)
    if prior_recalibration:
        underlying_model = model.module if hasattr(model, 'module') else model
        original_classifier_bias = underlying_model.classifier.bias.data.clone()
        source_label_prior = compute_source_label_prior(args).to(device)
        print(f"==> Prior recalibration enabled. Source label prior: {source_label_prior.cpu().numpy().round(3)}")

    if args.use_ema:
        print("Using EMA to update the teacher model")
        # ema_model = AdaptationModel(args, device)
        # ema_model = torch.nn.parallel.DataParallel(ema_model, device_ids = list(range(args.gpus))).to(device)
        # for param in ema_model.parameters():
        #     param.detach_()
        from models.ema import ModelEMA
        ema_model = ModelEMA(model, device, args.ema_decay)
        print("Total # of trainable params in teacher N/w: {}M".format(count_parameters(ema_model.ema)/1e6))            
    else:
        ema_model = None
    
    print("Total # of trainable params in student N/w: {}M".format(count_parameters(model)/1e6))

    
    # define the loss function and optimizers here.
    criterion_sbce = SBCELoss(alpha=1.0, beta=1.0, use_bce=args.use_bce).to(device)
    criterion_proto_ce = nn.BCEWithLogitsLoss().to(device)
    if getattr(args, 'mp_infonce', False):
        print("==> Prototype term: multi-positive InfoNCE (normalised over prototypes)")
        criterion_contrastive = MultiPositiveProtoInfoNCE(t=0.1, device=device).to(device)
    else:
        criterion_contrastive = PrototypeContrastiveLoss(t=0.1, device=device).to(device)
    criterion_im = MultiLabelIMLoss().to(device)

    if getattr(args, 'freeze_classifier', False):
        print("==> Freezing classifier head (adapting backbone feature extractor only)...")
        for name, param in model.named_parameters():
            if "classifier" in name or "fc" in name:
                param.requires_grad = False

    print("==> Initializing class centers before adaptation...")
    if getattr(args, 'proto_init_strategy', 'cpd') == 'shot':
        class_centers = adapter_trainer.init_class_centers_shot(
            target_train_loader,
            model,
            args,
            device,
            num_rounds=getattr(args, 'num_proto_rounds', 3)
        )
    elif getattr(args, 'proto_init_strategy', 'cpd') == 'cpd_faithful':
        print("==> [CPD-faithful init] exp weights over the full batch, no threshold")
        class_centers = adapter_trainer.init_class_centers_cpd_faithful(
            target_train_loader,
            model,
            args,
            device,
            momentum=0.8
        )
    else:
        class_centers = adapter_trainer.init_class_centers(
            target_train_loader, 
            model, 
            args, 
            device, 
            threshold=args.proto_threshold, 
            momentum=0.8
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if getattr(args, 'static_prototypes', False):
        class_centers = class_centers.detach()
        class_centers.requires_grad = False
        print(f"==> Static class centers initialized (fixed during adaptation). Shape: {class_centers.shape}")
        optimizer = optim.SGD(trainable_params, lr=args.lr, weight_decay=args.weight_decay, momentum=args.momentum)
    else:
        class_centers = nn.Parameter(class_centers)
        print(f"==> Class centers initialized as learnable parameters. Shape: {class_centers.shape}")
        optimizer = optim.SGD([
            {'params': trainable_params},
            {'params': [class_centers], 'lr': args.lr / 10.0}
        ], lr=args.lr, weight_decay=args.weight_decay, momentum=args.momentum)

    print("==> Evaluating source-only baseline performance on target domain...")
    baseline_metrics, baseline_loss = validation.validate(target_val_loader, model, 0, args, device)
    print("==> [Baseline] Source-Only Target mAP: {:.4f}, Label-F1: {:.4f}, Overall-F1: {:.4f}".format(
        baseline_metrics['mAP'], baseline_metrics['f1_label'], baseline_metrics['f1_overall']
    ))

    min_train_loss = float('inf')
    best_selected_epoch = 0
    best_selected_metrics = {
        "mAP_s": 0.0, "precision_label_s": 0.0, "recall_label_s": 0.0, "f1_label_s": 0.0,
        "precision_overall_s": 0.0, "recall_overall_s": 0.0, "f1_overall_s": 0.0,
        "mAP_t": 0.0, "precision_label_t": 0.0, "recall_label_t": 0.0, "f1_label_t": 0.0,
        "precision_overall_t": 0.0, "recall_overall_t": 0.0, "f1_overall_t": 0.0
    }

    for epoch in range(0, args.num_epochs):
        
        adjust_learning_rate(optimizer, epoch, args)
        current_lr = optimizer.param_groups[0]['lr']
        print("Epoch: [{}/{}] - Learning Rate: {:.6f}".format(epoch, args.num_epochs, current_lr))

        if getattr(args, 'log_prototype_diagnostics', False) and (epoch % args.update_interval == 0):
            diag_eval_model = ema_model.ema if args.use_ema else model
            adapter_trainer.log_prototype_agreement_diagnostics(
                target_train_loader, diag_eval_model, args, device, class_centers, epoch
            )

        prior_recalib_freeze_epoch = getattr(args, 'prior_recalib_freeze_epoch', -1)
        prior_recalib_active = prior_recalib_freeze_epoch < 0 or epoch < prior_recalib_freeze_epoch
        if prior_recalibration and prior_recalib_active and (epoch % args.update_interval == 0):
            adapter_trainer.recalibrate_classifier_bias(
                target_train_loader, model, ema_model if args.use_ema else None, args, device,
                source_label_prior, original_classifier_bias,
                num_em_iters=getattr(args, 'prior_recalib_em_iters', 10)
            )

        if getattr(args, 'uncertainty_weighting', False) and (epoch % args.update_interval == 0):
            target_train_loader.dataset._update_video_list(select_all=True)
            alpha_warmup_epochs = getattr(args, 'alpha_warmup_epochs', 0)
            if alpha_warmup_epochs > 0 and epoch < alpha_warmup_epochs:
                alpha_start = getattr(args, 'alpha_start', 0.0)
                alpha_cur = alpha_start + (epoch / alpha_warmup_epochs) * (args.weight_alpha - alpha_start)
            else:
                alpha_cur = args.weight_alpha
            eval_model = ema_model.ema if args.use_ema else model
            adapter_trainer.compute_uncertainty_weights(
                target_train_loader, eval_model, args, device,
                class_centers, alpha=alpha_cur
            )
        elif args.filter_confidence and (epoch % args.update_interval == 0):
            target_train_loader.dataset._update_video_list(select_all = True)
            if epoch < args.r_warmup_epochs and args.r_warmup_epochs > 0:
                r_cur = args.r_start + (epoch / args.r_warmup_epochs) * (args.r - args.r_start)
            else:
                r_cur = args.r
            eval_model = ema_model.ema if args.use_ema else model
            adapter_trainer.sample_selection_step_multilabel(target_train_loader, eval_model, args, device, r_cur, class_centers=class_centers)
        elif args.filter_confidence:
            target_train_loader.dataset._update_video_list(select_all = False)
        else:
            target_train_loader.dataset._update_video_list(select_all = True)


        train_epoch_metrics, train_epoch_loss = adapter_trainer.train_one_epoch(\
            target_train_loader, model, ema_model, criterion_sbce, criterion_proto_ce, criterion_contrastive, criterion_im, \
            optimizer, epoch, args, device, class_centers)

        target_val_epoch_metrics, target_val_epoch_loss = validation.validate(target_val_loader, model, \
            epoch, args, device)

        if args.use_ema:
            target_val_epoch_metrics_t, target_val_epoch_loss_t = validation.validate(target_val_loader, ema_model.ema, \
                epoch, args, device)
            print("Epoch: [{}/{}] [Validation][Teacher Model] Target mAP: {} Target loss: {}".format(epoch, args.num_epochs, \
            target_val_epoch_metrics_t, target_val_epoch_loss_t))
            
        print("Epoch: [{}/{}] [Validation][Student Model] Target mAP: {} Target loss: {}".format(epoch, args.num_epochs, \
        target_val_epoch_metrics, target_val_epoch_loss))

        if run is not None:
            log_dict = {
                "adaptation/train_total_loss": train_epoch_loss[0],
                "adaptation/train_sbce_loss": train_epoch_loss[1],
                "adaptation/train_proto_ce_loss": train_epoch_loss[2],
                "adaptation/train_contrastive_loss": train_epoch_loss[3],
                "adaptation/train_im_loss": train_epoch_loss[4],
                "adaptation/train_mAP": train_epoch_metrics['mAP'],
                "adaptation/train_f1_label": train_epoch_metrics['f1_label'],
                "adaptation/train_f1_overall": train_epoch_metrics['f1_overall'],
                "adaptation/teacher_pseudo_f1_label": train_epoch_metrics['teacher_pseudo_f1_label'],
                "adaptation/teacher_pseudo_f1_overall": train_epoch_metrics.get('teacher_pseudo_f1_overall', 0),
                "adaptation/lr": current_lr,
                "[Validation][Student Model] Target mAP": target_val_epoch_metrics['mAP'],
                "[Validation][Student Model] Target F1 Label": target_val_epoch_metrics['f1_label'],
                "[Validation][Student Model] Target F1 Overall": target_val_epoch_metrics['f1_overall'],
                "epoch": epoch
            }
            if args.use_ema:
                log_dict["[Validation][Teacher Model] Target mAP"] = target_val_epoch_metrics_t['mAP']
            
            run.log(log_dict, step=epoch)
        
        # Track validation target best values
        if args.use_ema:
            if target_val_epoch_metrics_t['mAP'] > best_target_acc_t:
                best_target_acc_t = target_val_epoch_metrics_t['mAP']
                print("[Teacher] Found target best mAP {} at epoch {}.".format(best_target_acc_t, epoch))
        if target_val_epoch_metrics['mAP'] > best_target_acc_s:
            best_target_acc_s = target_val_epoch_metrics['mAP']
            print("[Student] Found target best mAP {} at epoch {}.".format(best_target_acc_s, epoch))

        # Save standard running checkpoint
        state_to_save = ema_model.ema.state_dict() if args.use_ema else model.state_dict()
        best_mAP = best_target_acc_t if args.use_ema else best_target_acc_s
        current_state = {
            'epoch': epoch + 1,
            'arch': args.arch,
            'state_dict': state_to_save,
            'optimizer': optimizer.state_dict(),
            'best_target_val_mAP': best_mAP,
            # 'state_dict' above holds the EMA teacher when --use-ema is set, but the
            # reported metric is the student's. Keep the student too so the released
            # checkpoint can reproduce the number in the paper.
            'student_state_dict': (model.module.state_dict()
                                   if hasattr(model, 'module') else model.state_dict()),
        }
        save_checkpoint(current_state, False, checkpoint_dir = save_dir, epoch = epoch + 1)

        # Model selection for saving model_best.pth.tar
        best_filename = '{}/model_best.pth.tar'.format(save_dir)
        if args.model_selection == 'last_epoch':
            torch.save(current_state, best_filename)
            best_selected_epoch = epoch
            best_selected_metrics = {
                "mAP_s": target_val_epoch_metrics['mAP'],
                "precision_label_s": target_val_epoch_metrics['precision_label'],
                "recall_label_s": target_val_epoch_metrics['recall_label'],
                "f1_label_s": target_val_epoch_metrics['f1_label'],
                "precision_overall_s": target_val_epoch_metrics['precision_overall'],
                "recall_overall_s": target_val_epoch_metrics['recall_overall'],
                "f1_overall_s": target_val_epoch_metrics['f1_overall']
            }
            if args.use_ema:
                best_selected_metrics.update({
                    "mAP_t": target_val_epoch_metrics_t['mAP'],
                    "precision_label_t": target_val_epoch_metrics_t['precision_label'],
                    "recall_label_t": target_val_epoch_metrics_t['recall_label'],
                    "f1_label_t": target_val_epoch_metrics_t['f1_label'],
                    "precision_overall_t": target_val_epoch_metrics_t['precision_overall'],
                    "recall_overall_t": target_val_epoch_metrics_t['recall_overall'],
                    "f1_overall_t": target_val_epoch_metrics_t['f1_overall']
                })
        elif args.model_selection == 'min_loss':
            current_train_loss = train_epoch_loss[0]
            if current_train_loss < min_train_loss:
                min_train_loss = current_train_loss
                print("==> Found new minimum training loss {:.4f} at epoch {}. Saving best model...".format(min_train_loss, epoch))
                torch.save(current_state, best_filename)
                best_selected_epoch = epoch
                best_selected_metrics = {
                    "mAP_s": target_val_epoch_metrics['mAP'],
                    "precision_label_s": target_val_epoch_metrics['precision_label'],
                    "recall_label_s": target_val_epoch_metrics['recall_label'],
                    "f1_label_s": target_val_epoch_metrics['f1_label'],
                    "precision_overall_s": target_val_epoch_metrics['precision_overall'],
                    "recall_overall_s": target_val_epoch_metrics['recall_overall'],
                    "f1_overall_s": target_val_epoch_metrics['f1_overall']
                }
                if args.use_ema:
                    best_selected_metrics.update({
                        "mAP_t": target_val_epoch_metrics_t['mAP'],
                        "precision_label_t": target_val_epoch_metrics_t['precision_label'],
                        "recall_label_t": target_val_epoch_metrics_t['recall_label'],
                        "f1_label_t": target_val_epoch_metrics_t['f1_label'],
                        "precision_overall_t": target_val_epoch_metrics_t['precision_overall'],
                        "recall_overall_t": target_val_epoch_metrics_t['recall_overall'],
                        "f1_overall_t": target_val_epoch_metrics_t['f1_overall']
                    })
            

    print("==> Training done!")
    print(f"[Baseline Source-Only]\n"
          f"  mAP:               {baseline_metrics['mAP']:.4f}\n"
          f"  Label Precision:   {baseline_metrics.get('precision_label', 0):.4f}\n"
          f"  Label Recall:      {baseline_metrics.get('recall_label', 0):.4f}\n"
          f"  Label F1:          {baseline_metrics.get('f1_label', 0):.4f}\n"
          f"  Overall Precision: {baseline_metrics.get('precision_overall', 0):.4f}\n"
          f"  Overall Recall:    {baseline_metrics.get('recall_overall', 0):.4f}\n"
          f"  Overall F1:        {baseline_metrics.get('f1_overall', 0):.4f}")
    
    if run is not None:
        run.summary["baseline_target/mAP"] = baseline_metrics['mAP']
        run.summary["baseline_target/precision_label"] = baseline_metrics.get('precision_label', 0)
        run.summary["baseline_target/recall_label"] = baseline_metrics.get('recall_label', 0)
        run.summary["baseline_target/f1_label"] = baseline_metrics.get('f1_label', 0)
        run.summary["baseline_target/precision_overall"] = baseline_metrics.get('precision_overall', 0)
        run.summary["baseline_target/recall_overall"] = baseline_metrics.get('recall_overall', 0)
        run.summary["baseline_target/f1_overall"] = baseline_metrics.get('f1_overall', 0)
        
        run.summary["adapted_target/student_best_mAP"] = best_target_acc_s
        if args.use_ema:
            run.summary["adapted_target/teacher_best_mAP"] = best_target_acc_t
            
        # Log the validation metrics of the selected best model
        run.summary["best_selected/epoch"] = best_selected_epoch
        run.summary["best_selected/student_mAP"] = best_selected_metrics["mAP_s"]
        run.summary["best_selected/student_precision_label"] = best_selected_metrics.get("precision_label_s", 0)
        run.summary["best_selected/student_recall_label"] = best_selected_metrics.get("recall_label_s", 0)
        run.summary["best_selected/student_f1_label"] = best_selected_metrics.get("f1_label_s", 0)
        run.summary["best_selected/student_precision_overall"] = best_selected_metrics.get("precision_overall_s", 0)
        run.summary["best_selected/student_recall_overall"] = best_selected_metrics.get("recall_overall_s", 0)
        run.summary["best_selected/student_f1_overall"] = best_selected_metrics.get("f1_overall_s", 0)
        
        if args.use_ema:
            run.summary["best_selected/teacher_mAP"] = best_selected_metrics["mAP_t"]
            run.summary["best_selected/teacher_precision_label"] = best_selected_metrics.get("precision_label_t", 0)
            run.summary["best_selected/teacher_recall_label"] = best_selected_metrics.get("recall_label_t", 0)
            run.summary["best_selected/teacher_f1_label"] = best_selected_metrics.get("f1_label_t", 0)
            run.summary["best_selected/teacher_precision_overall"] = best_selected_metrics.get("precision_overall_t", 0)
            run.summary["best_selected/teacher_recall_overall"] = best_selected_metrics.get("recall_overall_t", 0)
            run.summary["best_selected/teacher_f1_overall"] = best_selected_metrics.get("f1_overall_t", 0)

    if args.use_ema:
        print("==> [Target][Teacher] Best mAP {}".format(best_target_acc_t))
    print("==> [Target][Student] Best mAP {}".format(best_target_acc_s))
    print("=" * 70)

    # Append baseline (source only) and best model metrics to Google Sheet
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
        f"{args.filter_strategy} (ours)", 
        best_selected_metrics.get('mAP_s', 0), best_selected_metrics.get('precision_label_s', 0), 
        best_selected_metrics.get('recall_label_s', 0), best_selected_metrics.get('f1_label_s', 0), 
        best_selected_metrics.get('precision_overall_s', 0), best_selected_metrics.get('recall_overall_s', 0), 
        best_selected_metrics.get('f1_overall_s', 0)
    )

    with open("output-{}-{}.txt".format(args.source_dataset, args.target_dataset), "a") as text_file:
        if args.use_ema:
            text_file.write("lr: {}, ema: {}, r: {} [Target][Teacher] Best mAP {}\n".format(args.lr, args.ema_decay, args.r, best_target_acc_t))
        text_file.write("lr: {}, ema: {}, r: {} [Target][Student] Best mAP {}\n".format(args.lr, args.ema_decay, args.r, best_target_acc_s))
        


if __name__ == "__main__":

    parser = create_parser()
    
    args = parser.parse_args()
    main(args)



