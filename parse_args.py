import argparse
import yaml

def create_parser():

    
    parser = argparse.ArgumentParser()

    # Configs related to the dataset and adaptation mode (most important ones)
    parser.add_argument('--source_dataset',    type=str, help='Name of the source dataset')
    parser.add_argument('--target_dataset',    type=str, help='Name of the target dataset')
    parser.add_argument('--adaptation_mode',   type=str, help='Name of the adaptation types',
    choices = ['source_only', 'SLT'])
    parser.add_argument('--modality',   type=str, help='Name of the adaptation types',
    choices = ['RGB', 'Flow', 'Joint'])

    # Configs related to the model training
    parser.add_argument('--batch_size',        type=int, default = 1, help='Numbers of videos in a mini-batch')
    parser.add_argument('--num_workers',       type=int, default = 4, help='Number of subprocesses for dataloading')
    parser.add_argument('--num_classes',       type=int, default = 12, help='Number of total classes in the dataset')
    parser.add_argument('--opt',               type=str, default = 'sgd',  help='Name of optimizer')
    parser.add_argument('--lr',                type=float, default = 0.01, help='Learning rate')
    parser.add_argument('--backbone_lr',       type=float, default = None, help='Separate learning rate for the backbone group; None keeps a single flat rate (current behaviour)')
    parser.add_argument('--momentum',          type=float, default = 0.9, help='Momentum value in optimizer')
    parser.add_argument('--weight_decay',      type=float, default = 1e-4, help='Weight decay')
    parser.add_argument('--num_epochs',             type=int,   default = 1, help='Total number of epochs')
    parser.add_argument('--seed',              type=int, default = 9, help='seed for deterministic results')
    parser.add_argument('--print_freq',              type=int, default = 10, help='print frequency')
    parser.add_argument('--pretrained',        type=str, default = None, help='pretrained-weights path')
    parser.add_argument('--ckpt_path',        type=str, default = None, help='checkpoint path')
    parser.add_argument('--milestones',   type=int,   nargs='+',  help='Epoch values to change learning rate')
    parser.add_argument('--dropout',                type=float, default = 0.5, help='Learning rate')
    parser.add_argument('--clip_length',  type=int, default = 16, help='Number of frames within a clip')
    parser.add_argument('--gpu', default=None, type=int)
    parser.add_argument('--gamma',   type=float, default = 0.1, help='gamma factor for decreasing the learning rate') 
    parser.add_argument('--sampling_rate',  type=int, default = 1, help='frame sampling rate')
    # Data and log directories
    parser.add_argument('--data_path',    type=str, help='Path to train and test split files')
    parser.add_argument('--split_path',   type=str, help='Path to train and test split files')
    parser.add_argument('--save_dir',     type=str, help='Path to results directory')
    parser.add_argument('--comment',     type=str, default = "", help='Path to results directory')
    parser.add_argument('--gpus',   type=int, default = 1, help='number of gpus to be used')
    

    # Pseudo-labeling related arguments
    parser.add_argument('--pretrained_weight_path', type=str, default = None, help='pretrained path for the model')
    parser.add_argument('--source_pretrained_weight_path', type=str, default = None, help='pretrained path for the model')
    parser.add_argument('--adapted_pretrained_weight_path', type=str, default = None, help='pretrained path for the model')
    parser.add_argument('--pseudo_label_path', type = str, default = None, help = "path to the pseudo-labels generated")
    parser.add_argument('--r', type=float, default = 1., help='split ratio to select the noisy and clean samples')
    parser.add_argument('--r_start', type=float, default = 0.5, help='curriculum starting ratio for confidence selection')
    parser.add_argument('--r_warmup_epochs', type=int, default = 10, help='warmup epochs for curriculum selection')
    parser.add_argument('--tau', type=float, default = 0.9, help='confidence threshold for co-training')
    parser.add_argument('--use-ema', action='store_true', default=False, help='use EMA model')
    parser.add_argument('--no-use-ema', dest='use_ema', action='store_false', help='disable EMA model (overrides --use-ema)')
    parser.add_argument('--ema-decay', type=float, default = 0.99, help='decay variable for EMA')

    # adding argument specific to the EPic-kitchen
    parser.add_argument('--base_lr', type=float, default = 0.1, help='Learning rate')
    parser.add_argument('--warmup_start_lr', type=float, default = 0.01, help='Learning rate')
    parser.add_argument('--warmup_epochs', type=int,   default = 34, help='Total number of epochs')
    parser.add_argument('--lr_schedule', type=str, default='step', choices=['step', 'cosine', 'none'], help='learning rate decay schedule')
    
    parser.add_argument('--use_bce', action='store_true', default=False, help='use BCE loss instead of SBCE loss')
    parser.add_argument('--mp_infonce', action='store_true', default=False, help='ablation: replace the per-prototype prototype contrastive loss with a conventional multi-positive prototype InfoNCE (normalised over prototypes instead of samples)')
    
    parser.add_argument('--target_data_path', type=str, default=None, help='Path to target dataset')
    
    # Custom Hyperparameters
    parser.add_argument('--proto_threshold', type=float, default=0.5, help='Threshold for initializing class prototypes')
    parser.add_argument('--teacher_threshold', type=float, default=0.5, help='Threshold for dynamic pseudo-labels from EMA teacher')
    parser.add_argument('--distillation', action='store_true', default=False, help='Use soft probabilities instead of hard thresholds for teacher pseudo-labels')
    parser.add_argument('--no-distillation', dest='distillation', action='store_false', help='disable distillation (overrides --distillation)')
    parser.add_argument('--filter_confidence', action='store_true', default=False, help='Filter pseudolabels depending on confidence value (self-BCE loss Guided)')
    parser.add_argument('--filter_strategy', type=str, default='bce_loss', choices=['bce_loss', 'energy', 'balanced_energy', 'mc_dropout', 'mc_dropout_ups', 'mc_dropout_ups_normalized', 'label_mc_dropout_ups', 'label_energy', 'prototype_based', 'label_prototype_based'], help='Strategy for computing sample confidence score')
    parser.add_argument('--update_interval', type=int, default=1, help='Interval (in epochs) at which pseudo-labels and filtered samples are updated')
    parser.add_argument('--weight_sbce', type=float, default=1.0, help='Weight for SBCE loss')
    parser.add_argument('--weight_proto_ce', type=float, default=0.1, help='Weight for Prototype CE loss')
    parser.add_argument('--weight_contrastive', type=float, default=0.1, help='Weight for Prototype Contrastive loss')
    parser.add_argument('--weight_im', type=float, default=0.1, help='Weight for Multi-Label Information Maximization loss')
    parser.add_argument('--model_selection', type=str, default='last_epoch', choices=['last_epoch', 'min_loss'], help='Method for selecting the best model to save as model_best.pth.tar')
    parser.add_argument('--arch', type=str, default='resnet50', choices=['resnet50', 'resnet101', 'resnet18'], help='Backbone network architecture')
    
    # Experimental Flags
    parser.add_argument('--freeze_classifier', action='store_true', default=False, help='Freeze classifier head and only adapt backbone feature extractor')
    parser.add_argument('--no-freeze_classifier', dest='freeze_classifier', action='store_false', help='disable classifier freezing (overrides --freeze_classifier)')
    parser.add_argument('--proto_init_strategy', type=str, default='cpd', choices=['cpd', 'shot', 'cpd_faithful'], help='Strategy for initializing class prototypes: cpd (confidence-weighted, thresholded; the default used throughout), shot (global soft-weighted) or cpd_faithful (CPD Eq. 1-2 verbatim: exp weights normalized over the full batch, no threshold)')
    parser.add_argument('--num_proto_rounds', type=int, default=3, help='Number of iterative refinement rounds for SHOT prototype initialization')
    parser.add_argument('--static_prototypes', action='store_true', default=False, help='Keep class prototypes fixed during adaptation (not updated via SGD)')
    parser.add_argument('--no-static_prototypes', dest='static_prototypes', action='store_false', help='make prototypes learnable again (overrides --static_prototypes)')
    
    # Uncertainty Weighting
    parser.add_argument('--uncertainty_weighting', action='store_true', default=False, help='Use uncertainty-based continuous per-label weighting for SBCE loss instead of binary filtering')
    parser.add_argument('--weight_alpha', type=float, default=1.0, help='Power exponent for uncertainty weight smoothing (0=uniform, 1=linear, >1=aggressive)')
    parser.add_argument('--alpha_start', type=float, default=0.0, help='Starting alpha for uncertainty-weighting curriculum (0=uniform weights early on, while prototypes are still unreliable)')
    parser.add_argument('--alpha_warmup_epochs', type=int, default=10, help='Number of epochs to linearly ramp alpha from alpha_start to weight_alpha; 0 disables the curriculum (alpha is weight_alpha from the start)')
    parser.add_argument('--log_prototype_diagnostics', action='store_true', default=False, help='Read-only diagnostic: log AUC of prototype-similarity vs classifier pseudo-label and vs ground truth each update_interval; does not affect training')

    # Target label-prior recalibration (EM-based logit adjustment for the frozen classifier bias)
    parser.add_argument('--prior_recalibration', action='store_true', default=False, help='Recalibrate the (frozen) classifier bias each update_interval to match the target domain label prior, estimated via EM logit adjustment from the source label prior (Saerens et al., 2002)')
    parser.add_argument('--prior_recalib_em_iters', type=int, default=10, help='Number of EM iterations used to estimate the target label prior for bias recalibration')
    parser.add_argument('--prior_recalib_freeze_epoch', type=int, default=-1, help='Stop re-estimating/resetting the recalibrated bias after this epoch, keeping whatever correction was last computed; -1 = never freeze, keep recalibrating every update_interval throughout training')

    return parser