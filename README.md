# MPACT: Source-Free Domain Adaptation for Multi-Label Image Classification

Code and benchmark for *Source-Free Domain Adaptation for Multi-Label Image
Classification: A Framework, Baselines, and Benchmark*
([arXiv:2611.21107](https://arxiv.org/abs/2611.21107)).

The repository contains the MPACT implementation, the four single-label SFDA
baselines extended to multi-label, the NOTELA baseline, the label-derivation
scripts and the evaluation code, so that the benchmark can be reproduced rather
than only described.

Model checkpoints and experiment outputs are **not** included. Datasets are not
redistributed; see *Data* below for how to obtain and lay them out.

## Benchmark

Five adaptation tasks over six datasets:

| Task | Classes | Train | Val |
|---|---|---|---|
| UCM → AID | 17 | 1680 / 2400 | 420 / 600 |
| AID → UCM | 17 | 2400 / 1680 | 600 / 420 |
| VOC → Clipart | 20 | 2111 / 500 | 2221 / 500 |
| Clipart → VOC | 20 | 500 / 2111 | 500 / 2221 |
| Cityscapes → Foggy Cityscapes | 11 | 2975 | 500 |

## Setup

```bash
conda create -n mpact python=3.9
conda activate mpact
pip install torch torchvision numpy pillow scikit-learn wandb
export MPACT_DATA_ROOT=/path/to/data      # used by evaluate_all.py and the scripts
export WANDB_MODE=disabled               # optional: skip Weights & Biases entirely
```

## Data

Download each dataset from its original source and arrange it as
`$MPACT_DATA_ROOT/<NAME>/`:

| Dataset | Directory | Split definition |
|---|---|---|
| UCM | `UCM/Images`, `UCM/multilabels/LandUse_Multilabeled.txt` | **`splits/ucm_{train,val}.csv` in this repo** |
| AID | `AID/images_tr`, `AID/images_test`, `AID/multilabel .csv` | the two image folders |
| VOC | `VOC/VOCdevkit/...` | official `ImageSets/Main` |
| Clipart | `CLIPART_REAL/ImageSets/Main` | official `train.txt` / `test.txt` |
| Cityscapes, Foggy | `CITYSCAPES/`, `FOGGY_CITYSCAPES/` | `multilabels/{train,val}.csv`, generated below |

Multi-label annotations for UCM and AID come from Chaudhuri et al. and Hua et
al. respectively; the 11-class Cityscapes labels follow the DDA-MLIC protocol.

**UCM has no official validation split.** Ours is an 80/20 partition produced by
sorting image ids and shuffling with a fixed seed. It is reproduced in code, but
`splits/ucm_train.csv` and `splits/ucm_val.csv` are provided so results do not
depend on a shuffle being identical across Python versions.

Generate the Cityscapes multi-label CSVs once:

```bash
python scripts/generate_cityscapes_multilabels.py --data_root $MPACT_DATA_ROOT
python scripts/verify_cityscapes_labels.py          # optional sanity check
```

## Pipeline

Four stages. The example below is UCM → AID (17 classes); change
`--source_dataset`, `--target_dataset`, `--data_path` and `--num_classes` for
the other tasks.

### 1. Train the source model

```bash
python source_only_train.py \
  --source_dataset ucm --target_dataset aid \
  --adaptation_mode source_only \
  --data_path $MPACT_DATA_ROOT/UCM \
  --target_data_path $MPACT_DATA_ROOT/AID \
  --num_classes 17 --arch resnet101 \
  --num_epochs 50 --lr 0.01 --batch_size 32 \
  --num_workers 4 --save_dir ./results
```

### 2. Generate pseudo-labels

```bash
python generate_pseudo_labels.py \
  --source_dataset ucm --target_dataset aid \
  --data_path $MPACT_DATA_ROOT/AID \
  --num_classes 17 --arch resnet101 \
  --batch_size 32 --num_workers 4 --save_dir ./results
```

### 3. Adapt with MPACT

```bash
python adaptation.py \
  --source_dataset ucm --target_dataset aid --adaptation_mode SLT \
  --data_path $MPACT_DATA_ROOT/AID \
  --pseudo_label_path ./results/ucm_aid_resnet101/pseudo_annotations.json \
  --pretrained_weight_path ./results/ucm_aid_source_only_resnet101/checkpoints/checkpoint.pth.tar \
  --save_dir ./results/mpact --num_classes 17 --arch resnet101 --seed 1 \
  --num_epochs 45 --lr 0.0005 --batch_size 64 --num_workers 4 --gpus 1 \
  --r 1 --r_start 1 --r_warmup_epochs 30 \
  --ema-decay 0.995 --teacher_threshold 0.5 --proto_threshold 0.5 \
  --weight_sbce 0.5 --weight_proto_ce 0.1 --weight_contrastive 0.5 --weight_im 0.5 \
  --filter_confidence --filter_strategy label_prototype_based \
  --dropout 0.2 --update_interval 3 --lr_schedule cosine \
  --distillation --use-ema --model_selection last_epoch \
  --freeze_classifier --static_prototypes
```

Setting `--weight_contrastive 0` reproduces the λ_pca = 0 ablation of Table 5.

### 4. Adapt with a baseline

`--method` selects one of `shot`, `notela`, `ucon`, `nvc`, `ac_sfda`. Each runs
at its own published epoch budget: 15 for SHOT, 10 for NOTELA, 45 for the rest.
`--train_classifier` reproduces the published configuration of UCON, NVC-LLN
and AC-SFDA, which adapt the classifier head; omitting it gives the
frozen-head protocol of Section 6.2.

```bash
python baselines/adapt_baseline.py \
  --method shot \
  --source_dataset ucm --target_dataset aid --arch resnet101 \
  --num_classes 17 --data_path $MPACT_DATA_ROOT/AID \
  --pretrained_weight_path ./results/ucm_aid_source_only_resnet101/checkpoints/checkpoint.pth.tar \
  --save_dir ./results/shot --seed 1 \
  --num_epochs 15 --batch_size 64 --lr 0.001 --lr_schedule cosine \
  --dropout 0.0 --beta 0.3 \
  --pseudo_label_rounds 3 --pseudo_label_interval 1 \
  --model_selection last_epoch --num_workers 4 --gpus 1
```

## Evaluation

mAP, label-based F1 and overall F1 at threshold 0.5, on the target validation
split. Every number in the paper is the last-epoch student model, averaged over
seeds 1, 2 and 9, with standard deviations reported as population values.

```bash
python evaluate_all.py
```

## Notes

- Training runs log to [Weights & Biases](https://wandb.ai) by default, which
  will prompt for a login on first use. Set `WANDB_MODE=disabled` to skip it,
  or `WANDB_MODE=offline` to log locally without an account. The project name
  is inherited from the CleanAdapt codebase and is unrelated to the contents of
  this repository.
- Results are optionally appended to a Google Sheet. Without `MPACT_SHEET_ID`
  set and a `credentials.json` present, this is skipped and a warning is
  printed; nothing else depends on it.
- This code builds on the CleanAdapt codebase of Dasgupta et al., *Source-free
  video domain adaptation by learning from noisy labels*, Pattern Recognition
  161 (2025) 111328. The video-specific components have been removed; what
  remains is the adaptation framework restructured for multi-label targets.
- `dataset/transforms.py` is adapted from
  [pytorch-i3d](https://github.com/piergiaj/pytorch-i3d) and carries its
  original attribution.

## License

MIT. Portions derive from the CleanAdapt codebase of Dasgupta et al., used
under the MIT License with the permission of its authors.

## Citation

```bibtex
@article{buyukbas2026mpact,
  title   = {Source-Free Domain Adaptation for Multi-Label Image
             Classification: A Framework, Baselines, and Benchmark},
  author  = {B\"uy\"ukba\c{s}, Salih Numan and Aptoula, Erchan and
             Thota, Mamatha and Bosilj, Petra},
  journal = {arXiv preprint arXiv:2611.21107},
  year    = {2026}
}
```
