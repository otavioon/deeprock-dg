# DeepRock: a seismic benchmark for foundation models and domain generalization

DeepRock is a benchmark for evaluating backbones (foundation models such as SFM,
or CNNs such as DeepLabV3) on seismic interpretation tasks: facies, faults, salt,
channels, seismic attributes and super-resolution.

You bring a **backbone**. DeepRock adds a **prediction head**, trains with a
**training algorithm** (ERM, or a domain-generalization algorithm such as RSC),
evaluates the checkpoints with the task's protocol and metrics, and saves
everything needed to reproduce the run.

```text
             ┌──────────── model ────────────┐
input  ──►  backbone ──► adapter ──► prediction head ──► output
                                       ▲
           algorithm (ERM, RSC, ...) defines how the model is trained
```

- **[Quick start](#quick-start)**: run a first experiment.
- **[Four ways to run](#four-ways-to-run)**: CLI, Python library, evaluation scripts and Slurm.
- **[Outputs](#outputs)**: what is saved for each run.
- **[Algorithms](#training-algorithms)**: ERM and RSC, and how to configure them.
- **[Tasks and datasets](#tasks-and-datasets)**: what is evaluated and how the data is prepared.
- **[API.md](API.md)**: internals, and how to add algorithms, tasks or backbones.

---

## Contents

- [Setup](#setup)
- [Quick start](#quick-start)
- [Four ways to run](#four-ways-to-run)
  - [1. As a Python library](#1-as-a-python-library)
  - [2. Command line (jsonargparse)](#2-command-line-jsonargparse)
  - [3. Evaluation scripts (DeepLab / SFM / NCS / DINOv2)](#3-evaluation-scripts-deeplab--sfm--ncs--dinov2)
  - [4. Slurm](#4-slurm)
- [Outputs](#outputs)
- [Training algorithms](#training-algorithms)
- [Checking the status of experiments](#checking-the-status-of-experiments)
- [Monitoring training metrics](#monitoring-training-metrics)
- [Predictions and visualization](#predictions-and-visualization)
- [Leaderboard tables (Python / CSV)](#leaderboard-tables-python--csv)
- [`benchmark()` options](#benchmark-options)
- [Tasks and datasets](#tasks-and-datasets)
- [Preparing the datasets](#preparing-the-datasets)
- [Repository structure](#repository-structure)
- [References](#references)

---

## Setup

### Environment

Experiments run inside a Singularity/Apptainer image with PyTorch, Lightning,
[Minerva](https://github.com/discovery-unicamp/Minerva), timm and jsonargparse
installed:

| Cluster | Image | Datasets |
|---|---|---|
| Discovery | `/home/shared/singularity/amd64/deeprock/slim/MINERVA_v0_3_9-beta-SPINN_v0_0_1.sif` | `/home/shared/deeprock_datasets/` |
| Tatu (Slurm) | `/tatu/unicamp_spfm/singularity/spfm+mlflow_2.sif` (with `spfm` and MLflow access, needed by the registry models) | `/tatu/unicamp_spfm/datasets/DeepRock` |

Run commands from the repository root, with the repository on `PYTHONPATH`:

```bash
apptainer exec --nv -B /home/shared/deeprock_datasets/ --env PYTHONPATH=$(pwd) \
    /home/shared/singularity/amd64/deeprock/slim/MINERVA_v0_3_9-beta-SPINN_v0_0_1.sif \
    python -u <script>.py [args]
```

To use your own environment instead, install `requirements.txt` plus `torch`,
`lightning`, `torchmetrics`, `timm` (for SFM) and `jsonargparse` (for the CLI).

### Data

`data_dir` must contain the **processed** datasets:

```text
<data_dir>/processed/<task>/<dataset>/<partition>/{train,val,test}/...
# e.g. /home/shared/deeprock_datasets/processed/salt/tgs/partition_method_random/train/
```

The processed datasets already exist on both clusters. To build them from the
raw data, see [Preparing the datasets](#preparing-the-datasets).

### Fault (Thebe) BSDS evaluation (optional)

The Thebe task can also be scored with the original py-bsds500 backend of An et al.
Build it once, then pass its path as `bsds_path`:

```bash
python deeprock/utils/setup_bsds.py     # -> .cache/an_pybsds500/CNNforFaultInterpretation/py-bsds500
```

---

## Quick start

Train and evaluate a randomly initialized DeepLabV3 backbone (frozen) with an
ASPP head on salt segmentation (TGS), from the repository root:

```bash
./test_deeprock_erm.sh --epochs 1 --debug     # ERM, 1 epoch of 10 batches (quick check)
./test_deeprock_rsc.sh --epochs 1 --debug --algorithm-kwargs '{"warmup_epochs": 0}'   # same with RSC (no warmup)
./test_deeprock_erm.sh                        # ERM, 100 epochs
./test_deeprock.sh --help                     # all options
```

Arguments added after the script name replace the script's own values.

Results go to `logs_teste/<algorithm>/salt/tgs/0/`. See [Outputs](#outputs).

---

## Four ways to run

All four call the same function, `deeprock.main.benchmark()`.

### 1. As a Python library

Use this when you have your own backbone in Python.

```python
import torch
from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone
from deeprock.main import benchmark

backbone = DeepLabV3Backbone(pretrained=False)   # any nn.Module: (B, C, H, W) -> (B, D, h, w)

benchmark(
    backbone=backbone,
    task="salt:tgs",                              # see "Tasks and datasets"
    data_dir="/home/shared/deeprock_datasets/",
    logs_dir="logs/my_experiment",
    prediction_head="aspp",                       # linear | mlp | aspp | pup | an nn.Module
    algorithm="erm",                              # erm | rsc
    epochs=100,                                   # or max_steps=...
    learning_rate=1e-4,                           # or (backbone_lr, head_lr)
    freeze_backbone=False,
    norm="znorm",                                 # per-sample normalization: znorm | clipnorm | None
    model_resolution=16,                          # inputs are padded to a multiple of this
    channels=3,                                   # input channels the backbone expects
    devices=1,
    execution_id=0,                               # run id, also used as the random seed
)
```

#### Train with RSC instead of ERM

```python
benchmark(..., algorithm="rsc",
          algorithm_kwargs={"rsc_f_drop_factor": 1/3, "rsc_b_drop_factor": 1/3, "warmup_epochs": 5})
```

#### Backbones whose output is not a `(B, D, h, w)` feature map (e.g. ViTs)

Pass an **adapter**, a function `(backbone, x, task_type) -> features`:

```python
def vit_adapter(backbone, x, task_type):
    tokens = backbone.forward_features(x)[:, 1:, :]          # drop CLS: (B, N, D)
    h, w = x.shape[-2] // 16, x.shape[-1] // 16
    return tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w)  # (B, D, h, w)

benchmark(backbone=my_vit, backbone_adapter=vit_adapter, model_resolution=16, channels=1, ...)
```

A ready-made SFM backbone and adapter are in `deeprock/backbones/sfm.py`.

#### Save the full config (recommended)

`deeprock.cli.run_benchmark` takes the same arguments. It also saves every
argument to `config.yaml`, in the same format as the CLI:

```python
from deeprock.cli import run_benchmark

run_benchmark(
    backbone=backbone,
    backbone_config={                              # how to rebuild the backbone (saved in config.yaml)
        "class_path": "minerva.models.nets.image.deeplabv3.DeepLabV3Backbone",
        "init_args": {"pretrained": False},
    },
    run_metadata={"backbone_weights": "/path/to/weights.pth"},   # free-form, saved in run_info.yaml
    task="salt:tgs", data_dir="...", logs_dir="...", epochs=100,
)
```

#### Other useful options

```python
benchmark(..., dry_run=True)                 # build the model and check the shapes, nothing else
benchmark(..., debug_mode=True)              # 10 batches per stage
benchmark(..., stages="evaluate")            # only evaluate existing checkpoints
benchmark(..., skip_completed=True)          # skip stages already finished (TRAIN_DONE / EVALUATE_DONE)
benchmark(..., subset_type="random", subset_size=100, max_steps=1000)   # few-shot
benchmark(..., fast_mode=True)               # only the best-val checkpoint; only the main test metric (non-binary tasks)
benchmark(..., resume=False)                 # start over instead of resuming an interrupted training
```

**Resuming (default on):** when a run has `TRAIN_START` but no `TRAIN_DONE`
and `checkpoints/last.ckpt` exists, training continues from it (optimizer,
scheduler, epoch/step, checkpoint callbacks). It uses the batch size of the
interrupted run, and the earlier rows of `train/metrics.csv` and
`device_stats/` are kept. `run_info.yaml` records `training.resumed_from`.
The eval scripts take `--no-resume`, and `eval_toptop.sh` takes `--resume off`.
The data order after resuming differs from an uninterrupted run.
Note: `--skip-running` in the submit scripts skips runs that look like they
are still training, so interrupted runs it skips are not resumed.

### 2. Command line (jsonargparse)

`deeprock/cli.py` exposes every `benchmark()` argument on the command line.
Objects such as the backbone are given as a `class_path` plus `init_args`:

```bash
python -m deeprock.cli \
    --backbone minerva.models.nets.image.deeplabv3.DeepLabV3Backbone \
    --backbone.pretrained false \
    --task facies:aicrowd_seamai_augmented \
    --data_dir /home/shared/deeprock_datasets/ \
    --logs_dir logs_cli \
    --prediction_head linear \
    --algorithm rsc --algorithm_kwargs '{"warmup_epochs": 5}' \
    --epochs 1 --learning_rate 1e-3 --norm znorm --devices 1

python -m deeprock.cli --help                       # all options
python -m deeprock.cli --print_config [args] > exp.yaml   # write a config file
python -m deeprock.cli --config exp.yaml            # run from a config file
```

Each run saves its config as `<run>/config.yaml`, so you can rerun it with
`--config`. Pretrained weights loaded in Python are not part of `config.yaml`;
they are listed in `run_info.yaml` under `extra`.

### 3. Evaluation scripts (DeepLab / SFM / NCS / DINOv2 / DINOv3)

`eval_deeplab.py`, `eval_sfm.py`, `eval_ncs.py`, `eval_dinov2.py` and `eval_dinov3.py` run the benchmark protocol for one backbone,
in one of two modes:

- `--eval regular`: train on the full training set for 100 epochs.
- `--eval fewshot`: for each subset type and size in `sizes.yaml`, train for
  `(train_samples // batch_size) * 100 // 10` steps.

```bash
# DeepLabV3, pretrained, full fine-tuning, ASPP head, ERM
python eval_deeplab.py --eval regular --prediction-head aspp --seed 0

# Same with RSC and a frozen backbone
python eval_deeplab.py --eval regular -p aspp --freeze --algorithm_config rsc_default --seed 0

# Few-shot, random subsets only
python eval_deeplab.py --eval fewshot -p aspp --subset_type random --stages train+evaluate

# SFM / NCS / DINOv2 / DINOv3: models of the MLflow registry (models_registry.csv),
# chosen with --model <registry name> (default: the first one of the family)
python eval_sfm.py --model sfm-vitmae-vitl-224 --eval regular -p pup --seed 1

# SFM with the original implementation (ViT built for the task's image size, weights
# loaded from deeprock/backbones/sfm.py SFM_CHECKPOINTS, not the registry); --vit b|l
python eval_sfm_original.py --vit l --eval regular -p pup --seed 0

# Pretrained CNN segmentation models (encoder + decoder, DEFAULT weights; the head
# replaces the last classifier layer): upernet-convnext-large|base, deeplabv3-resnet101
python eval_conv.py --model upernet-convnext-base --eval regular --seed 0
python eval_ncs.py --eval regular -p pup --seed 0
python eval_dinov2.py --model meta-dinov2-vitl4reg-lvd142M -p pup --seed 0
python eval_dinov3.py --model spfm-dinov3-vitl-unamss-lvd_init-1node -p pup --seed 0

python eval_sfm.py --help
```

| Option | Meaning |
|---|---|
| `--eval regular\|fewshot` | Evaluation protocol (default `regular`) |
| `-p, --prediction-head` | DeepLab: `linear mlp aspp linear-regression mlp-regression`. SFM/NCS/DINOv2/DINOv3: `pup` instead of `aspp`. The `-regression` variants use a small head whose output is not interpolated. Default: `linear-regression` (regular), `linear` (fewshot) |
| `-r, --random` / `-f, --freeze` | Random-initialized backbone (DeepLab only) / frozen backbone |
| `-s, --seed` | Seed, also the run id (`execution_id`) |
| `-a, --algorithm_config` | Name from `algorithm_configs.yaml` (default `erm_plusplus_fixed`) |
| `--lr` | Learning rate (default `1e-4`) |
| `--tasks` | Subset of the script's tasks (`task_images` in the script) |
| `--stages`, `--[no-]skip-completed` | Override the per-mode defaults |
| `--skip-running` | Skip runs that are training: `TRAIN_START` without `TRAIN_DONE`. A run that crashed during training looks the same and is skipped too (re-run it without the flag). `eval_toptop.sh --skip-running`; on in the `submit_all_*.sh` scripts (`SKIP_RUNNING`) |
| `--[no-]batch-size-finder` | Search the largest training batch size that fits in memory before training. Overrides the algorithm config's `batch_size_finder` (default: on) |
| `--[no-]lr-plateau` | ReduceLROnPlateau on `val_loss` (factor 0.5, patience 5 validations). Overrides the algorithm config's `reduce_lr_on_plateau` (default: on) |
| `--progress-bar-refresh-rate N` | Show the progress bar every `N` steps (`0` = off). Default: 20 for regular, 50 for fewshot |
| `--subset_type` | (fewshot) `random`, `binary_tree` |
| `-m, --model NAME` | (SFM, NCS, DINOv2, DINOv3) MLflow registry name: a row of `models_registry.csv` whose `pretrain` is the script's family (default: the first one). Also the `<model>` part of the log folder |

**Registry models.** `models_registry.csv` lists the models (`pretrain,backbone,registry,domain,reference`);
the eval scripts load them with `spfm.mlflow.load_model(<registry>)`
(`deeprock/backbones/registry.py`, `RegistryBackbone` + `registry_adapter`; shared spec in `eval_registry.py`).
Patch size (`model_resolution`) and input channels are read from the loaded model. All are pretrained at
224 × 224: other input sizes use interpolated positional embeddings (RoPE for DINOv3). To add a model, add a row
(`pretrain` = `sfm`, `ncs`, `dinov2` or `dinov3`); the submit scripts pick it up.
`test_registry_models.sh` (Slurm, or `bash` on a GPU node) trains every model for 3 epochs × 10 train/val
batches on `facies:f3`, `facies:aicrowd_seamai` and `salt:tgs` and summarizes the crashes
(`logs_test_registry/summary.txt`).

Logs go to `logs/` (regular), `logs_fewshot/` (DeepLab fewshot) or
`logs_fewshot_<sfm|ncs|dinov2|dinov3>/` (registry models fewshot), under a folder named after the experiment
(`<prefix>` = `deeplab` or the registry name, e.g. `sfm-vitmae-vitb-224`):

```text
logs/deeplab__aspp__pretrain__fullft__lr=0.001__algo=rsc_fixed/facies/aicrowd_seamai/0/
     └prefix┘  └head┘ └weights┘ └train┘ └ lr  ┘  └algorithm config┘ └task┘ └dataset┘ └seed┘
logs_fewshot/deeplab__linear__pretrain__fullft__lr=0.0001__algo=erm_fixed__subset=random__perc=10/...
```

The parts are separated by `__` (registry names may contain `_`). Every folder
name includes the learning rate and the algorithm config (`algo=erm_fixed`,
`algo=rsc_fixed`, ...), which fixes the algorithm and the training options.
Runs from before this format (`deeplab_aspp_pretrain_fullft[_lr=...]_algo=...`,
`_lr` only when lr ≠ 1e-4) are still parsed by the monitor and `analysis/utils.py`.

### 4. Slurm

```bash
# One job
sbatch ./eval_deeplab_toptop.sh --seed 0 --exp 0 --eval regular --head aspp --lr 1e-3 --algorithm_config rsc_default
sbatch ./eval_sfm_toptop.sh --model sfm-vitmae-vitb-224 --seed 0 --exp 0 --eval fewshot --head pup
sbatch ./eval_sfm_original_toptop.sh --vit b --seed 0 --exp 0 --eval regular --head pup
sbatch ./eval_conv_toptop.sh --model deeplabv3-resnet101 --seed 0 --exp 0 --head linear
sbatch ./eval_ncs_toptop.sh --seed 0 --exp 0 --eval regular --head pup
sbatch ./eval_dinov2_toptop.sh --model meta-dinov2-vitl4reg-lvd142M --seed 0 --exp 0 --eval regular --head pup
sbatch ./eval_dinov3_toptop.sh --model meta-dinov3-vitb-lvd1689m --seed 0 --exp 0 --eval regular --head pup

# Many jobs (edit the lists at the top of each file); the registry ones submit
# every model of their family in models_registry.csv (MODELS)
./submit_all_deeplab.sh
./submit_all_sfm.sh
./submit_all_sfm_original.sh
./submit_all_conv.sh
./submit_all_ncs.sh
./submit_all_dinov2.sh
./submit_all_dinov3.sh

# Smoke test of all registry models (3 epochs x 10 batches; crash summary)
sbatch ./test_registry_models.sh
```

`--exp` selects the backbone setup: `0` pretrained + fine-tune, `1` pretrained +
frozen, `2` random + fine-tune, `3` random + frozen. The wrapper scripts call
`eval_toptop.sh` (run `./eval_toptop.sh --help` for all options). Its
`TASKS` variable (one list for every backbone; default: both facies variants; empty = the script defaults) chooses which tasks run. Submit from the
repository root.

---

## Outputs

Each run (task, seed) gets its own folder:

```text
<logs_dir>/<task>/<dataset>/<execution_id>/
├── config.yaml            # every benchmark() argument (reload with `python -m deeprock.cli --config`)
├── run_info.yaml          # values resolved at runtime: batch sizes, dataset sizes, shapes,
│                          #   parameter counts, versions, git commit, and your run_metadata;
│                          #   updated when training starts (batch size actually used, `loop`:
│                          #   train/val batches, total steps, validation schedule, batch size
│                          #   finder result) and after it (progress, LR reductions)
├── outputs/               # copies of stdout/stderr: {stdout,stderr}_<stages>_<timestamp>.log
├── TRAIN_START, TRAIN_DONE, EVALUATE_DONE    # stage markers (timestamps)
├── checkpoints/
│   ├── best-val-epoch=..-step=..-val_loss=....ckpt     # lowest validation loss
│   ├── best-train-epoch=..-step=..-train_loss=....ckpt # lowest training loss
│   └── last.ckpt                                       # end of training (full state)
├── train/metrics.csv      # one row per epoch: train_*, val_* and, for facies, test_*
│                          #   (test set loss/metrics evaluated at every validation)
├── device_stats/metrics.csv   # GPU memory (allocated/reserved/peak MB), GPU utilization,
│                              #   temperature, power (if NVML), every N steps (train + val)
│                              #   or at the next batch after 30 s without a row; with timestamp
└── evaluate/
    ├── best_val/metrics.csv       # test metrics of each checkpoint
    ├── best_train/metrics.csv
    └── last/
        ├── metrics.csv
        ├── th_search.json         # binary tasks: threshold chosen on validation
        └── bsds_original.json     # faults:thebe with bsds_path: py-bsds500 results
```

- **Binary tasks** first pick, on the validation set, the probability threshold
  that maximizes IoU (searching 0.05 to 0.95), then report test metrics at that
  threshold.
- **`faults:thebe`** is scored with BSDS (ODS/OIS/AUPRC) on full panels.
- With `fast_mode`, only the best-validation checkpoint is saved and evaluated.

---

## Training algorithms

| Name | Algorithm | Options (`algorithm_kwargs`) |
|---|---|---|
| `erm` | Empirical Risk Minimization: minimizes the task loss. Same as training without the algorithm API. | none |
| `erm_plusplus` | ERM++ (Teterwak et al., 2023): ERM with a head-only warm-up (the prediction head: ASPP for DeepLab, PUP for the ViTs), a simple moving average (SMA) of the weights used for validation, test and checkpoint evaluation, and optionally the LARS optimizer. Uses the model's learning rates. | `head_steps` (head-only steps, default 0), `sma_start_iter` (step where averaging starts, default 0.05), `use_sma_for_prediction` (default true), `use_lars` (default false), `weight_decay` (default 0), `optimizer_kwargs` / `head_optimizer_kwargs` (e.g. LARS `momentum`, `trust_coefficient`). Steps: an int is a number of steps, a float in [0, 1] a fraction of the training steps |
| `rsc` | Representation Self-Challenging (Huang et al., ECCV 2020), adapted to dense prediction. In each step it mutes the feature channels with the largest gradient for the true class, and the model trains on these "challenged" features. | `rsc_f_drop_factor` (fraction of channels muted, default 1/3), `rsc_b_drop_factor` (fraction of the batch that is masked, default 1/3), `warmup_epochs` (initial epochs trained with plain ERM, default 0) |

The evaluation scripts read named configs from `algorithm_configs.yaml`:

```yaml
erm_fixed:                         # task batch size, constant learning rate
  algorithm: erm
  batch_size_finder: false         # optional, default true
  reduce_lr_on_plateau: false      # optional, default true

rsc_fixed:
  algorithm: rsc
  algorithm_kwargs:
    rsc_f_drop_factor: 0.333
    rsc_b_drop_factor: 0.333
    warmup_epochs: 5
  batch_size_finder: false
  reduce_lr_on_plateau: false

erm_plusplus_fixed:                # default of the eval scripts and submit_all_*.sh
  algorithm: erm_plusplus
  algorithm_kwargs:
    use_lars: true
    head_steps: 0
    sma_start_iter: 0.05           # 5% of the training steps
    use_sma_for_prediction: true
    weight_decay: 0.0
    optimizer_kwargs:
      trust_coefficient: 0.02      # LARS
  batch_size_finder: false
  reduce_lr_on_plateau: false
```

A config can also set `batch_size_finder_kwargs` (e.g. `max_batch_size: 256`)
and `reduce_lr_on_plateau_kwargs` (e.g. `patience: 10`, `factor: 0.3`).
Unknown keys are rejected. The command-line flags `--[no-]batch-size-finder` /
`--[no-]lr-plateau` (or `--batch-size-finder on|off` in the Slurm scripts)
override a config. The folder name only carries the config name
(`__algo=<name>`), so use a new config name for each
combination of options.

To try a new setting, add an entry (e.g. `rsc_warmup10`) and pass
`--algorithm_config rsc_warmup10`. To implement a new algorithm, see
[API.md](API.md#adding-a-new-algorithm).

---

## Checking the status of experiments

```bash
./check_status.sh --log-dir logs                          # all experiments
./check_status.sh -l logs -q "model.str.contains('rsc') and run == 0"
./check_status.sh -l logs logs_fewshot -s task run -e train_date eval_date
./check_status_fewshot.sh                                 # SFM fewshot table (logs_fewshot_sfm)
```

For each experiment, task and run (0–2), this prints the training status, the
last epoch, which checkpoints have been evaluated, the dates, and an `anomaly`
flag (set when an evaluation is older than the training it evaluates).

| Option | Meaning |
|---|---|
| `-l, --log-dir` | One or more log roots |
| `-q, --query` | pandas query, e.g. `"train_completed == False"` |
| `-s, --sort` / `-a, --sort-asc` | Sort columns / ascending flags |
| `-c, --columns` / `-e, --exclude-cols` | Choose and order columns / hide columns |
| `-t, --table-only` | Print only the table |

---

## Monitoring training metrics

`monitor_metrics.py` serves a small interactive page that plots each run's `train/metrics.csv`
of any runs, live:

```bash
python monitor_metrics.py                              # watches logs/, logs_fewshot/, logs_fewshot_sfm/, logs_teste/
python monitor_metrics.py --log-dir logs logs_fewshot --port 8050
./monitor_metrics.sh --log-dir logs logs_fewshot    # same, inside the apptainer/singularity image
# on a cluster node, then open http://localhost:8050 on your machine:
ssh -L 8050:localhost:8050 <node>
```

- **What is read:** a run is a folder with its own `train/metrics.csv` (or
  `TRAIN_START`). Values, in charts and the leaderboard, come only from that
  file. `evaluate/<ckpt>/metrics.csv` is only checked to show the
  evaluating/evaluated status. Folders inside a run (`evaluate/`, `outputs/`,
  `device_stats/`, `checkpoints/`) are never listed as runs.
- **Runs:** pick up to 16 runs in the sidebar. Runs 1–8 each get their own
  hue; runs 9–16 get darker shades of the same hues. Each run keeps its color
  while selected. The sidebar also shows each run's status (training /
  stalled? / trained / evaluating / evaluated; see the leaderboard) and when it
  last wrote anything. The filter is
  case-insensitive and matches anywhere in the run path. It accepts wildcards
  (`*` any text, `?` one character, e.g. `sfm*pretrain*`) and regular
  expressions (e.g. `rsc|erm_default`, `lr0[1-3]`): a run is shown when
  either form matches. A pattern that is neither is flagged and matched as
  plain text.
  More log folders can be added from the page; the × after a folder name
  stops watching it (its runs leave the list, nothing is deleted).
- **Panes:** each pane plots one or more metrics for every selected run (color
  = run, dash = metric). Use **New pane** to watch other metrics of the same
  runs. Each pane can also switch to a log-scale y axis or a table view.
- **X axis:** `epoch (step)`, or `step`. Hover for a crosshair with the values
  of every series. The **Tooltip / Below / Off** switch chooses where these
  values appear: a box pinned to the chart corner away from the pointer, a
  strip under each chart (nothing covers the plot), or nowhere (crosshair and
  markers only).
- **Tables:** the **Table** toggle on a pane lists the values with separate
  `epoch` and `step` columns. Value columns are grouped by run (a header with
  the run's color line spanning its metrics), with one column per metric below
  it. Click a metric header to sort by it (numerically; empty cells last; click
  again to reverse). Click a run header to sort by its metrics in turn. The
  default order is epoch. **Join rows
  of the same epoch** shows one row per epoch, using each column's last value
  in that epoch, without the step column. That fills the gaps between metrics
  logged at different steps.
- **Hover readout:** one line per run (a solid line in the run's color),
  with one value per metric, each preceded by the metric's dash key.
- **Arranging panes:** drag a pane by its grip (⠿, left of the title) onto
  another pane; it is placed before or after it, as shown by the marker. With
  the keyboard, focus the grip and press Alt + arrow keys. Expanding or
  collapsing a pane scrolls it into view and focuses it.
- **Leaderboard** (tab next to *Charts*): one row per run, one column per
  metric.
  - **Rows:** all runs matching the sidebar filter, or only the selected
    runs. Each run's `metrics.csv` is merged into one row per epoch, keeping
    each metric's last value in that epoch.
  - **Picking the epoch:** a criterion picks one epoch per run: **min
    val_loss** (default), **last epoch**, **min train_loss**, or a custom
    **min/max of any metric** (*+ Custom criterion…*; custom ones are kept
    and can be removed).
  - **Evaluation results:** with *Evaluation results
    (evaluate/<ckpt>/metrics.csv)* checked, each run shows instead its final
    test results from `evaluate/<ckpt>/metrics.csv` (`epoch_test_<metric>`
    shown as `test_<metric>`, plus `test_loss`), and *Row per run* picks the
    checkpoint (`best_val`, `best_train`, `last`, ...). Unfinished
    evaluations are left empty; the *evaluated* column shows when the file
    was written.
  - **Run state:** the **status** and **current epoch** columns show
    whether a run is still going.
    - **status** follows the stage files of `benchmark()`:
      - *training*: `TRAIN_START` or `train/metrics.csv` exists;
      - *trained*: `TRAIN_DONE`;
      - *evaluating*: some `evaluate/<ckpt>/metrics.csv`, no `EVALUATE_DONE`;
      - *evaluated*: `EVALUATE_DONE`;
      - *stalled?*: training, but nothing written to `metrics.csv` or the
        `outputs/*.log` copies for longer than a threshold (⚙, default 30 min).
    - **⚠** marks an evaluation that is older than its training metrics (as
      in `check_status.py`). Hover a status for start/finish times and the
      evaluated checkpoints.
    - **current epoch** is the latest epoch logged, shown as `6 / 99` when
      `run_info.yaml` gives the planned epochs (both 0-based).
    - **updated** is the time since the run last wrote anything.
    - **picked epoch/step** are the epoch and step the criterion chose.
  - **Split run name into columns:** breaks
    `<model>_<head>_<pretrain>_<scenario>[_<key>=<value>…]/<task>/<dataset>/<run_no>`
    into sortable columns: model, head, pretrain, scenario, algo, args, task,
    dataset and run no. `args` holds the other `key=value` parts, e.g.
    `lr=0.001` or `subset=random perc=10`. A log root column is added when
    there are several log folders.
  - **Aggregate runs:** one row per experiment, grouping runs that differ only
    in the run number.
    - Each row shows the runs, the **count**, a combined status (e.g.
      `2 evaluated · 1 training`), and **mean ± std** for every metric (sample
      std; a single run shows just its value). Hover a cell for each run's
      value.
    - Sorting and *Highlight best* use the mean. The CSV has
      `<metric>_mean`, `<metric>_std` and `<metric>_n` columns.
  - **Status filter:** show only runs with the chosen statuses (several can be
    combined; each shows its count; none = all). It applies before
    aggregation.
  - **Columns:** choose the metric columns; the criterion's metric is always
    shown and tinted. Click a header to sort (empty values last), and drag a
    header's right edge to resize (double-click resets).
  - **Column value filters:** the funnel in a column header (shown on hover,
    tinted when active) opens a checkbox list of that column's values, as
    displayed, with their row counts (counted with the other filters), a
    search box and All / None / Clear filter. Unchecked values are hidden.
    Active filters are listed under *Columns* (clear one or all). They apply
    after aggregation, to the cell text (e.g. `mean ± std`).
  - **Group by:** pick run-name fields (model, head, pretrain, scenario,
    algo, task, dataset, run_no, root, status, and each `key=value` part of
    the name such as `lr`); more than one nests them (`+ Then by`). Each
    group gets its own table under a bar with its values and row count.
    Clicking a header sorts only that group (*Reset sort* goes back to the
    default; *Sort all groups so* makes it the default and clears the
    per-group sorts). *Top N per group* limits every group's rows after
    sorting, and each group's *Rows* menu overrides it. *Picked by* (shown
    when a limit is set) chooses which rows a limit keeps: the first ones of
    the group's sort (default), or the lowest/highest of any column (e.g.
    *Top 1* picked by highest `test_mIoU` keeps each group's best run, while
    the table can still be sorted by another column). Ranks and *Highlight
    best* are per group, among the rows shown. The ▾ in a bar collapses that
    group (*Collapse all* / *Expand all*). Changing the group fields resets
    the per-group sorts, limits and collapsed groups. Without group fields
    the table is the usual single table. The CSV and *Run folders* follow
    the shown rows (grouped CSV: a `group` column, rank within the group).
  - **Improvement (Δ):** *+ Improvement (Δ)* on the Columns line adds, for a
    metric column, a `Δ <metric>` column right after it: the row's value minus
    the value of the first row shown in its group (in the whole table when not
    grouped; that row shows *ref*). Green = better than the reference row,
    red = worse (lower is better for loss/error metrics). The tooltip also
    gives the difference in % of the reference. Δ columns follow the order of
    the rows, so they cannot be sorted or filtered themselves: sort the group
    to choose the reference row. Remove one with its chip's ×. In the CSV
    they are `Δ <metric>` columns.
  - **Resetting:** *Reset grouping* (Group by line) removes the group fields,
    rows per group, *picked by* and every per-group sort, limit and collapse;
    *Clear all* (Column filters line) removes every column filter; **Reset
    groups & filters** (next to *Download CSV*) does both.
  - **Options:** **Highlight best** shows the best value of each column in
    bold (lowest for loss/error metrics, highest otherwise). **Hide runs
    without the criterion metric** and **Download CSV** are on the same
    screen.
  - **Run folders:** a line above *Columns* with the folders of the runs in
    the table (in table order; an aggregated row counts as all its runs),
    separated by spaces and shell-quoted when needed, with a Copy button,
    e.g. to paste into `rm -rf <list>`. It follows the table: filter, scope,
    status filter and *Hide runs without…*. Paths are relative to the folder
    the monitor was started from (absolute when outside it), so run the
    command from there. **Delete…** removes these run folders from disk
    (`rm -rf`) after you type `DELETE` in a confirmation that lists them and
    warns when some look like they are training or evaluating. The server only
    deletes folders it lists as runs, inside its log folders, then removes the
    parent folders left empty (never the log folder itself). Start the monitor
    with `--no-delete` to disable it.
  - **Views:** saved views include the leaderboard setup and which screen
    was open.
- **Right y-axis for losses:** in a pane that mixes `*loss*` metrics with
  other metrics, the losses use their own scale on the right. A caption over
  each axis names its metrics, and the pane subtitle says so.
- **Settings (⚙):** regex filter on/off, 8 or 16 selectable runs, expanded
  panes first, and losses on a right axis. They're saved in the browser;
  **Save as default** stores them on the server (in the views file) for every
  browser, **Load defaults** applies them, and **Reset** restores the
  built-in values. A browser with no saved settings starts from the server
  defaults.
- **Side panel:** « in the panel's header hides it (views, log folders,
  runs), so charts and the leaderboard get the full width; » at the left of
  the tabs brings it back. Remembered per browser.
- **Toolbar icons:** refresh now, shrink all panes, copy link, settings, theme.
- **Pane size:** the expand button makes a pane full width and taller, and
  moves it before the other panes (setting). The grip
  under each chart resizes its height (drag, or arrow keys; double-click
  resets it). Sizes are remembered.
- **Refresh:** the **Refresh** button re-reads the `metrics.csv` files now,
  and auto-refresh can run every 5 s to 1 min. Empty cells (Lightning writes
  partial rows), `NaN` and non-numeric values are ignored.
- **Views:** **Save** in the sidebar stores the current log folders,
  selected runs (with their colors), panes (metrics, log scale, table, size)
  and x-axis/hover modes under a name. Pick a view from the list to load it.
  Missing log folders are re-added; runs that no longer exist are reported.
  Views are kept by the server in `monitor_views.json`, in the folder it runs
  from, or wherever `--views-file` points. They are therefore shared by every
  browser and PC that opens this monitor.
- **Copy link** gives a URL that reopens the same runs and panes
  (`?run=<run>&pane=train_loss,val_loss&x=epoch`).

Only the Python standard library is needed. It listens on `127.0.0.1` by default.

## Predictions and visualization

**1. Save the test predictions** of the best runs (`analysis/best_runs.csv`,
written by [analysis/leaderboard_pipeline.ipynb](analysis/leaderboard_pipeline.ipynb)):

```bash
python predict_best_runs.py --csv analysis/best_runs.csv --list      # show the rows
./predict_best_runs.sh                                               # all rows, inside the container
sbatch predict_best_runs.sh --match "deeplab.*f3"                    # one Slurm job
./predict_best_runs.sh --submit-array                                # one Slurm array task per row
./predict_best_runs.sh --add-images                                  # add `image` to older predictions (no model run)
```

Each run gets `evaluate/best_val_loss/predictions/<sample_no>.npz`, with `prob`
(C, H, W), `pred` (H, W), `label` (H, W; -1 = ignored) and `image` (H, W).
`image` is the original seismic input as read from the dataset, before any
normalization, padding or channel repetition. Samples are in the same order
for every model. Padding is removed. Each folder also has `index.csv`,
`info.yaml`/`info.json` and `PREDICT_DONE`. The test metrics are recomputed
while predicting, through the same `task.eval` path as `evaluate`, and
compared with `evaluate/<ckpt>/metrics.csv` (the `diff` entries in `info.yaml`).

**2. Visualizer tab of the monitor** (`monitor_metrics.py`): shows runs that have predictions.

- **Adding panels:** the ▣ icon in a leaderboard row adds the run to the target
  group. Shift+click also adds its ground truth, Alt+click its seismic, and
  Ctrl/⌘+click also opens the tab. The toolbar of the tab adds panels of any kind.
- **Choosing configs:** the config pickers (toolbar and ⚙ → runs) open a list you can:
  - search: every word must match, as plain text, a regex or a `*` wildcard;
  - filter by dataset, model, head, pretrain, scenario, algorithm, args, run
    number or log folder (each value shows how many configs match);
  - sort by name or by whole-test-set metric.
  Multi-compare pickers have checkboxes and *Select shown*. ↑/↓/Enter work
  in the search box.
- **Metrics strip** (under each panel's title), for each run of the panel:
  - **test mIoU**: the run's `test_miou-macro` on the whole test set, for its
    checkpoint (e.g. `best_val`), as recomputed by `predict_best_runs.py`.
    Binary tasks show their main metric instead (e.g. `tgs-iou`). Hover for
    all the test metrics. Predictions saved without metrics (older runs) use
    the run's `evaluate/<ckpt>/metrics.csv`.
  - **sample mIoU · acc**: the mIoU and pixel accuracy of the sample shown.
  - Compare panels also show the A−B difference of the test metric.
- **Compare / multi-compare tables:** besides the pixel categories (both
  correct, only A, ...), a per-run table gives accuracy and mIoU for the
  sample, for all samples (after *Compute over all samples*, pixels pooled
  over the test set), and the test mIoU.
- **Panel kinds:**
  - *prediction*: labels, probability of a class, confidence, entropy or errors;
  - *ground truth*;
  - *seismic*: the original input (gray / seismic / any colormap; the range is
    a percentile clip, symmetric for signed amplitudes);
  - *compare A vs B*: both correct / only A / only B / both wrong, with pixel
    counts and percentages for the sample or all samples;
  - *multi-compare*: number of runs correct per pixel, or where all fail / all
    are correct.
- **Panel layout:** each panel has its name on one row and its buttons on the
  next. Within a group, every image starts at the same height, whatever the
  length of the names and metrics above it. ▤ turns the panel's legend on or off.
- **Groups:** panels sit in groups. Groups can be created, renamed (click the
  name, or ✎), reordered, duplicated and collapsed. Panels can be moved (drag or ◂ ▸),
  copied, or moved to another group. The same run can appear in several panels
  with different views.
- **Sample, zoom and hover:** all panels of a group with the same task/dataset
  follow the group's sample (◀ ▶, slider, random, ←/→). Zoom (wheel), pan
  (drag) and the hover readout are synchronized.
- **Seismic overlay:** any panel can be drawn over the seismic (*on seismic*
  in the toolbar, or ⚙ → *Overlay on seismic*, with its opacity). Ignored
  pixels show the seismic only. Older predictions need
  `predict_best_runs.py --add-images` first.
- **Import / export:** **Export** saves every group and panel to a JSON file:
  configs, views, styles, samples and zoom. **Import** loads such a file: a
  whole-visualizer file can replace the current groups or be added after
  them; group files are added. ⤓ on a group exports only that group, and ⎘
  copies it as JSON for **Paste** (e.g. into another browser or monitor).
  Imported panels get new ids. Configs that are not in the watched log
  folders are listed (add their folder to show them).
- **Save figures:** *Save figures…* on a group (or ⤓ on one panel) writes, on
  the server, to `monitor_images/<folder>/` (default folder: the group name;
  `--images-dir` changes the base):
  - one PDF per panel and sample, named
    `p<panel no>_<kind>[-<view>][+seis]_<runs or panel title>_s<sample>.pdf`,
    e.g. `p03_compare_A-<run>_vs_B-<run>_s0012.pdf`. The image is embedded at
    its own resolution;
  - a `.txt` with the same name: group, panel number, kind and view, sample,
    each run (id, folder, predictions, checkpoint, whole-test-set metrics,
    sample acc / mIoU), compare pixel counts, legend colors, panel options;
  - `group.json` (the group, for **Import**) and `index.txt` (the files).

  Options: samples (e.g. `0-4, 10`; default: the sample shown), legend
  position (top / bottom, left / center / right, or right side; default: each
  panel's ⚙ setting, top center), width in inches, font size, panel title on
  top. Panels with the legend off (▤) have no legend in the PDF. The text uses
  CMU Serif when the server finds it (installed, in `./fonts/`, or
  `--figure-font <file or folder>`), else matplotlib's Computer Modern (`cmr10`).
  Without matplotlib, a built-in writer makes the PDF with Times.
- **Style:** ⚙ on a panel sets its colormaps (discrete / continuous, reversed),
  value range, edges, comparison colors and more. These settings can be
  applied to the whole group or to all panels.

**3. VS Code viewer for `.npy`/`.npz`:** see
[tools/npz-viewer-vscode/README.md](tools/npz-viewer-vscode/README.md).

## Leaderboard tables (Python / CSV)

The monitor's leaderboard is also available outside the browser. It follows
the same rules: values from `train/metrics.csv` only, one epoch per run picked
by a criterion, statuses from the stage files.

```bash
# CSV from the command line (to stdout, or -o file.csv)
python analysis/leaderboard_csv.py -l logs logs_fewshot -p "deeplab*rsc*" -s evaluated \
    -c min_val_loss -m val_loss test_miou-macro --aggregate --stats mean std n -o rsc.csv
python analysis/leaderboard_csv.py --help
```

```python
# as a pandas DataFrame (analysis/utils.py)
from utils import leaderboard
df = leaderboard(["../logs"], pattern="sfm*pretrain*", criterion="last_epoch", aggregate=True)
```

- **Options:** `-c/criterion` takes `min_val_loss` (default), `last_epoch`,
  `min_train_loss`, `min_<metric>`/`max_<metric>`, or a function in Python.
  `--aggregate` groups runs that differ only in `run_no`, with `<metric>_mean`,
  `_std`, `_sem`, `_median`, `_min`, `_max` and `_n` columns. `-q` post-filters
  with `DataFrame.query`, and `--sort`/`--desc` sort.
- **Separate steps:** in Python each step can be called on its own:
  `find_runs`, `filter_runs`, `load_metrics`, `pick_rows`,
  `add_name_columns` and `aggregate_runs`. See
  [analysis/leaderboard_example.ipynb](analysis/leaderboard_example.ipynb).

## `benchmark()` options

| Argument | Default | Description |
|---|---|---|
| `backbone` | required | `nn.Module` |
| `task` | required | Task key, e.g. `"salt:tgs"` (see below) |
| `data_dir`, `logs_dir` | required | Dataset root (contains `processed/`) and log root |
| `algorithm`, `algorithm_kwargs` | `"erm"`, `None` | Training algorithm and its options |
| `prediction_head` | `"linear"` | `linear`, `mlp`, `aspp`, `pup`, or an `nn.Module` |
| `backbone_adapter` | `None` | `(backbone, x, task_type) -> (B, D, h, w)` |
| `epochs` / `max_steps` | one required | Training length (with `max_steps`, validation runs every `max_steps // 10` steps) |
| `learning_rate` | `1e-4` | One value, or `(backbone_lr, head_lr)` |
| `freeze_backbone` | `False` | Sets the backbone learning rate to 0 and freezes it |
| `optimizer` | `torch.optim.Adam` | Optimizer class |
| `norm`, `domain_norm` | `None` | Per-sample `znorm`/`clipnorm`; `domain_norm` is a list of `(min, max)` input ranges |
| `model_resolution` | `None` | Inputs (and labels) are padded to a multiple of it |
| `crop_size` | `None` | Train on random crops; evaluate with a sliding window |
| `channels` | `3` | Input channels (the grayscale input is repeated) |
| `enforce_interpolation` | `True` | Head interpolates to the input size (`False` with a `model_resolution` gives a smaller head output) |
| `batch_size`, `eval_batch_size` | task default | Override the task's batch sizes |
| `subset_type`, `subset_size`, `subset_kwargs` | `None` | Few-shot training subset (`random`, `binary_tree`, `first_n`) |
| `drop_last_train` | `True` | Drop the last incomplete training batch |
| `stages` | `"train+evaluate"` | `train`, `evaluate`, `train+evaluate` |
| `execution_id` | `0` | Run id and seed |
| `accelerator`, `devices`, `precision` | `gpu`, `auto`, `32-true` | Lightning settings |
| `skip_completed`, `dry_run`, `debug_mode`, `fast_mode` | `False` | See [Other useful options](#other-useful-options) |
| `progress_bar_refresh_rate` | `1` | `None` hides the progress bar |
| `bsds_path` | `None` | py-bsds500 path for `faults:thebe` |
| `experiment_metadata` | `None` | Text saved as `config.yaml` (filled in by the CLI and `run_benchmark`) |
| `run_metadata` | `None` | Dict saved under `extra` in `run_info.yaml` |
| `log_outputs` | `True` | Save copies of stdout/stderr to `outputs/` |
| `test_during_validation` | task default | Also evaluate the test set at every validation during training (`test_loss`, `test_<metric>` in `train/metrics.csv`; monitoring only). For a checkpoint's epoch, they equal `test_loss` / `epoch_test_<metric>` in `evaluate/<ckpt>/metrics.csv`. Default: on for facies and salt (salt: only `test_tgs-iou`, at prediction threshold 0.5), off otherwise |
| `batch_size_finder`, `batch_size_finder_kwargs` | `False` | Before training, search the largest training batch size that fits in memory (Lightning's BatchSizeFinder, starting from the task's batch size, capped by the training-set size and `max_batch_size`). Printed on screen and saved in `run_info.yaml`. Options: `mode` (`power`/`binsearch`), `steps_per_trial`, `max_trials`, `init_val`, `max_batch_size` |
| `reduce_lr_on_plateau`, `reduce_lr_on_plateau_kwargs` | `False` | Multiply the learning rates by `factor` (0.5) when `val_loss` has not improved for `patience` (5) validations. Learning rates are logged as `lr/backbone`, `lr/head`; reductions go to `run_info.yaml`. Options: `monitor`, `factor`, `patience`, `threshold`, `cooldown`, `min_lr` |
| `device_stats_every_n_steps` | `50` | Log GPU/CPU stats every N training steps and validation batches to `device_stats/metrics.csv` (`None` = off). A batch is also logged when no row was written in the last 30 s. Each row has a `timestamp` (local time, ISO 8601) and `elapsed_s` |

---

## Tasks and datasets

| Task key | Type | Head output | Loss | Main metric | Batch size (train/eval) |
|---|---|---|---|---|---|
| `facies:aicrowd_seamai` | multi-class segmentation (no augmentation) | classes | cross-entropy | `miou-macro` | 8 / 1 |
| `facies:aicrowd_seamai_augmented` | same data, training split augmented: amplitude scaling ×[0.8, 1.25] and Gaussian blur σ∈[0.5, 1.5], each with p=0.5 | classes | cross-entropy | `miou-macro` | 8 / 1 |
| `facies:f3` | multi-class segmentation, F3 sections (255 × 701) with 6 facies; same sections and partition as `seismic_attribute_computation:F3` (see `tasks/facies/F3`) | classes | cross-entropy | `miou-macro` | 8 / 1 |
| `facies:f3_augmented` | same data, training split augmented as `facies:aicrowd_seamai_augmented` | classes | cross-entropy | `miou-macro` | 8 / 1 |
| `faults:thebe` | binary segmentation | 1 | BCE + Dice | `auprc` (+ BSDS ODS/OIS) | 1024 / 1 |
| `salt:tgs` | binary segmentation | 1 | BCE + Dice | `tgs-iou` | 8 / 1 |
| `salt:tgs_augmented` | same data, training split augmented as `facies:aicrowd_seamai_augmented` | 1 | BCE + Dice | `tgs-iou` | 8 / 1 |
| `binary_channel_identification:cigChannel` | binary segmentation | 1 | BCE + Dice | `iou_jaccard` | 128 / 256 |
| `binary_channel_identification:cigChannel_augmented` | same data, training split augmented as `facies:aicrowd_seamai_augmented` | 1 | BCE + Dice | `iou_jaccard` | 128 / 256 |
| `channel_identification:cigChannel` | multi-class segmentation | classes | cross-entropy | `miou-macro` | 128 / 256 |
| `seismic_attribute_computation:F3:envelope` | regression | 1 | MSE | `psnr` | 8 / 1 |
| `seismic_attribute_computation:F3:semblance` | regression | 1 | MSE | `psnr` | 8 / 1 |
| `super_resolution:seismic_super_resolution` | regression (2× upsampling) | 1 | SR combined loss | (MSE/MAE/PSNR/SSIM) | 8 / 1 |

Metrics reported:

- **Binary tasks:** accuracy, precision, recall, specificity, Dice/F1, IoU, MCC,
  AUPRC, TGS-IoU, ODS and OIS.
- **Multi-class tasks:** mIoU and F1, each with macro, micro and weighted averages.
- **Regression tasks:** MSE, MAE, PSNR and SSIM.

| Task | Dataset | Folder | Train Example | Sample Example |
|---|---|---|---|---|
| Channel Identification | CIG Channel | `tasks/channel_identification/cigChannel` | [train_deeplabv3.ipynb](tasks/channel_identification/cigChannel/examples/train_deeplabv3.ipynb) | ![CIG Channel sample](tasks/channel_identification/cigChannel/figures/selected_samples/train_il_263_068.png) |
| Facies Segmentation | AIcrowd SEAM-AI | `tasks/facies/aicrowd_seamai` | [train_deeplabv3.ipynb](tasks/facies/aicrowd_seamai/examples/train_deeplabv3.ipynb) | ![AIcrowd SEAM-AI sample](tasks/facies/aicrowd_seamai/figures/selected_samples/train_xl_000.png) |
| Fault Segmentation | Thebe | `tasks/faults/thebe` | [train_deeplabv3.ipynb](tasks/faults/thebe/examples/train_deeplabv3.ipynb) | ![Thebe sample](tasks/faults/thebe/figures/selected_samples/train_0000_0624_0000.png) |
| Salt Segmentation | TGS | `tasks/salt/tgs` | [train_deeplabv3.ipynb](tasks/salt/tgs/examples/train_deeplabv3.ipynb) | ![TGS sample](tasks/salt/tgs/figures/selected_samples/train_019afb4b4e.png) |
| Seismic Attribute Calculation | F3 | `tasks/seismic_attribute_calculation/F3` | [train_deeplabv3.ipynb](tasks/seismic_attribute_calculation/F3/examples/train_deeplabv3.ipynb) | ![F3 sample](tasks/seismic_attribute_calculation/F3/figures/selected_samples/train_000.png) |
| Super Resolution | Seismic Super Resolution | `tasks/super_resolution/seismic_super_resolution` | [train_deeplabv3.ipynb](tasks/super_resolution/seismic_super_resolution/examples/train_deeplabv3.ipynb) | ![Super Resolution sample](tasks/super_resolution/seismic_super_resolution/figures/selected_samples/train_0000.png) |

### Facies Segmentation (Multi-class Segmentation)

This task focuses on multi-class semantic segmentation of seismic images, where each pixel is assigned a seismic facies label. Seismic facies segmentation requires modeling both fine-grained textural characteristics and large-scale stratigraphic context, as facies boundaries are often laterally continuous and extend over long spatial ranges within the seismic volume.

For this task, we use the AIcrowd SEAM-AI dataset [1], which comprises a three-dimensional seismic volume with corresponding facies annotations. Although the dataset provides one training volume and two test volumes, only the training volume contains labels and is therefore used in this work. To enable supervised learning and evaluation for downstream tasks, the labeled volume is deterministically partitioned along the crossline direction into three contiguous subsets, following the same partitioning strategy adopted by Tolstaya and Egorov [2].
The first block of crosslines (200 crosslines) is assigned to the test set, followed by a validation block of 51 crosslines, while the remaining crosslines are used for training.

Two-dimensional slices are extracted from the three-dimensional volume and stored as NumPy arrays. The training set includes both inline and crossline slices, whereas the validation and test sets contain only crossline slices in order to reduce spatial leakage between splits. No additional filtering, normalization, or data augmentation is applied during preprocessing.

### Fault Segmentation (Binary Segmentation)

This task addresses binary semantic segmentation of seismic data, with the objective of identifying fault structures within seismic images. Fault segmentation requires sensitivity to subtle reflector discontinuities and localized structural offsets, and is particularly challenging due to severe class imbalance and the often weak and discontinuous seismic signatures of faults.

For this task, we use the Thebe dataset [3], a publicly available benchmark specifically designed for seismic fault detection. The dataset consists of nine labeled seismic volumes for training, two for validation, and three for testing, following a predefined and fixed data split. Each volume is accompanied by a three-dimensional binary fault annotation.

We adopt a preprocessing pipeline similar to that of An et al. [4], in which the 3D seismic volumes are sliced along the first spatial direction to generate two-dimensional sections. From each section, patches of size $96 \times 96$ pixels are extracted using a stride of 48 pixels in both spatial dimensions. To mitigate class imbalance, we only keep patches containing at least 3% fault pixels, while patches dominated by background are discarded.
No additional preprocessing is applied, and all extracted patches are stored as individual NumPy arrays within a standardized directory structure.

### Salt Segmentation (Binary Segmentation)

This task consists of binary semantic segmentation of seismic images, where the objective is to assign each pixel to either a salt body or the surrounding sediment. It is a dense prediction problem that requires learning spatially coherent representations capable of capturing strong impedance contrasts, sharp boundaries, and complex salt geometries, which are known to distort seismic wave propagation.

The TGS Salt Identification Challenge dataset [5] is a widely used benchmark for salt body segmentation, originally released as part of a Kaggle competition. It consists of seismic images paired with binary masks that indicate the presence of salt bodies. The original dataset includes 4000 labeled training images and a separate set of unlabeled test images.

Since our benchmark focuses on supervised learning for downstream tasks, we utilize only the labeled portion of the dataset and construct our own training, validation, and test splits.
Specifically, the dataset comprises 4000 samples of size $101 \times 101$ pixels, which are randomly partitioned into training, validation, and test sets following an 70\%/10\%/20\% split, respectively. We adopted the random split since the dataset is not volumetric and does not contain spatially contiguous samples.
No additional preprocessing is performed, and both images and masks are stored in NumPy format for efficient data loading.

### Seismic Attribute Calculation (Regression)

Seismic data contains valuable information about the Earth's subsurface and plays a central role in oil and gas (O&G) exploration. Seismic attributes are derived from this data to emphasize relevant structures and properties, thereby enhancing geological and geophysical interpretation. However, when computed over large datasets, common in the O&G industry, these attributes can be computationally expensive in terms of both processing power and memory usage.
This task focuses on seismic attribute calculation formulated as a regression problem, where the objective is to predict a seismic attribute directly from seismic data. Solving this problem requires learning complex relationships between the input data and the corresponding attributes, including both local and non-local patterns present in seismic images.

For this study, we use the F3 dataset [6], which consists of a three-dimensional seismic volume divided into training and test sets. Two seismic attributes, envelope and semblance, are computed from the seismic data following the approach of Hecker et al. [7]. The files `train/train_seismic.npy` and `test_once/test1_seismic.npy` are used as the training and test inputs, respectively. The file `test_once/test2_seismic.npy` is excluded because its shape differs from that of the training data, making it unsuitable for consistent model evaluation.

The training data is further split into training and validation subsets using a predefined scheme, where the last 10% of seismic sections are reserved for validation. The test set is provided as a separate file. Seismic attributes are computed for the entire training dataset (prior to the split) and for the test dataset, producing attribute volumes with the same dimensions as the original seismic data. Finally, the volumes are sliced along the first spatial dimension to generate two-dimensional sections of size (255 \times 701) pixels. These sections are stored as individual NumPy arrays in a standardized directory structure, without additional preprocessing.

### Seismic Super-Resolution (Regression)

Seismic interpretation is often limited by the quality of acquired data, which typically suffers from low spatial resolution and noise contamination due to acquisition and processing constraints. These limitations difficults the identification of fine geological structures such as thin layers and small-scale faults. Traditional approaches to improve resolution, such as high-density acquisition or broadband processing, are costly and computationally demanding. To address these challenges, recent work has proposed deep learning methods capable of performing seismic image super-resolution and denoising simultaneously [8]. In particular, convolutional neural networks (CNNs) can learn to reconstruct high-resolution, clean seismic images directly from low-resolution, noisy inputs, significantly enhancing structural details while preserving geological consistency .

The dataset used for this task follows the methodology proposed by Li et al. [8]. Synthetic datasets are generated to serve as ground truth. Specifically, three-dimensional seismic volumes are simulated by constructing realistic reflectivity models that include geological features such as folding and faulting. These models are convolved with high-frequency wavelets to produce high-resolution seismic volumes, from which two-dimensional slices are extracted as target images. Corresponding low-resolution inputs are created by applying low-frequency wavelets, adding random noise, and downsampling the resulting images. This process yields paired datasets of noisy low-resolution inputs and clean high-resolution targets, enabling supervised learning of the super-resolution mapping.

The dataset is composed of multiple independent 2D seismic images, allowing for a random partitioning strategy. Each sample consists of a low-resolution input of size ($128 \times 128$) pixels and a corresponding high-resolution target of size ($256 \times 256$), reflecting an upsampling factor of 2. The data is randomly split into training, validation, and test sets. This random partitioning is appropriate because the samples are extracted from different regions and volumes, reducing spatial correlation between subsets. After that, images are stored as individual NumPy arrays in a standardized directory structure, without additional preprocessing.

### Channel Identification (Binary Segmentation)

This task focuses on binary semantic segmentation of seismic data, where each pixel is assigned to either a channel or non-channel class. Channel identification requires capturing both local reflector textures and broader depositional geometry, because channels can be laterally continuous, branching, and morphologically complex across the seismic cube.

For this task, we use the CIG Channel dataset [9], which provides 100 3D seismic cubes and corresponding channel labels in `.dat` format. Each cube has dimensions of `(256, 256, 256)` and is labeled with multiple channel classes. However, for our benchmark, we remap all channel labels to a single binary class (channel vs non-channel) to focus on the core segmentation challenge. This dataset was sinthetically generated using a geological process-based model and is designed to mimic real-world channel features while providing clean ground truth labels.

We perform a random train/val/test split at the cube level, resulting in 70 cubes for training, 10 for validation, and 20 for testing. Each cube is then sliced into 2D images along the depth axis, yielding a large number of 2D samples for model training and evaluation. No additional preprocessing is applied, and both seismic data and labels are stored in NumPy format for efficient loading.

---

## Preparing the datasets

Processed datasets are already available on the clusters (see [Setup](#setup)).
To regenerate them, put the raw data in `data/original/` (each
`tasks/<task>/<dataset>/README.md` explains where to download it), then:

```bash
cd tasks/salt/tgs
bash create_partition_random.sh      # calls create_dataset.py with the right arguments
```

The processed data is written to `processed_data/<partition_method>/{train,val,test}/`
as `.npy` files. Each `tasks/<task>/<dataset>/` folder contains:

- `README.md`: how to download and process the data.
- `create_dataset.py`: processes the raw data into the structured dataset.
- `create_partition_*.sh`: convenience scripts for each partitioning method.
- `plot_dataset.py`, `plot_some_samples.sh`, `figures/`: visual checks.
- `examples/`: simple training notebooks (DeepLabV3).

#### Using VSCode Remote Containers

1. Clone this repository and open it in VSCode.
2. Edit `.devcontainer/devcontainer.json` to mount the raw data, for example:
   ```json
   "mounts": ["source=/home/shared/deeprock_datasets/,target=${containerWorkspaceFolder}/data/,type=bind,readonly"],
   ```
3. Choose "Reopen in Container", then run the processing scripts or notebooks from the container terminal.

> **Note:** The example notebooks are kept simple on purpose, to show that the datasets can be used to train models. Use default settings for models, training and evaluation as much as possible, and put advanced notebooks in a separate repository.

---

## Repository structure

```text
deeprock/                    # the benchmark package (see API.md)
├── main.py                  # benchmark(): TASKS, PREDICTION_HEADS, ALGORITHMS registries
├── cli.py                   # jsonargparse CLI + run_benchmark() wrapper
├── algorithms/              # Algorithm base class, ERM, RSC, ERM++ (erm_plusplus.py, with LARS)
├── model.py, model_bsds.py  # DeepRockModel (backbone + adapter + head), Thebe BSDS variant
├── tasks/                   # task definitions: loss, metrics, evaluation protocol
├── datamodules/             # datasets, dataloaders, subsets
├── prediction_heads/        # linear, mlp, aspp, pup
├── backbones/sfm.py         # SFM ViT backbone + adapter
├── backbones/ncs_backbone.py # NCS ViT backbone + adapter (wraps backbones/ncs)
├── backbones/dinov2.py      # DINOv2 configs (DINOV2_CONFIGS), instantiate_dinov2, DinoV2Backbone
├── backbones/registry.py    # MLflow registry models (spfm.mlflow.load_model): RegistryBackbone, registry_adapter
├── metadata.py, outputs.py  # config/run_info files, stdout/stderr copies
└── utils/                   # readers, setup_bsds.py, ...
eval_common.py               # shared runner for the eval_<backbone>.py scripts
eval_deeplab.py, eval_{sfm,ncs,dinov2,dinov3}.py # benchmark protocol per backbone (--eval regular|fewshot)
eval_sfm_original.py, eval_conv.py  # SFM without the registry (--vit b|l); CNN segmentation models (--model)
eval_registry.py, models_registry.csv  # shared spec / list of the MLflow registry models
eval_toptop.sh, eval_{deeplab,conv,sfm,sfm_original,ncs,dinov2,dinov3}_toptop.sh, submit_all_{...}.sh   # Slurm
rename_log_folders.py        # rename old-format experiment folders (<a>_<b>_..._algo=) to the "__" format
test_registry_models.py, test_registry_models.sh  # smoke test of the registry models
algorithm_configs.yaml       # named algorithm configs
sizes.yaml                   # few-shot subset sizes per task
check_status.py, check_status*.sh             # experiment status tables
predict_best_runs.py, predict_best_runs.sh    # save test predictions of analysis/best_runs.csv
monitor_metrics.py/.html, monitor_visualizer.js # training monitor, leaderboard, prediction visualizer
tools/npz-viewer-vscode/     # VS Code extension to view .npy/.npz predictions
test_deeprock.py, test_deeprock*.sh           # quick local tests
tasks/                       # dataset download/processing scripts and example notebooks
```

---

## References

```
[1] AICrowd SEAM AI. Seismic facies identification challenge, 2020.
[2] Ekaterina Tolstaya and Anton Egorov. Deep learning for automated seismic facies classification. Interpretation,
10(2):SC31–SC40, 2022.
[3] Yu An, Jiulin Guo, Qing Ye, Conrad Childs, John Walsh, and Ruihai Dong. A gigabyte interpreted seismic dataset
for automatic fault recognition. Data in Brief, 37:107219, 2021.
[4] Yu An, Jiulin Guo, Qing Ye, Conrad Childs, John Walsh, and Ruihai Dong. Deep convolutional neural network
for automatic fault recognition from 3d seismic datasets. Computers & Geosciences, 153:104776, 2021.
[5] TGS. Tgs salt identification challenge, segment salt deposits beneath the earth's surface, 2021
[6] Alaudah, Y., Michałowicz, P., Alfarraj, M. and AlRegib, G., 2019. A machine-learning benchmark for facies classification. Interpretation, 7(3), pp.SE175-SE187.
[7] Hecker, N., Napoli, O.O., Astudillo, C.A., Navarro, J.P., Souza, A., Miranda, D., Villas, L.A. and Borin, E., 2023, October. Computing seismic attributes with deep-learning models. In 2023 International Symposium on Computer Architecture and High Performance Computing Workshops (SBAC-PADW) (pp. 31-35). IEEE.
[8] Li, J., Wu, X. and Hu, Z., 2021. Deep learning for simultaneous seismic image super-resolution and denoising. IEEE Transactions on Geoscience and Remote Sensing, 60, pp.1-11.
[9] Wang, G., Wu, X. and Zhang, W., 2025. cigChannel: a large-scale 3D seismic dataset with labeled paleochannels for advancing deep learning in seismic interpretation. Earth System Science Data, 17(7), pp.3447-3471.
[10] Huang, Z., Wang, H., Xing, E.P. and Huang, D., 2020. Self-challenging improves cross-domain generalization. In ECCV 2020 (RSC).
```
