# DeepRock API

How DeepRock works inside, and how to extend it. For installation and usage,
see [README.md](README.md).

## Contents

- [Overview](#overview)
- [What `benchmark()` does](#what-benchmark-does)
- [Registries](#registries)
- [Data: datamodules and batches](#data-datamodules-and-batches)
- [The model: `DeepRockModel`](#the-model-deeprockmodel)
- [The algorithm API](#the-algorithm-api)
  - [`Algorithm`](#algorithm)
  - [ERM](#erm)
  - [RSC](#rsc)
  - [ERM++](#erm-1)
  - [Adding a new algorithm](#adding-a-new-algorithm)
- [Tasks and evaluation protocol](#tasks-and-evaluation-protocol)
- [Prediction heads](#prediction-heads)
- [Backbones and adapters](#backbones-and-adapters)
- [Evaluation scripts (`eval_common.py`)](#evaluation-scripts-eval_commonpy)
- [Run files: config, run info, outputs](#run-files-config-run-info-outputs)
- [Checkpoints](#checkpoints)
- [Reproducibility](#reproducibility)
- [Known limitations](#known-limitations)

---

## Overview

```text
deeprock.main.benchmark(backbone, task, ..., algorithm="erm", algorithm_kwargs=None)
│
├── DeepRockTask (deeprock/tasks)            loss, metrics, task type, evaluation protocol
│   └── DeepRockDataModule (deeprock/datamodules)   datasets and dataloaders
│
├── DeepRockModel (deeprock/model.py)        backbone ─► adapter ─► prediction head
│                                            loss, metric logging, optimizer
│   (BSDSInference for faults:thebe)
│
└── Algorithm (deeprock/algorithms)          wraps the model; defines the training step
    ├── ERM
    ├── RSC
    └── ERMPlusPlus
          │
          ▼
    Lightning Trainer: fit (train + val), then test, once per checkpoint
```

The code is split into three parts:

- **The task** defines *what* is learned and *how it is scored*: data, loss,
  metrics, and the evaluation protocol.
- **The model** defines the *architecture* and the shared step logic: forward
  pass, loss, metrics and logging.
- **The algorithm** defines *how the model is trained*: one training step.
  Validation, testing, checkpoint selection and optimizers are passed on to the
  model, so every algorithm is evaluated in exactly the same way.

---

## What `benchmark()` does

`deeprock/main.py`, in order:

1. **Validates** the arguments (`epochs` or `max_steps`; normalization).
2. **Builds the task:** `TASKS[task] = (TaskClass, task_kwargs)`. It applies
   `batch_size`, `eval_batch_size`, the subset and `drop_last_train` overrides,
   then calls `task.setup()`, which builds the datamodule and its datasets.
3. **Checks shapes on the `meta` device:** it runs one training sample through
   a copy of the backbone (and adapter), without allocating memory. If
   `prediction_head` is a string, it reads the head's input width from this
   output, `embed_dim = features.shape[1]`. If it is a module, it checks that
   the module accepts the features.
4. **Resolves the learning rates** into `(backbone_lr, head_lr)`.
   `freeze_backbone=True` sets `backbone_lr = 0`, which also sets
   `requires_grad=False` on the backbone.
5. **Builds the model:** `DeepRockModel`, or `BSDSInference` for `faults:thebe`.
6. **Builds the algorithm:** `ALGORITHMS[algorithm](model=model,
   num_domains=task.num_domains, **algorithm_kwargs)`.
7. Returns here if `dry_run=True`.
8. **Sets the run folder** to `<logs_dir>/<task path>/<execution_id>`, where
   `"salt:tgs"` becomes `salt/tgs`. From this point, stdout and stderr are also
   copied to `outputs/` (unless `log_outputs=False`). It writes `config.yaml`
   (if `experiment_metadata` is given) and calls
   `L.seed_everything(execution_id)`.
9. **Train stage:** removes stale `TRAIN_DONE`/`EVALUATE_DONE` markers, writes
   `TRAIN_START` and `run_info.yaml`, runs `trainer.fit(algorithm, datamodule)`,
   then writes `TRAIN_DONE`. With `skip_completed=True` and an existing
   `TRAIN_DONE`, it skips this stage.
10. **Evaluate stage:** finds the newest `last`, `best-val` and `best-train`
    checkpoints and calls `task.eval(...)` for each, then writes
    `EVALUATE_DONE`.

`train()` sets up the Lightning `Trainer` as follows:

- A CSV logger writes to `<run>/train/`.
- Three checkpoint callbacks: best `val_loss`, best `train_loss`, and `last`
  (`fast_mode` keeps only best-val).
- With `max_steps`, validation runs every `max_steps // 10` steps.
- With `debug_mode`, each stage is limited to 10 batches.
- `batch_size_finder=True` adds `LoggedBatchSizeFinder` (`deeprock/callbacks.py`):
  - **Evaluation check:** Lightning's trials only run training steps. Its
    trials would also run validation whenever one happened to reach the end
    of an epoch, and an out-of-memory error there breaks Lightning's state
    restore, so validation is disabled during the search. After the search,
    `eval_steps` (2) batches of every validation dataloader used during `fit`
    are run: `val`, plus `test` when the test set is evaluated during
    validation. They run in eval mode, without gradients, through the real
    `validation_step`. On out-of-memory, the batch size is halved until they
    fit. If a loader whose batch size the finder does not set fails, such as
    the test pass at `eval_batch_size`, the run stops with a clear error. The
    result is saved under `eval_check` in `run_info.yaml`.
  - **Search:** Lightning's `BatchSizeFinder` runs at the start of `fit`,
    starting from the datamodule's `batch_size` instead of 2. During the
    trials, Lightning disables the loggers and the other callbacks, then
    restores the weights and optimizer from a temporary checkpoint in the run
    folder.
  - **Cap:** the result is capped by `max_batch_size` and by the training-set
    size. Lightning can stop at a size above the dataset, which with
    `drop_last` would leave no training batch.
  - **Clean-up:** the train metrics and running train loss, which the trial
    steps updated, are reset.
  - **Reporting:** banners are printed before and after the search, and
    `run_info.yaml` gets a `batch_size_finder` section with the configured,
    tried, found and used sizes, plus `batch_size_used`.
  - **Limits:** it is skipped with more than one device.
- `reduce_lr_on_plateau=True` adds `ReduceLROnPlateauCallback`:
  - **Stepping:** a `torch` `ReduceLROnPlateau` steps once after every
    validation on `val_loss`, so patience counts validations, whether
    training uses `epochs` or `max_steps`. Lightning's own plateau scheduling
    ties step-based schedulers to the batch index within an epoch, and never
    fires when epochs are shorter than the validation interval.
  - **Logging:** the model logs the learning rates each epoch trains with
    (`lr/backbone`, `lr/head`, in that epoch's row of `train/metrics.csv`).
    `run_info.yaml` gets a `reduce_lr_on_plateau` section with every
    reduction and the final learning rates.
- The training CSV logger is `MergingCSVLogger` (`deeprock/loggers.py`).
  Lightning logs validation-end and train-epoch-end metrics in separate calls,
  which normally gives two rows per epoch; this logger merges rows with the
  same `epoch` and `step`, so the train, val and val_test metrics of an epoch
  share one line.
- **Test set during training** (`test_during_validation`, on by default for
  `facies:aicrowd_seamai` through `FaciesTask.test_during_validation = True`):
  while fitting, `val_dataloader()` returns `[val, test]`. The model routes
  `dataloader_idx=1` to step name `val_test` (its own instances of the
  task's test metrics), which logs `test_loss` and `test_<metric>` at every
  validation. `test_<metric>` is the dataset-level `metric.compute()`,
  logged when validation ends, and `test_loss` is the batch-size-weighted mean.
  These are the values the final evaluation of that epoch's checkpoint
  reports as `epoch_test_<metric>` and `test_loss` in
  `evaluate/<ckpt>/metrics.csv`. The final evaluation's `test_<metric>`
  column holds per-batch values. Evaluation runs at every validation: every
  epoch with `epochs`, every `max_steps // 10` steps with `max_steps`. It is
  for monitoring only. Checkpoints are still selected on `val_loss`. Logs use
  `add_dataloader_idx=False`, so names get no `/dataloader_idx_N` suffix.
  `trainer.validate` (e.g. the binary threshold search) still sees only the
  validation set. The test loader uses its own random generator, so turning
  this on does not change training.
- `DeviceStatsCSVMonitor` (`deeprock/callbacks.py`), unless
  `device_stats_every_n_steps=None`, writes device stats to
  `<run>/device_stats/metrics.csv`. Lightning's `DeviceStatsMonitor` would
  write them to every logger, adding dozens of columns to `train/metrics.csv`,
  so this callback keeps them in a separate file. Columns: `stage`, `epoch`,
  `global_step`, `batch_idx`, `elapsed_s`; on CUDA, `allocated_mb`,
  `max_allocated_mb`, `reserved_mb`, `max_reserved_mb`, `total_mb`, and (with
  NVML) `gpu_util_pct`, `gpu_mem_util_pct`, `temperature_c`, `power_w`; CPU
  stats with `cpu_stats=True` (needs psutil); every
  `torch.cuda.memory_stats` key with `all_stats=True`.

---

## Registries

All three are in `deeprock/main.py`:

```python
TASKS: Dict[str, Tuple[TaskClass, Dict[str, Any]]]     # "salt:tgs" -> (SaltTask, {"dataset": "tgs"})
PREDICTION_HEADS: Dict[str, Callable[..., nn.Module]]  # "linear" | "mlp" | "aspp" | "pup"
ALGORITHMS: Dict[str, Callable[..., Algorithm]]        # "erm" -> ERM, "rsc" -> RSC, "erm_plusplus" -> ERMPlusPlus
```

To add an entry, register it here. The CLI (`deeprock/cli.py`) reads
`benchmark()`'s signature, so also add the new name to the `Literal` type hints
of `benchmark()` (e.g. `algorithm: Literal["erm", "rsc", "new"]`).

---

## Data: datamodules and batches

`deeprock/datamodules/base.py`

### Sample

`DeepRockDataset.__getitem__` returns `(x, y, metadata)`:

| Item | Shape / content |
|---|---|
| `x` | `float32 (C, H, W)`. The grayscale input is repeated to `channels`, padded to a multiple of `model_resolution` (reflect padding), and normalized per sample (`norm`, `domain_norm`). |
| `y` | `int64 (H, W)` for segmentation (padding = `-1`, ignored by losses and metrics), `float32` for regression |
| `metadata` | `pad` and `pad_label` (padding offsets). With `crop_size`, at val/test time, `points`: sliding-window positions for patch inference. |

`collate_fn` stacks `x` and `y` and gathers the metadata into lists.

### Training batches are `DomainBatch`es

```python
DomainBatch = Dict[str, Optional[Tuple[Tensor, Tensor, dict]]]   # {domain_name: (x, y, metadata)}
```

`train_dataloader()` returns a Lightning
`CombinedLoader({domain: DataLoader}, mode="max_size")`:

- Every training step receives one batch per training domain.
- In `max_size` mode, a domain whose loader runs out early maps to `None` for
  the rest of the epoch. The epoch ends when the longest loader ends.
- `CombinedLoader` keeps `len()`, restarts every epoch, and still lets
  Lightning add its multi-GPU (DDP) sampler.
- There is currently **one domain**, named after the dataset. With one domain,
  the batches are identical to a plain `DataLoader`'s.

**Validation and test loaders are plain `DataLoader`s** that yield
`(x, y, metadata)`. Evaluation is the same for all algorithms.

`deeprock.algorithms.merge_domain_batches(domain_batches)` turns a
`DomainBatch` back into one `(x, y, metadata)` batch. With one active domain it
returns that batch unchanged. With several, it concatenates `x` and `y` and
drops the metadata, which is only needed for patch inference.

### Dataset config keys

Each `AVAILABLE_DATASETS[name]` entry has `partition`, `readers`,
`data_transforms`, `label_transforms` and `out_channels`, plus these
optional keys:

- `target_size`: pad inputs to this size;
- `folder`: the data folder name, when it is not `name`. Several variants can
  share the same files this way, as `aicrowd_seamai` and
  `aicrowd_seamai_augmented` do;
- `train_data_transforms`: transforms for the training split only, e.g.
  augmentation. Validation and test keep `data_transforms`. These run after
  normalization, padding and channel repetition, on `(C, H, W)` float arrays.

`deeprock/utils/transforms.py` provides `RandomApply(t, p)`,
`AmplitudeScaling(scale_range)` and `GaussianBlur(sigma_range)`. They draw
from NumPy's global random generator, which Lightning seeds per dataloader
worker, so augmentation is reproducible for a given `execution_id`.

### Datamodule options

The constructor takes: `root_dir`, `dataset`, `crop_size`, `model_resolution`,
`norm`, `domain_norm`, `channels`, `partition`, `batch_size` (default 8),
`eval_batch_size` (default 1), `seed`, `task_type`, `train_subset_type`,
`train_subset_size`, `train_subset_kwargs`, `drop_last_train` and
`num_domains`.

The validation batch size is `batch_size`, or 1 with `crop_size`. Few-shot
subsets (`random`, `binary_tree`, `first_n`) are in
`deeprock/datamodules/subsets.py`.

---

## The model: `DeepRockModel`

`deeprock/model.py`, a `LightningModule`.

```python
model = DeepRockModel(
    backbone, prediction_head, loss_fn, task_type,          # "binary" | "multiclass" | "regression"
    adapter=None, learning_rate=(1e-3, 1e-3),
    train_metrics=None, val_metrics=None, test_metrics=None,  # {name: torchmetrics.Metric}
    optimizer=torch.optim.Adam, optimizer_kwargs=None,
    lr_scheduler=None, lr_scheduler_kwargs=None,
)
```

| Method | What it does |
|---|---|
| `forward(x)` | `forward_head(forward_features(x), x.shape[-2:])` |
| `forward_features(x)` | `backbone(x)`, or `adapter(backbone, x, task_type)` if an adapter is set. Returns `(B, D, h, w)` |
| `forward_head(features, dims)` | `prediction_head(features, dims)` returns `(B, out_channels, H, W)` |
| `_prepare_target(y)` | Adds a channel dimension to binary/regression targets: `(B, H, W)` becomes `(B, 1, H, W)` |
| `_loss_func(y_hat, y)` | `loss_fn(y_hat, y)` |
| `_single_step(batch, batch_idx, step_name)` | Full step: forward, patch reconstruction when `metadata["points"]` is present, target preparation, loss, `_log_step`. Returns the loss. |
| `_log_step(loss, y_hat, y, step_name)` | Logs `{step}_loss` and the step metrics; for `train`, updates `running_train_loss` |
| `on_*_epoch_end` | Compute and reset epoch metrics. `on_validation_epoch_end` logs `train_loss`, the mean training loss of the current training epoch so far, which the best-train checkpoint watches. |
| `configure_optimizers()` | Two parameter groups: backbone (`learning_rate[0]`) and head (`learning_rate[1]`) |

The logged names `train_loss`, `val_loss`, `val_<metric>` and
`epoch_test_<metric>` are what the checkpoints and `check_status.py` rely on.

`BSDSInference` (`deeprock/model_bsds.py`) overrides `_single_step` and the
test hooks for Thebe. It rebuilds full panels, sums BSDS counts across test
batches, and reports dataset-level ODS/OIS/AUPRC. With `bsds_path`, it also runs
the original py-bsds500 backend and writes `bsds_original.json`.

---

## The algorithm API

`deeprock/algorithms/`, modelled on DomainBed.

### `Algorithm`

```python
class Algorithm(L.LightningModule):
    def __init__(self, model: DeepRockModel, num_domains: int = 1, use_unlabeled: bool = False): ...

    @abstractmethod
    def update(self, domain_batches: DomainBatch,
               unlabeled_domain_batches: Optional[DomainBatch] = None,
               batch_idx: Optional[int] = None) -> Union[Tensor, Dict[str, Tensor]]:
        """One training step. Return the loss to minimize, or a dict with a
        "loss" key plus extra scalars to log (as train_step/<key>)."""
```

What the base class does for you:

| Area | Behavior |
|---|---|
| `training_step` | Calls `update(...)` and logs every extra key it returns (not `loss`) as `train_step/<key>`. With `use_unlabeled=True`, the batch is `(labeled, unlabeled)`. |
| Validation and test | Passed on to the model: `validation_step` and `test_step` call `model._single_step(batch, idx, "val"/"test")`. `on_train_epoch_end`, `on_validation_epoch_end`, `on_test_epoch_start` and `on_test_epoch_end` call the model's hooks. |
| Optimizers | `configure_optimizers()` returns `model.configure_optimizers()`. Override it if the algorithm has its own parameters. |
| Logging | Lightning only allows `self.log` on the top-level module it runs, so the base class sets `self.model.log = self.log`, and the model's logging goes through the algorithm. |
| Metrics | The `metrics` property returns `model.metrics`. Tasks replace validation/test metrics through it, e.g. in the binary threshold search. |
| Inference | `forward(x)` and `predict(x)` call `model(x)`. |
| Checkpoints | Weights are saved as `model.<...>`. `on_load_checkpoint` adds the prefix to checkpoints saved before the algorithm API, so they still load. `load_from_dg_checkpoint(path)` loads weights outside Lightning. |

**What `update` must do:** compute the loss with the model, and log the
training loss through `self.model._log_step(loss, y_hat, y, "train")`, or call
`self.model._single_step(batch, idx, "train")`, which does both. The
`train_loss` monitor and the best-train checkpoint depend on this.

### ERM

`deeprock/algorithms/erm.py`

```python
def update(self, domain_batches, unlabeled_domain_batches=None, batch_idx=None):
    batch = merge_domain_batches(domain_batches)
    return self.model._single_step(batch, batch_idx or 0, step_name="train")
```

With one domain, this is exactly the training step from before the algorithm
API: same batches, loss, logs, checkpoints and run folder.

### RSC

`deeprock/algorithms/rsc.py`: Representation Self-Challenging (Huang et al.,
2020), following DomainBed, adapted to dense prediction.

```python
RSC(model, num_domains=1, rsc_f_drop_factor=1/3, rsc_b_drop_factor=1/3, warmup_epochs=0)
```

Each step (after `warmup_epochs` epochs of plain ERM):

1. `f = model.forward_features(x)` and `p = model.forward_head(f)`. With a
   frozen backbone, `f` is detached and set to require gradients, so the mask
   can still be computed.
2. `g = d score / d f`, where `score` is the per-sample true-class score below.
3. **Channel mask:** average `g` over the spatial dimensions to get `(B, D)`.
   Per sample, keep the channels below the `(1 - f_drop)` quantile and mute the
   rest.
4. **Batch mask:** recompute the predictions with the muted features and
   measure each sample's drop in true-class confidence. Samples whose drop is
   below the `(1 - b_drop)` quantile keep all their features.
5. Compute the task loss on `head(f * mask)`. Log it through `model._log_step`,
   so `train_loss` and the training metrics come from the challenged
   predictions.

The "true-class score" for dense prediction, averaged per sample over valid
pixels (`y != -1`):

| Task type | Score (step 2) | Confidence (step 4) |
|---|---|---|
| `multiclass` | logit of the true class | softmax probability of the true class |
| `binary` | `(2y − 1) · logit` | `sigmoid((2y − 1) · logit)` |
| `regression` | `−(ŷ − y)²` | `−(ŷ − y)²` |

Extra logs: `train_step/rsc_active` (0 during warmup, 1 after),
`train_step/rsc_mean_mask` and `train_step/rsc_mean_change`.

### ERM++

`deeprock/algorithms/erm_plusplus.py`: ERM++ (Teterwak et al., 2023), ported
from minerva-domainbed.

```python
ERMPlusPlus(model, num_domains=1, weight_decay=0.0, head_steps=0, sma_start_iter=0.05,
            use_sma_for_prediction=True, use_lars=False, optimizer_kwargs=None,
            head_optimizer_kwargs=None, head_module_names=("prediction_head", "adapter"))
```

- **Loss:** the same step as ERM (`model._single_step`, same `train_loss` and
  training metrics).
- **Head warm-up:** manual optimization with two optimizers. For the first
  `head_steps` steps only the head is optimized: the modules of
  `head_module_names` that are `nn.Module`s, i.e. the prediction head (ASPP,
  PUP, ...) and the adapter when it has parameters (adapters are usually plain
  functions). Then the whole model (a frozen backbone stays frozen).
- **Optimizer:** `LARS` (in the same file) with `use_lars`, otherwise the
  model's optimizer (`benchmark(optimizer=...)`), with the model's learning
  rates (backbone, head) and `weight_decay`.
- **SMA:** `sma` (`nn.ModuleDict` with copies of the backbone and prediction
  head) follows the weights until `sma_start_iter`, then averages them after
  every step (floating-point buffers too; integer buffers are copied).
- **Evaluation:** with `use_sma_for_prediction`, the SMA weights are swapped
  into the model for validation, test and predict, so metrics, checkpoint
  selection (`val_loss`) and the final evaluation of every checkpoint use the
  averaged model. Checkpoints keep both: `model.*` (online) and `sma.*`.
- **Steps:** `head_steps` and `sma_start_iter` take an int (steps) or a float
  in [0, 1] (fraction of `trainer.estimated_stepping_batches`, resolved when
  training starts and printed).
- **Extra logs:** `train_step/head_only` and `train_step/sma_count`.
- **Limitations:** ReduceLROnPlateau only acts on the full-model optimizer.
  The SMA copy doubles the memory of the weights.

### Adding a new algorithm

1. Create `deeprock/algorithms/<name>.py` with an `Algorithm` subclass.
2. Export it in `deeprock/algorithms/__init__.py`.
3. Register it in `ALGORITHMS` in `deeprock/main.py`, and add the name to the
   `algorithm: Literal[...]` hint of `benchmark()`.
4. Add a named config to `algorithm_configs.yaml` for the eval scripts.

The example below is a GroupDRO-style algorithm. It weights each domain's loss
and uses the per-domain structure of `DomainBatch`:

```python
import torch
from typing import Optional
from deeprock.algorithms.algorithm import Algorithm
from deeprock.datamodules.base import DomainBatch
from deeprock.model import DeepRockModel


class GroupDRO(Algorithm):
    def __init__(self, model: DeepRockModel, num_domains: int = 1, eta: float = 1e-2):
        super().__init__(model=model, num_domains=num_domains)
        self.eta = eta
        # Buffers are saved in checkpoints together with the model weights.
        self.register_buffer("q", torch.ones(num_domains) / num_domains)

    def update(self, domain_batches: DomainBatch,
               unlabeled_domain_batches: Optional[DomainBatch] = None,
               batch_idx: Optional[int] = None):
        losses, preds, targets, idx = [], [], [], []
        for i, batch in enumerate(domain_batches.values()):
            if batch is None:            # this domain's loader is exhausted
                continue
            x, y, _ = batch
            y = self.model._prepare_target(y)
            y_hat = self.model(x)
            losses.append(self.model._loss_func(y_hat, y))
            preds.append(y_hat)
            targets.append(y)
            idx.append(i)
        losses = torch.stack(losses)

        with torch.no_grad():
            self.q[idx] *= torch.exp(self.eta * losses.detach())
            self.q /= self.q.sum()
        loss = (self.q[idx] * losses).sum()

        # Required: logs train_loss (checkpoint monitor) and the train metrics.
        self.model._log_step(loss, torch.cat(preds), torch.cat(targets), step_name="train")
        return {"loss": loss, **{f"q_{i}": self.q[i] for i in range(self.num_domains)}}
```

Then run it with `benchmark(..., algorithm="groupdro", algorithm_kwargs={"eta": 0.01})`.

Checklist:

- [ ] Pass `num_domains` to `super().__init__`, and accept extra options as keyword arguments.
- [ ] Skip `None` entries in `domain_batches`.
- [ ] Log the training loss with `model._log_step(...)` or `model._single_step(...)`.
- [ ] Do not override `validation_step` or `test_step`; evaluation must be the same for all algorithms.
- [ ] If the algorithm has its own trainable parameters, override `configure_optimizers` to include them.
- [ ] Keep option values serializable (numbers, strings, lists, dicts), so they fit in `config.yaml`.

---

## Tasks and evaluation protocol

`deeprock/tasks/base.py`

```python
class DeepRockTask:
    task_type: "binary" | "multiclass" | "regression"
    loss            # property: nn.Module
    metrics         # property: {name: torchmetrics.Metric}
    default_metric  # the main metric; in fast_mode it is the only test metric
    datamodule, out_channels, output_shape, num_domains
    def setup(self): ...    # builds the datamodule
    def eval(self, model, logs_dir, execution_id, ckpt_path, ckpt_name, ...): ...
```

| Base class | Loss | Metrics | `eval()` |
|---|---|---|---|
| `BinaryTask` | `BCEDiceLoss` | accuracy, precision, recall, specificity, Dice, IoU, MCC, AUPRC, TGS-IoU, ODS, OIS | 1. Sweeps 19 thresholds (0.05–0.95) on validation and writes `th_search.json`. 2. Picks the threshold with the best IoU. 3. Runs the test with that threshold. |
| `SegmentationTask` | `CrossEntropy` | mIoU and F1 (macro, micro, weighted) | test |
| `RegressionTask` | `MSEWithSqueeze` | MSE, MAE, PSNR, SSIM | test |

The test results go to `<run>/evaluate/<ckpt_name>/metrics.csv`.

### Adding a dataset or task

1. **Datamodule:** subclass `DeepRockDataModule`, set `task = "<task folder>"`,
   and fill in `AVAILABLE_DATASETS[name]` with the following fields:

   ```python
   AVAILABLE_DATASETS = {
       "my_dataset": {
           "partition": "partition_method_random",       # folder under processed/<task>/<dataset>/
           "readers": {stage: ((DataReader, kwargs), (LabelReader, kwargs)) for stage in ("train", "val", "test")},
           "data_transforms": TransformPipeline([CastTo("float32")]),
           "label_transforms": TransformPipeline([CastTo("int64")]),
           "out_channels": 1,
       }
   }
   ```

   Data is read from `<data_dir>/processed/<task>/<dataset>/<partition>/<stage>/...`.
2. **Task:** subclass `BinaryTask`, `SegmentationTask` or `RegressionTask`.
   Pass the datamodule class and set `default_metric`. Override `loss` if
   needed, as `SuperResolutionTask` does.
3. **Register:** add `"my_task:my_dataset": (MyTask, {"dataset": "my_dataset", "batch_size": ...})`
   to `TASKS`. Add the folder (e.g. `my_task/my_dataset`) to `tasks` in
   `check_status.py`, and to `sizes.yaml` for few-shot runs.

---

## Prediction heads

`deeprock/prediction_heads/`

```python
Head(embed_dim: int, out_channels: int, output_shape: Optional[Tuple[int, int]], model_resolution: Optional[int])
head(features: Tensor[B, embed_dim, h, w], dims: Tuple[H, W]) -> Tensor[B, out_channels, H', W']
```

| Name | Class |
|---|---|
| `linear` | `LinearSegmentationHead`: 1×1 convolution |
| `mlp` | `MLPSegmentationHead` |
| `aspp` | `DeepLabV3ASPP` |
| `pup` | `SETR_PUP`: progressive upsampling, for ViT features |

The output size depends on `model_resolution`:

- `None`, which is what `enforce_interpolation=True` passes: the head
  interpolates to `dims`, or to `output_shape` if the task sets one.
- An integer: the head predicts `model_resolution²` sub-pixels per feature,
  with no interpolation. This is the eval scripts' `-regression` variant.

A custom head can be passed directly as a module, `prediction_head=MyHead(...)`.
`benchmark()` checks that it accepts the backbone's features.

---

## Backbones and adapters

- **Backbone:** any `nn.Module`. Without an adapter, `backbone(x)` must return
  `(B, D, h, w)`.
- **Adapter:** `adapter(backbone, x, task_type) -> (B, D, h, w)` converts other
  outputs into a feature map, e.g. ViT token sequences. `deeprock/adapters/vit.py`
  covers DINOv2-style outputs (`x_norm_patchtokens`), and
  `deeprock/backbones/sfm.py:sfm_vit_adapter` covers SFM.
- `deeprock/backbones/sfm.py` contains the SFM ViT:
  - `SFMViT(vit="b"|"l", img_size)`, which takes only serializable arguments
    and can therefore be described in `config.yaml`;
  - `instantiate(img_size, is_vit_B, random)`, which loads the checkpoint and
    interpolates the positional embeddings to `img_size`;
  - `sfm_vit_adapter`.
- Inputs are grayscale, repeated to `channels` (3 for ImageNet-style CNNs, 1
  for SFM), and padded to a multiple of `model_resolution` (16 for ViT-16).

---

## Evaluation scripts (`eval_common.py`)

`eval_deeplab.py` and `eval_sfm.py` each define only an `EvalSpec`. The shared
`main(spec, script)` builds the command-line options, chooses the log folders,
runs the regular or fewshot loop, and calls `run_benchmark`.

```python
EvalSpec(
    prefix=lambda args: "deeplab",                      # experiment folder prefix
    task_images={"facies:aicrowd_seamai": (1008, 592)},  # tasks this script runs (and their input sizes)
    prediction_heads=["linear", "mlp", "aspp", "linear-regression", "mlp-regression"],
    build_backbone=lambda task, img_size, args: Backbone(module, config, adapter, weights),
    benchmark_kwargs=dict(optimizer=torch.optim.Adam, model_resolution=8, channels=3),
    logs_root={"regular": "logs", "fewshot": "logs_fewshot"},
    eval_defaults={                                     # per-mode benchmark() / option defaults
        "regular": dict(stages="train+evaluate", skip_completed=False, progress_bar_refresh_rate=None),
        "fewshot": dict(stages="evaluate", skip_completed=True, progress_bar_refresh_rate=50, drop_last_train=True),
    },
    add_args=None,                                      # extra options, e.g. --vit for SFM
)
```

To evaluate a new backbone, copy `eval_sfm.py`, change `build_backbone`,
`prefix` and `benchmark_kwargs`, and add a case to `eval_toptop.sh` for Slurm.

Experiment folder name:
`<prefix>__<head>__<pretrain|random>__<fullft|freeze>__lr=<lr>__algo=<config>[__subset=<type>__<size>]`
(e.g. `deeplab__aspp__pretrain__fullft__lr=0.001__algo=erm_fixed`).

---

## Run files: config, run info, outputs

| File | Written by | Content |
|---|---|---|
| `config.yaml` | `benchmark(experiment_metadata=...)`; built by `deeprock.cli.main` or `run_benchmark` (only when training) | Every `benchmark()` argument in jsonargparse format, including defaults. Rerun with `python -m deeprock.cli --config config.yaml`. Objects appear as `class_path`/`init_args`. |
| `run_info.yaml` | `benchmark()`, when training starts (`deeprock.metadata.build_run_info`) | Values resolved at runtime, listed below |
| `outputs/{stdout,stderr}_<stages>_<timestamp>[_rank<N>].log` | `deeprock.outputs.using_redirected_outputs` | Copies of the console output; the terminal output is unchanged |

`run_info.yaml` contains:

- **Task:** class, type, default metric, loss and test metrics.
- **Datamodule:** batch sizes used (train, eval, val), crop size, model
  resolution, normalization, number of domains and subset.
- **Data sizes:** number of samples per split, batches per epoch, input and
  label shapes, output channels and output shape.
- **Model:** model and algorithm classes, and parameter counts (total and
  trainable).
- **Training:** algorithm and options, learning rates, optimizer, epochs or
  steps, precision and devices.
- **Environment:** Python, torch and Lightning versions, CUDA and GPUs, and
  `variables`: the environment variables (also printed when `benchmark()`
  starts). Values of variables named like `*SECRET*`, `*PASSWORD*`,
  `*TOKEN*`, `*KEY*`, `*AUTH*`, ... are replaced by `***`, and credentials
  in URLs (`scheme://user:pass@host`) by `***@`.
- **Run information:** host, command, git commit and uncommitted changes.
- **`extra`:** your `run_metadata`.

Helpers:

```python
from deeprock.cli import run_benchmark, dump_benchmark_config
run_benchmark(backbone=..., backbone_config={...}, run_metadata={...}, **benchmark_kwargs)
yaml_text = dump_benchmark_config(backbone, backbone_config, **benchmark_kwargs)
```

If jsonargparse cannot represent a value, `dump_benchmark_config` prints a
warning and writes a plain YAML instead (`deeprock.metadata.build_experiment_metadata`).
That YAML has the same information but cannot be loaded with `--config`.
Writing `run_info.yaml` never stops a run; failures only print a warning.

---

## Checkpoints

- `best-val-...ckpt` and `best-train-...ckpt` hold weights only; `last.ckpt` is
  the full training state.
- A newer run overwrites them (no version counter). The evaluation picks the
  newest file of each kind by modification time.
- Weights are stored under the algorithm, as `model.backbone.*` and
  `model.prediction_head.*`, plus any algorithm buffers.
- Older checkpoints without the `model.` prefix are converted automatically
  when loaded.

To load a checkpoint outside Lightning, rebuild the model and algorithm (e.g.
with `benchmark(..., dry_run=True)`'s arguments), then call
`algorithm.load_from_dg_checkpoint(path)`.

---

## Reproducibility

- `execution_id` is the seed: `L.seed_everything(execution_id, workers=True)`,
  called after the model is built and before training and evaluation.
- Datasets with `crop_size` seed their random crops with `(epoch + seed) * len + idx`.
- `config.yaml` and `run_info.yaml` record the arguments, the resolved values,
  the git commit, and whether there were uncommitted changes.

---

## Known limitations

- **Single training domain:** there is one domain per dataset today.
  `DomainBatch`, `CombinedLoader` and `num_domains` are in place, but
  multi-domain datamodules (e.g. one loader per survey) still have to be
  written. Validation and test are not reported per domain.
- **`TASKS` defaults change in place:** `benchmark()` writes `batch_size`,
  subset and `drop_last_train` into the `TASKS` dictionary. Several calls in
  one process share these changes. The eval scripts are not affected, because
  they pass the same values on every call.
- **Dense RSC is an adaptation:** the per-sample "true-class score" for
  segmentation and regression is defined in [RSC](#rsc). It is not part of the
  original method.
- **`fast_mode` with binary tasks:** the threshold search still runs, and
  `BinaryTask.eval` puts the full metric set back for the test. Binary tasks
  therefore report every test metric even in `fast_mode`; only the checkpoints
  are reduced (best-val only).
