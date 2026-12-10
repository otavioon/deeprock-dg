import copy
from datetime import datetime
from contextlib import contextmanager
import os
from pathlib import Path
from typing import List, Union, Literal, Callable, Optional, Tuple, Dict, Any

import torch
from torch import nn
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
from minerva.utils.typing import PathLike

from deeprock.tasks import (
    DeepRockTask,
    BinaryChannelIdentificationTask,
    ChannelIdentificationTask,
    FaciesTask,
    FaultsTask,
    SaltTask,
    SeismicAttributeTask,
    SuperResolutionTask,
)
from deeprock.model import DeepRockModel
from deeprock.algorithms import Algorithm, ERM, ERMPlusPlus, RSC
from deeprock.model_bsds import BSDSInference
from deeprock.outputs import output_log_paths, using_redirected_outputs
from deeprock.metadata import build_run_info, environment_variables, update_run_info
from deeprock.callbacks import DeviceStatsCSVMonitor, LoggedBatchSizeFinder, ReduceLROnPlateauCallback, RunInfoUpdater
from deeprock.loggers import MergingCSVLogger
from deeprock.prediction_heads.linear import LinearSegmentationHead
from deeprock.prediction_heads.mlp import MLPSegmentationHead
from deeprock.prediction_heads.aspp import DeepLabV3ASPP
from deeprock.prediction_heads.setr_pup import SETR_PUP

TASKS: Dict[str, Tuple[Callable[..., DeepRockTask], Dict[str, Any]]] = {
    "binary_channel_identification:cigChannel": (
        BinaryChannelIdentificationTask,
        {"dataset": "cigChannel", "batch_size": 128, "eval_batch_size": 256},
    ),
    # Same data, training split augmented as facies:aicrowd_seamai_augmented
    "binary_channel_identification:cigChannel_augmented": (
        BinaryChannelIdentificationTask,
        {"dataset": "cigChannel_augmented", "batch_size": 128, "eval_batch_size": 256},
    ),
    "channel_identification:cigChannel": (
        ChannelIdentificationTask,
        {"dataset": "cigChannel", "batch_size": 128, "eval_batch_size": 256},
    ),
    # No augmentation
    "facies:aicrowd_seamai": (FaciesTask, {"dataset": "aicrowd_seamai"}),
    # Same data, training split augmented (amplitude scaling + Gaussian blur, p=0.5 each)
    "facies:aicrowd_seamai_augmented": (FaciesTask, {"dataset": "aicrowd_seamai_augmented"}),
    # F3 sections with facies labels (same data/partition as seismic_attribute_computation:F3)
    "facies:f3": (FaciesTask, {"dataset": "f3"}),
    # Same data, training split augmented as facies:aicrowd_seamai_augmented
    "facies:f3_augmented": (FaciesTask, {"dataset": "f3_augmented"}),
    "faults:thebe": (FaultsTask, {"dataset": "thebe", "batch_size": 1024}),
    "salt:tgs": (SaltTask, {"dataset": "tgs"}),
    # Same data, training split augmented as facies:aicrowd_seamai_augmented
    "salt:tgs_augmented": (SaltTask, {"dataset": "tgs_augmented"}),
    "seismic_attribute_computation:F3:envelope": (
        SeismicAttributeTask,
        {"dataset": "F3", "attribute": "envelope"},
    ),
    "seismic_attribute_computation:F3:semblance": (
        SeismicAttributeTask,
        {"dataset": "F3", "attribute": "semblance"},
    ),
    "super_resolution:seismic_super_resolution": (
        SuperResolutionTask,
        {"dataset": "seismic_super_resolution"},
    ),
}

PREDICTION_HEADS: Dict[str, Callable[..., nn.Module]] = {
    "linear": LinearSegmentationHead,
    "mlp": MLPSegmentationHead,
    "aspp": DeepLabV3ASPP,
    "pup": SETR_PUP,
}


ALGORITHMS: Dict[str, Callable[..., Algorithm]] = {
    "erm": ERM,
    "rsc": RSC,
    "erm_plusplus": ERMPlusPlus,
}


@contextmanager
def mark_done(done_file: str):
    try:
        yield
    except Exception:
        raise
    else:
        done_file.parent.mkdir(parents=True, exist_ok=True)
        with open(done_file, "w") as f:
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(now)


def is_training(run_dir: PathLike) -> bool:
    """True if the run's control files say it is training: TRAIN_START
    exists and TRAIN_DONE does not (also true for a run that crashed or was
    killed during training)."""
    run_dir = Path(run_dir)
    return (run_dir / "TRAIN_START").exists() and not (run_dir / "TRAIN_DONE").exists()


def write_run_info(path: Path, **kwargs):
    """Write `build_run_info(**kwargs)` to `path`. Never fails the run."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(build_run_info(**kwargs))
        print(f"Run info saved to {path}")
    except Exception as e:
        print(f"WARNING: could not save run info to {path}: {e!r}")


def checkpointing_callbacks(ckpt_path: Path):
    checkpoint_val = ModelCheckpoint(
        dirpath=ckpt_path,
        filename="best-val-{epoch:02d}-{step:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,  # Only save weights to reduce storage space
        enable_version_counter=False,  # Disable version counter to always overwrite the best val checkpoint
    )
    checkpoint_train = ModelCheckpoint(
        dirpath=ckpt_path,
        filename="best-train-{epoch:02d}-{step:02d}-{train_loss:.4f}",
        monitor="train_loss",
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=True,  # Only save weights to reduce storage space
        enable_version_counter=False,  # Disable version counter to always overwrite the best train checkpoint
    )
    checkpoint_last = ModelCheckpoint(
        dirpath=ckpt_path,
        save_last=True,
        save_top_k=0,
        monitor=None,
        save_weights_only=False,  # Save full checkpoint for the last one to allow resuming training if needed
        enable_version_counter=False,  # Disable version counter to always overwrite the last checkpoint
    )
    return checkpoint_val, checkpoint_train, checkpoint_last


def locate_checkpoints(ckpt_dir: Path):
    best_val_ckpt = None
    best_val_timestamp = 0
    best_train_ckpt = None
    best_train_timestamp = 0
    last_ckpt = None
    last_timestamp = 0
    

    for ckpt in ckpt_dir.glob("*.ckpt"):
        ckpt_timestamp = os.path.getmtime(ckpt)
        if "best-val" in ckpt.name:
            if ckpt_timestamp > best_val_timestamp:
                best_val_ckpt = ckpt
                best_val_timestamp = ckpt_timestamp
        elif "best-train" in ckpt.name:
            if ckpt_timestamp > best_train_timestamp:
                best_train_ckpt = ckpt
                best_train_timestamp = ckpt_timestamp
        elif "last" in ckpt.name:
            if ckpt_timestamp > last_timestamp:
                last_ckpt = ckpt
                last_timestamp = ckpt_timestamp

    return best_val_ckpt, best_train_ckpt, last_ckpt


def resume_point(ckpt_dir: Path, run_info_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Where an interrupted training can resume: {"ckpt", "epoch",
    "global_step", "batch_size"} from `<ckpt_dir>/last.ckpt` (full checkpoint,
    saved at every validation / epoch end), or None if there is none or it
    cannot be read (e.g. killed while writing it). batch_size: the training
    batch size of the interrupted attempt (run_info.yaml), if known."""
    _, _, last = locate_checkpoints(Path(ckpt_dir)) if Path(ckpt_dir).is_dir() else (None, None, None)
    if last is None:
        return None
    try:
        ckpt = torch.load(last, map_location="cpu", weights_only=False, mmap=True)
        point = {"ckpt": str(last), "epoch": int(ckpt["epoch"]), "global_step": int(ckpt["global_step"])}
        del ckpt
    except Exception as e:
        print(f"WARNING: cannot resume from {last} ({e!r}); training from scratch")
        return None
    try:
        import yaml

        info = yaml.safe_load(Path(run_info_path).read_text()) if run_info_path and Path(run_info_path).exists() else {}
        point["batch_size"] = int(((info or {}).get("datamodule") or {}).get("batch_size") or 0) or None
    except Exception:
        point["batch_size"] = None
    return point


def benchmark(
    backbone: nn.Module,
    task: str,
    data_dir: PathLike,
    logs_dir: PathLike,
    algorithm: Literal["erm", "rsc", "erm_plusplus"] = "erm",
    algorithm_kwargs: Optional[Dict[str, Any]] = None,
    prediction_head: Union[
        Literal["linear", "mlp", "aspp", "pup"], nn.Module
    ] = "linear",
    backbone_adapter: Optional[Callable] = None,
    epochs: Optional[int] = None,
    max_steps: Optional[int] = None,
    learning_rate: Union[float, Tuple[float, float]] = 1e-4,
    freeze_backbone: bool = False,
    optimizer: type = torch.optim.Adam,
    norm: Optional[Literal["znorm", "clipnorm"]] = None,
    domain_norm: Optional[List[Tuple[int, int]]] = None,
    model_resolution: Optional[int] = None,
    crop_size: Optional[Tuple[int, int]] = None,
    channels: int = 3,
    enforce_interpolation: bool = True,
    accelerator: Literal["cpu", "gpu"] = "gpu",
    devices: Union[str, int, List[int]] = "auto",
    precision: str = "32-true",
    execution_id: int = 0,
    stages: Literal["train", "evaluate", "train+evaluate"] = "train+evaluate",
    batch_size: Optional[int] = None,
    eval_batch_size: Optional[int] = None,
    experiment_metadata: Optional[str] = None,
    debug_mode: bool = False,
    subset_type: Optional[Literal["random", "binary_tree", "first_n"]] = None,
    subset_size: Optional[int] = None,
    subset_kwargs: Optional[Dict[str, Any]] = None,
    drop_last_train: bool = True,
    progress_bar_refresh_rate: Optional[int] = 1,
    skip_completed: bool = False,
    skip_running: bool = False,
    dry_run: bool = False,
    fast_mode: bool = False,
    bsds_path: PathLike = None,
    log_outputs: bool = True,
    run_metadata: Optional[Dict[str, Any]] = None,
    device_stats_every_n_steps: Optional[int] = 50,
    test_during_validation: Optional[bool] = None,
    batch_size_finder: bool = False,
    batch_size_finder_kwargs: Optional[Dict[str, Any]] = None,
    reduce_lr_on_plateau: bool = False,
    reduce_lr_on_plateau_kwargs: Optional[Dict[str, Any]] = None,
    resume: bool = True,
):
    """Train and/or evaluate `backbone` (+ prediction head) on a DeepRock task.

    Parameters
    ----------
    resume : bool, default True
        Resume an interrupted training from its `checkpoints/last.ckpt`
        (full state: weights, optimizer, epoch/step, callbacks such as the
        best-val/best-train checkpoints and ReduceLROnPlateau) instead of
        starting over. Only when the run's training started (TRAIN_START)
        and did not finish (no TRAIN_DONE) and last.ckpt can be read; a
        training re-run after TRAIN_DONE (skip_completed=False) still starts
        from scratch. The resumed run keeps the previous attempt's training
        batch size (run_info.yaml; the batch size finder is not run again)
        and the rows of train/metrics.csv logged up to the checkpoint.
    skip_completed : bool, default False
        Skip the stages already completed (TRAIN_DONE / EVALUATE_DONE).
    skip_running : bool, default False
        Do nothing if the run (task, execution_id) is training, according to
        its control files: TRAIN_START exists and TRAIN_DONE does not (see
        `is_training`). A run that crashed or was killed during training
        looks the same, so it is skipped too: re-run it without
        skip_running (or delete its TRAIN_START).
    test_during_validation : bool, optional
        Also evaluate the test set at every validation during training and log
        `test_loss` / `test_<metric>` to train/metrics.csv (monitoring
        only; checkpoints are still selected by val_loss). None uses the task
        default (`DeepRockTask.test_during_validation`: True for
        facies and salt, False otherwise; salt logs only test_tgs-iou).
    batch_size_finder : bool, default False
        Before training, search the largest training batch size that fits in
        memory (Lightning's BatchSizeFinder, starting from the configured batch
        size; see `deeprock.callbacks.LoggedBatchSizeFinder`). The search is
        printed on screen and saved to run_info.yaml (`batch_size_finder`).
        `batch_size_finder_kwargs`: mode ("power"|"binsearch"),
        steps_per_trial, max_trials, init_val, max_batch_size.
        Skipped with more than one device.
    reduce_lr_on_plateau : bool, default False
        Multiply the learning rates by `factor` when `val_loss` has not
        improved for `patience` validations (`deeprock.callbacks.ReduceLROnPlateauCallback`).
        `reduce_lr_on_plateau_kwargs`: monitor, mode, factor (0.5), patience
        (5), threshold, threshold_mode, cooldown, min_lr (1e-7). The learning
        rates are logged as lr/backbone and lr/head; reductions go to run_info.yaml.
    device_stats_every_n_steps : int, optional
        Log device (GPU memory/utilization, CPU) stats every N training steps
        and validation batches (and at the first batch after 30 s without a row)
        to `<logs_dir>/<task>/<execution_id>/device_stats/metrics.csv`, with a
        timestamp (see `deeprock.callbacks.DeviceStatsCSVMonitor`). None disables it.
    run_metadata : dict, optional
        Extra (serializable) information about the run (e.g. backbone weights,
        script arguments). Saved, together with values resolved at runtime
        (datamodule batch sizes, dataset sizes, parameter counts, ...), to
        `<logs_dir>/<task>/<execution_id>/run_info.yaml` when training runs.
    """
    if max_steps is None and epochs is None:
        raise ValueError("Either num_steps or epochs must be provided!")

    # Check if num_steps and epochs are mutually exclusive
    if max_steps is not None and epochs is not None:
        raise ValueError(
            "num_steps and epochs are mutually exclusive! Please provide only one of them."
        )
    if norm not in ["clipnorm", "znorm", None]:
        raise ValueError(
            "Invalid normalization. 'norm' can only be one of ['clipnorm', 'znorm', None]"
        )

    # Cast to Path objects
    data_dir = Path(data_dir)
    logs_dir = Path(logs_dir)

    selected_task = TASKS.get(task)
    if selected_task is None:
        raise ValueError(
            f"Invalid task: {task}! Task must be one of the following: {', '.join(TASKS)}"
        )

    if skip_running and not dry_run:
        _run_dir = logs_dir / os.path.join(*task.lower().split(":")) / str(execution_id)
        if is_training(_run_dir):
            print(
                f"Run {_run_dir} is training (TRAIN_START from "
                f"{(_run_dir / 'TRAIN_START').read_text().strip() or '?'}, no TRAIN_DONE). Skipping..."
            )
            return

    # Task kwargs is the dataset kwargs for the selected
    task_kwargs = selected_task[1]
    # override batch size if provided as argument
    if batch_size is not None:
        task_kwargs["batch_size"] = batch_size
    # override eval batch size if provided as argument
    if eval_batch_size is not None:
        task_kwargs["eval_batch_size"] = eval_batch_size

    if subset_type is not None:
        task_kwargs["train_subset_type"] = subset_type
        task_kwargs["train_subset_size"] = subset_size
        task_kwargs["train_subset_kwargs"] = subset_kwargs or {}
    # This is useful when subset samples is less than batch size, and we want to avoid dropping the last batch
    task_kwargs["drop_last_train"] = drop_last_train

    deeprock_task = selected_task[0](
        data_dir=data_dir,
        norm=norm,
        domain_norm=domain_norm,
        model_resolution=model_resolution,
        crop_size=crop_size,
        channels=channels,
        fast_mode=fast_mode,
        **task_kwargs,
    )

    deeprock_task.setup()

    if deeprock_task.task_type is None:
        raise ValueError("Task type must be defined in the task class!")

    if test_during_validation is None:
        test_during_validation = deeprock_task.test_during_validation
    deeprock_task.datamodule.val_with_test = test_during_validation

    meta_data = (
        torch.from_numpy(deeprock_task.datamodule.train_dataset[0][0])  # type: ignore
        .unsqueeze(0)
        .to("meta")
    )
    meta_backbone = copy.deepcopy(backbone).to("meta")
    meta_output = (
        meta_backbone(meta_data)
        if backbone_adapter is None
        else backbone_adapter(meta_backbone, meta_data, deeprock_task.task_type)
    )
    if isinstance(prediction_head, nn.Module):
        meta_ph = copy.deepcopy(prediction_head).to("meta")
        try:
            meta_ph(meta_output)
        except:
            raise RuntimeError("Prediction Head is incompatible with backbone output!")
    else:
        embed_dim = meta_output.shape[1]
        prediction_head = PREDICTION_HEADS[prediction_head](
            embed_dim=embed_dim,
            out_channels=deeprock_task.out_channels,
            output_shape=deeprock_task.output_shape,
            model_resolution=None if enforce_interpolation else model_resolution,
        )

    if isinstance(learning_rate, float):
        learning_rate = [learning_rate, learning_rate]  # type: ignore
    elif len(learning_rate) == 1:  # type: ignore
        learning_rate = [learning_rate[0], learning_rate[0]]  # type: ignore
    elif len(learning_rate) > 2:  # type: ignore
        raise ValueError(
            "At most 2 learning rate values can be provided! One for the backbone and the second one for the prediction_head"
        )

    if freeze_backbone:
        learning_rate[0] = 0  # type: ignore

    if isinstance(learning_rate, list):
        learning_rate = tuple(learning_rate)  # type: ignore

    model_cls = BSDSInference if task == "faults:thebe" else DeepRockModel
    algorithm_cls = ALGORITHMS.get(algorithm)
    if algorithm_cls is None:
        raise ValueError(
            f"Invalid algorithm: {algorithm}! Algorithm must be one of the following: {', '.join(ALGORITHMS)}"
        )

    model = model_cls(
        backbone=backbone,
        prediction_head=prediction_head,
        adapter=backbone_adapter,
        loss_fn=deeprock_task.loss,
        task_type=deeprock_task.task_type,
        learning_rate=learning_rate,  # type: ignore
        train_metrics=deeprock_task.train_metrics,
        val_metrics=deeprock_task.val_metrics,
        test_metrics=deeprock_task.test_metrics,
        # Test set during training: the final test's metric set, or the
        # task's subset (test_during_validation_metrics); new instances
        val_test_metrics=deeprock_task.val_test_metrics if test_during_validation else None,
        optimizer=optimizer,
        bsds_path=bsds_path,
    )

    # The algorithm encapsulates the model and defines how it is trained.
    # Validation/test/checkpoint selection are delegated to the model.
    algorithm_module = algorithm_cls(
        model=model,
        num_domains=deeprock_task.num_domains,
        **(algorithm_kwargs or {}),
    )

    # Dry run only checks model instantiation and compatibility with input.
    # Returns the task (data set up) and the model, e.g. to load a checkpoint
    # and predict (predict_best_runs.py).
    if dry_run:
        return deeprock_task, algorithm_module

    # Same layout as before the algorithm API (<logs_dir>/<task>/<execution_id>).
    # Callers distinguish algorithms/configs through `logs_dir` itself.
    logs_dir = Path(logs_dir) / os.path.join(*task.lower().split(":"))
    ckpt_dir = logs_dir / str(execution_id) / "checkpoints"

    run_dir = logs_dir / str(execution_id)
    # Tee stdout/stderr into <run_dir>/outputs/{stdout,stderr}_<stages>_<timestamp>.log
    # (terminal output is unchanged).
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    stdout_path, stderr_path = output_log_paths(
        run_dir / "outputs", f"{stages.replace('+', '_')}_{timestamp}"
    )
    with using_redirected_outputs(
        output_path=stdout_path,
        error_path=stderr_path,
        mode="w",
        ignore=not log_outputs,
    ):
        if log_outputs:
            print(f"Logging stdout to {stdout_path} and stderr to {stderr_path}")
        # Environment variables (secrets masked); also saved in run_info.yaml (environment.variables)
        env_vars = environment_variables()
        print(f"Environment variables ({len(env_vars)}, secrets masked):")
        for name, value in env_vars.items():
            print(f"    {name}={value}")
        if experiment_metadata is not None:
            config_dir = logs_dir / str(execution_id) / "config.yaml"
            config_dir.parent.mkdir(parents=True, exist_ok=True)
            with open(config_dir, "w") as f:
                f.write(experiment_metadata)
            print(f"Experiment metadata saved to {config_dir}")
        # Set seed as same as the execution_id
        L.seed_everything(execution_id, workers=True)
        train_start_file = logs_dir / str(execution_id) / "TRAIN_START"
        train_done_file = logs_dir / str(execution_id) / "TRAIN_DONE"
        evaluate_done_file = logs_dir / str(execution_id) / "EVALUATE_DONE"

        if stages in ["train", "train+evaluate"]:
            resume_from = None
            if resume and train_start_file.exists() and not train_done_file.exists():
                resume_from = resume_point(ckpt_dir, run_dir / "run_info.yaml")
            if train_done_file.exists() and skip_completed:
                print(
                    f"Training already completed for execution_id {execution_id}. Skipping training..."
                )
            else:
                if train_done_file.exists():
                    print(
                        f"Training already completed for execution_id {execution_id}. Re-running training..."
                    )
                    train_done_file.unlink(
                        missing_ok=True
                    )  # Remove the TRAIN_DONE file to allow re-running training
                # As train changes, we need to remove the EVALUATE_DONE file to allow re-running evaluation
                evaluate_done_file.unlink(
                    missing_ok=True
                )  # Remove the EVALUATE_DONE file to allow re-running evaluation
                with mark_done(train_start_file):
                    pass # Log execution start

                if resume_from is not None:
                    print(
                        f"Resuming training from {resume_from['ckpt']} "
                        f"(epoch {resume_from['epoch']}, global step {resume_from['global_step']})"
                    )
                    if resume_from.get("batch_size"):
                        # same batch size as the interrupted attempt (steps/epoch, LR schedule)
                        deeprock_task.datamodule.batch_size = resume_from["batch_size"]
                        print(f"\tbatch size of the previous attempt: {resume_from['batch_size']} (batch size finder not run)")
                elif resume:
                    print("Training from scratch (nothing to resume: no interrupted training with a readable last.ckpt)")

                write_run_info(
                    run_dir / "run_info.yaml",
                    task=task,
                    deeprock_task=deeprock_task,
                    model=model,
                    algorithm_module=algorithm_module,
                    training=dict(
                        algorithm=algorithm,
                        algorithm_kwargs=algorithm_kwargs or {},
                        learning_rate=learning_rate,
                        freeze_backbone=freeze_backbone,
                        optimizer=optimizer,
                        epochs=epochs,
                        max_steps=max_steps,
                        val_check_interval=(
                            max_steps // 10 if max_steps is not None else None
                        ),
                        accelerator=accelerator,
                        devices=devices,
                        precision=precision,
                        seed=execution_id,
                        debug_mode=debug_mode,
                        fast_mode=fast_mode,
                        enforce_interpolation=enforce_interpolation,
                        test_during_validation=test_during_validation,
                        batch_size_finder=batch_size_finder,
                        batch_size_finder_kwargs=batch_size_finder_kwargs or {},
                        reduce_lr_on_plateau=reduce_lr_on_plateau,
                        reduce_lr_on_plateau_kwargs=reduce_lr_on_plateau_kwargs or {},
                        resume=resume,
                        resumed_from=resume_from,
                    ),
                    extra=run_metadata,
                )

                with mark_done(train_done_file):
                    train_summary = train(
                        logs_dir=logs_dir,
                        epochs=epochs,
                        max_steps=max_steps,
                        accelerator=accelerator,
                        devices=devices,
                        precision=precision,
                        execution_id=execution_id,
                        debug_mode=debug_mode,
                        progress_bar_refresh_rate=progress_bar_refresh_rate,
                        deeprock_task=deeprock_task,
                        model=algorithm_module,
                        ckpt_dir=ckpt_dir,
                        fast_mode=fast_mode,
                        device_stats_every_n_steps=device_stats_every_n_steps,
                        batch_size_finder=batch_size_finder and resume_from is None,
                        batch_size_finder_kwargs=batch_size_finder_kwargs,
                        reduce_lr_on_plateau=reduce_lr_on_plateau,
                        reduce_lr_on_plateau_kwargs=reduce_lr_on_plateau_kwargs,
                        run_info_path=run_dir / "run_info.yaml",
                        resume_from=resume_from,
                    )
                    # Values only known after training (batch size found, LR reductions)
                    update_run_info(run_dir / "run_info.yaml", train_summary)

        if stages in ["evaluate", "train+evaluate"]:
            if evaluate_done_file.exists() and skip_completed:
                print(
                    f"Evaluation already completed for execution_id {execution_id}. Skipping evaluation..."
                )
            else:
                if evaluate_done_file.exists():
                    print(
                        f"Evaluation already completed for execution_id {execution_id}. Re-running evaluation..."
                    )
                    evaluate_done_file.unlink(
                        missing_ok=True
                    )  # Remove the EVALUATE_DONE file to allow re-running evaluation

                # Evaluate Checkpoints
                with mark_done(evaluate_done_file):
                    evaluate(
                        logs_dir=logs_dir,
                        accelerator=accelerator,
                        devices=devices,
                        precision=precision,
                        execution_id=execution_id,
                        deeprock_task=deeprock_task,
                        model=algorithm_module,
                        ckpt_dir=ckpt_dir,
                    )


def train(
    logs_dir,
    epochs,
    max_steps,
    accelerator,
    devices,
    precision,
    execution_id,
    debug_mode,
    progress_bar_refresh_rate,
    deeprock_task,
    model,
    ckpt_dir,
    fast_mode=False,
    device_stats_every_n_steps=None,
    batch_size_finder=False,
    batch_size_finder_kwargs=None,
    reduce_lr_on_plateau=False,
    reduce_lr_on_plateau_kwargs=None,
    run_info_path=None,
    resume_from=None,
):
    """Fit the model. `run_info_path` gets the resolved batch size and batch
    counts as soon as training starts. Returns a summary (batch size finder,
    final progress, LR scheduler results) that `benchmark()` adds to
    run_info.yaml after training."""

    # One row per epoch: train, val and val_test (test during validation)
    # metrics of the same epoch share a line in train/metrics.csv
    CSVlogger = MergingCSVLogger(
        save_dir=logs_dir, name=str(execution_id), version="train",
        # resumed: keep the rows logged up to the checkpoint
        keep_rows_before_step=resume_from["global_step"] if resume_from else None,
    )
    checkpoint_val_cb, checkpoint_train_cb, checkpoint_last_cb = (
        checkpointing_callbacks(ckpt_dir)
    )

    if debug_mode:
        print(
            "Debug mode is ON. Reducing the number of batches for training and validation to 10."
        )
        additional_trainer_args = {
            "limit_train_batches": 10,
            "limit_val_batches": 10,
            "limit_test_batches": 10,
            "limit_predict_batches": 10,
        }
    else:
        additional_trainer_args = {}

    if max_steps is not None:
        additional_trainer_args["max_steps"] = max_steps
        additional_trainer_args["val_check_interval"] = max_steps // 10
        additional_trainer_args["check_val_every_n_epoch"] = None
    else:
        additional_trainer_args["max_epochs"] = epochs

    callbacks = [checkpoint_val_cb] if fast_mode else [checkpoint_val_cb, checkpoint_train_cb, checkpoint_last_cb] 
    if device_stats_every_n_steps is not None:
        # Separate CSV (<run>/device_stats/metrics.csv): train/metrics.csv is unchanged
        callbacks.append(
            DeviceStatsCSVMonitor(
                save_dir=logs_dir,
                name=str(execution_id),
                version="device_stats",
                every_n_steps=device_stats_every_n_steps,
                append=resume_from is not None,
            )
        )
    if progress_bar_refresh_rate is not None:
        tqdm_progress_bar = TQDMProgressBar(refresh_rate=progress_bar_refresh_rate)
        callbacks.append(tqdm_progress_bar)
    else:
        print(
            "Progress bar refresh rate is set to None. Progress bar will not be displayed."
        )
        additional_trainer_args["enable_progress_bar"] = False

    plateau_cb = None
    if reduce_lr_on_plateau:
        plateau_cb = ReduceLROnPlateauCallback(**(reduce_lr_on_plateau_kwargs or {}))
        callbacks.append(plateau_cb)
        getattr(model, "model", model).log_lr = True

    trainer = L.Trainer(
        logger=CSVlogger,
        callbacks=callbacks,
        accelerator=accelerator,
        devices=devices,
        precision=precision,  # type: ignore
        # Temporary files (e.g. the batch size finder's checkpoint) go to the run folder
        default_root_dir=str(Path(logs_dir) / str(execution_id)),
        **additional_trainer_args,
    )

    datamodule = deeprock_task.datamodule
    summary: Dict[str, Any] = {}
    bsf_cb = None
    if batch_size_finder:
        if trainer.world_size > 1:
            print("Batch size finder skipped: not supported with more than one device.")
            summary["batch_size_finder"] = {"enabled": False, "reason": "multiple devices"}
        else:
            bsf_cb = LoggedBatchSizeFinder(**(batch_size_finder_kwargs or {}))
            trainer.callbacks.insert(0, bsf_cb)
    else:
        summary["batch_size_finder"] = {"enabled": False}
    if run_info_path is not None:
        # after the batch size finder (which runs at on_fit_start)
        trainer.callbacks.append(RunInfoUpdater(run_info_path, batch_size_finder=bsf_cb))

    # Train + Val (resumed: from last.ckpt)
    trainer.fit(model, datamodule, ckpt_path=resume_from["ckpt"] if resume_from else None)

    if bsf_cb is not None:
        summary["batch_size_finder"] = bsf_cb.result
    summary["batch_size_used"] = {
        "train": getattr(datamodule, "batch_size", None),
        "eval": getattr(datamodule, "eval_batch_size", None),
    }
    if resume_from is not None:
        summary["resumed_from"] = resume_from
    summary["training_progress"] = {
        "epochs_completed": trainer.current_epoch,
        "global_step": trainer.global_step,
        "stopped_early": bool(getattr(trainer, "should_stop", False)),
    }
    summary["reduce_lr_on_plateau"] = plateau_cb.summary if plateau_cb is not None else {"enabled": False}
    if plateau_cb is not None and trainer.optimizers:
        summary["reduce_lr_on_plateau"]["final_lrs"] = [float(g["lr"]) for g in trainer.optimizers[0].param_groups]
    return summary


def evaluate(
    logs_dir,
    accelerator,
    devices,
    precision,
    execution_id,
    deeprock_task,
    model,
    ckpt_dir,
):
    checkpoint_val, checkpoint_train, checkpoint_last = locate_checkpoints(ckpt_dir)
    if checkpoint_last is not None:
        deeprock_task.eval(
            model=model,
            logs_dir=logs_dir,
            execution_id=execution_id,
            ckpt_path=checkpoint_last,
            ckpt_name="last",
            accelerator=accelerator,
            devices=devices,
            precision=precision,
        )
        # Test Best Val Loss
    if checkpoint_val is not None:
        deeprock_task.eval(
            model=model,
            logs_dir=logs_dir,
            execution_id=execution_id,
            ckpt_path=checkpoint_val,
            ckpt_name="best_val",
            accelerator=accelerator,
            devices=devices,
            precision=precision,
        )
        # Test Best Train Loss
    if checkpoint_train is not None:
        deeprock_task.eval(
            model=model,
            logs_dir=logs_dir,
            execution_id=execution_id,
            ckpt_path=checkpoint_train,
            ckpt_name="best_train",
            accelerator=accelerator,
            devices=devices,
            precision=precision,
        )
