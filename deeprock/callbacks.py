"""Training callbacks."""

import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import lightning as L
import torch
from lightning.pytorch.callbacks import BatchSizeFinder, Callback
from lightning.pytorch.loggers import CSVLogger
from deeprock.loggers import AppendingCSVLogger

_MB = 1024**2


class DeviceStatsCSVMonitor(Callback):
    """Log device (GPU/CPU) stats to a separate CSV, like Lightning's
    `DeviceStatsMonitor`.

    Lightning's `DeviceStatsMonitor` logs to every Trainer logger, which would add
    dozens of columns to `train/metrics.csv`. This callback writes its own
    `<save_dir>/<name>/<version>/metrics.csv` (by default
    `<run>/device_stats/metrics.csv`) instead, every `every_n_steps` training
    steps (and on the first batch of each epoch) and every `every_n_steps`
    validation batches of each validation run, on the main process only. When
    no row was written in the last `max_interval_s` seconds, the next batch
    (train or val) is logged too, so slow runs still get regular samples.

    Columns: `stage` (train/val), `epoch`, `global_step`, `batch_idx`,
    `timestamp` (local wall-clock time, ISO 8601), `elapsed_s`, and:

    - CUDA: `allocated_mb`, `max_allocated_mb`, `reserved_mb`,
      `max_reserved_mb`, `total_mb` and, when NVML (pynvml) is available,
      `gpu_util_pct`, `gpu_mem_util_pct`, `temperature_c`, `power_w`.
    - CPU (`cpu_stats=True`, or when training on CPU; needs psutil):
      `cpu_percent`, `cpu_vm_percent`, `cpu_swap_percent`.
    - `all_stats=True`: every key of
      `trainer.accelerator.get_device_stats(device)` (for CUDA,
      `torch.cuda.memory_stats`), prefixed with `device.`.
    """

    def __init__(
        self,
        save_dir: Path,
        name: str,
        version: str = "device_stats",
        every_n_steps: int = 50,
        max_interval_s: Optional[float] = 30.0,
        cpu_stats: Optional[bool] = None,
        all_stats: bool = False,
        append: bool = False,
    ):
        """append: keep the rows of an existing metrics.csv (resumed training)."""
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be >= 1")
        if max_interval_s is not None and max_interval_s <= 0:
            raise ValueError("max_interval_s must be > 0 (or None to disable)")
        self.save_dir = save_dir
        self.name = name
        self.version = version
        self.every_n_steps = every_n_steps
        self.append = append
        self.max_interval_s = max_interval_s
        self.cpu_stats = cpu_stats
        self.all_stats = all_stats
        self._logger: Optional[CSVLogger] = None
        self._row = 0
        self._start = time.time()
        self._last_log = self._start

    # ------------------------------------------------------------------ #
    def setup(self, trainer: "L.Trainer", pl_module: "L.LightningModule", stage: str) -> None:
        if stage == "fit" and trainer.is_global_zero and self._logger is None:
            # resumed training: keep the rows of the previous attempt
            logger_cls = AppendingCSVLogger if self.append else CSVLogger
            self._logger = logger_cls(
                save_dir=self.save_dir, name=self.name, version=self.version
            )
            self._start = time.time()
            self._last_log = self._start

    def _stats(self, trainer: "L.Trainer") -> Dict[str, float]:
        device = trainer.strategy.root_device
        stats: Dict[str, float] = {}

        if device.type == "cuda":
            stats.update(
                allocated_mb=torch.cuda.memory_allocated(device) / _MB,
                max_allocated_mb=torch.cuda.max_memory_allocated(device) / _MB,
                reserved_mb=torch.cuda.memory_reserved(device) / _MB,
                max_reserved_mb=torch.cuda.max_memory_reserved(device) / _MB,
                total_mb=torch.cuda.get_device_properties(device).total_memory / _MB,
            )
            for key, fn in (
                ("gpu_util_pct", getattr(torch.cuda, "utilization", None)),
                ("gpu_mem_util_pct", getattr(torch.cuda, "memory_usage", None)),
                ("temperature_c", getattr(torch.cuda, "temperature", None)),
                ("power_w", getattr(torch.cuda, "power_draw", None)),
            ):
                if fn is None:
                    continue
                try:  # needs pynvml; skip silently when unavailable
                    value = fn(device)
                    stats[key] = value / 1000 if key == "power_w" else value  # mW -> W
                except Exception:
                    pass

        if self.cpu_stats or (self.cpu_stats is None and device.type == "cpu"):
            try:
                from lightning.pytorch.accelerators.cpu import get_cpu_stats

                stats.update(get_cpu_stats())
            except Exception:
                pass

        if self.all_stats:
            try:
                for k, v in trainer.accelerator.get_device_stats(device).items():
                    if isinstance(v, (int, float)):
                        stats[f"device.{k}"] = v
            except Exception:
                pass
        return stats

    def _log(self, trainer: "L.Trainer", stage: str, batch_idx: int) -> None:
        if self._logger is None:
            return
        now = time.time()
        row = {
            "stage": stage,
            "epoch": trainer.current_epoch,
            "global_step": trainer.global_step,
            "batch_idx": batch_idx,
            "timestamp": datetime.fromtimestamp(now).isoformat(timespec="milliseconds"),
            "elapsed_s": round(now - self._start, 3),
            **self._stats(trainer),
        }
        self._logger.log_metrics(row, step=self._row)
        self._row += 1
        self._last_log = now

    def _interval_elapsed(self) -> bool:
        """True when no row was written in the last `max_interval_s` seconds."""
        return self.max_interval_s is not None and time.time() - self._last_log >= self.max_interval_s

    # ------------------------------------------------------------------ #
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        # global_step was already incremented for this batch
        if trainer.global_step % self.every_n_steps == 0 or batch_idx == 0 or self._interval_elapsed():
            self._log(trainer, "train", batch_idx)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        if trainer.sanity_checking:
            return
        if batch_idx % self.every_n_steps == 0 or self._interval_elapsed():
            self._log(trainer, "val", batch_idx)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if self._logger is not None:
            self._logger.save()

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        if self._logger is not None:
            self._logger.save()

    def teardown(self, trainer, pl_module, stage: str) -> None:
        if stage == "fit" and self._logger is not None:
            self._logger.finalize("success")
            self._logger = None


def _banner(text: str) -> None:
    line = "=" * max(60, len(text) + 4)
    print(f"\n{line}\n  {text}\n{line}", flush=True)


class LoggedBatchSizeFinder(BatchSizeFinder):
    """Lightning's `BatchSizeFinder` (largest training batch size that fits in
    memory), with:

    - the search starting from the configured batch size (`init_val`, by
      default the datamodule's `batch_size`) instead of Lightning's 2;
    - a cap: never above `max_batch_size` (if given), nor above the training
      set size (Lightning stops at the dataset size but may keep a larger value,
      which with `drop_last` would leave no training batch);
    - an evaluation check: Lightning's trials only run training steps, but
      during `fit` the validation pass (and the test pass when the test set is
      evaluated during validation) also runs at these batch sizes. After the
      search, `eval_steps` batches of every validation dataloader are run
      (eval mode, no gradients, the real `validation_step` with logging muted);
      on out-of-memory the batch size is halved until they fit;
    - banners on screen before and after the search;
    - train metrics / running train loss reset afterwards (the trial steps run
      the real training step; Lightning restores the weights but not these);
    - `result`: dict with the initial, tried and final batch sizes (saved to
      run_info.yaml by `benchmark()`).

    The search runs at the start of `fit`, once. During the trials Lightning
    disables the loggers and the other callbacks, and restores the model and
    optimizer state afterwards. Not supported with multiple devices (DDP).
    """

    def __init__(
        self,
        mode: str = "power",
        steps_per_trial: int = 3,
        init_val: Optional[int] = None,
        max_trials: int = 25,
        max_batch_size: Optional[int] = None,
        batch_arg_name: str = "batch_size",
        eval_check: bool = True,
        eval_steps: int = 2,
    ) -> None:
        super().__init__(
            mode=mode,
            steps_per_trial=steps_per_trial,
            init_val=init_val or 2,
            max_trials=max_trials,
            batch_arg_name=batch_arg_name,
        )
        self._init_from_datamodule = init_val is None
        self.max_batch_size = max_batch_size
        self.eval_check = eval_check
        self.eval_steps = eval_steps
        self.result: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    def _run_eval_passes(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> Dict[str, Any]:
        """Run `eval_steps` batches of each validation dataloader used during
        fit (val, and test when evaluated during validation). Raises on
        out-of-memory. Returns the batch size of each loader."""
        loaders = trainer.datamodule.val_dataloader()
        if not isinstance(loaders, (list, tuple)):
            loaders = [loaders]
        names = ["val", "test"] + [f"val_{i}" for i in range(2, len(loaders))]
        model = getattr(pl_module, "model", pl_module)
        saved_log = model.__dict__.get("log")
        was_training = pl_module.training
        checked = {}
        try:
            model.log = lambda *args, **kwargs: None      # no logging outside the loops
            pl_module.eval()
            with torch.no_grad():
                for idx, loader in enumerate(loaders):
                    try:
                        for i, batch in enumerate(loader):
                            if i >= self.eval_steps:
                                break
                            batch = trainer.strategy.batch_to_device(batch)
                            pl_module.validation_step(batch, i, idx)
                    except RuntimeError as e:
                        e.deeprock_loader = (names[idx], loader.batch_size)
                        raise
                    checked[names[idx]] = loader.batch_size
        finally:
            if saved_log is not None:
                model.log = saved_log
            else:
                model.__dict__.pop("log", None)
            pl_module.train(was_training)
        return checked

    def _check_eval(self, trainer: "L.Trainer", pl_module: "L.LightningModule", batch_size: int):
        """Largest batch size <= `batch_size` whose evaluation passes fit."""
        from lightning.pytorch.utilities.memory import garbage_collection_cuda, is_oom_error

        datamodule = trainer.datamodule
        tried = []
        while True:
            setattr(datamodule, self._batch_arg_name, batch_size)
            try:
                garbage_collection_cuda()
                checked = self._run_eval_passes(trainer, pl_module)
                tried.append({"batch_size": batch_size, "ok": True})
                return batch_size, {"eval_steps": self.eval_steps, "tried": tried, "loader_batch_sizes": checked}
            except RuntimeError as e:
                if not is_oom_error(e):
                    raise
                garbage_collection_cuda()
                loader_name, loader_bs = getattr(e, "deeprock_loader", ("val", batch_size))
                tried.append({"batch_size": batch_size, "ok": False, "failed_loader": loader_name})
                if loader_bs != batch_size:
                    # e.g. the test pass during validation, which uses eval_batch_size:
                    # a smaller training batch size does not help
                    raise RuntimeError(
                        f"Batch size finder: the '{loader_name}' pass (batch size {loader_bs}, not set by the "
                        f"batch size finder) does not fit in memory; reduce eval_batch_size"
                    ) from e
                if batch_size <= 1:
                    raise RuntimeError("Batch size finder: the evaluation passes do not fit even with batch size 1") from e
                print(f"Batch size {batch_size} failed in the evaluation passes, trying batch size {batch_size // 2}", flush=True)
                batch_size //= 2

    def scale_batch_size(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        datamodule = trainer.datamodule
        initial = getattr(datamodule, self._batch_arg_name, None)
        if self._init_from_datamodule and initial:
            self._init_val = int(initial)
        history = getattr(datamodule, "batch_size_history", None)
        start = len(history) if history is not None else 0
        _banner(
            f"Batch size finder: searching (mode={self._mode}, start={self._init_val}, "
            f"steps per trial={self._steps_per_trial}, max trials={self._max_trials}"
            + (f", max batch size={self.max_batch_size}" if self.max_batch_size else "")
            + f"; configured batch size={initial})"
        )
        t0 = time.time()
        # The training trials must not enter validation: Lightning runs it only
        # when a trial happens to reach the end of an epoch, and an
        # out-of-memory there breaks its state restore (KeyError
        # 'limit_eval_batches'). The validation/test passes are checked
        # explicitly below instead.
        epoch_loop = trainer.fit_loop.epoch_loop
        patched = hasattr(epoch_loop, "_should_check_val_fx")
        if patched:
            epoch_loop._should_check_val_fx = lambda *args, **kwargs: False
        try:
            super().scale_batch_size(trainer, pl_module)
        finally:
            if patched:
                del epoch_loop._should_check_val_fx   # back to the class method
        found = int(self.optimal_batch_size)

        # Caps: user limit and training set size
        used, capped_by = found, None
        n_train = None
        try:
            n_train = len(datamodule.train_dataset)
        except Exception:
            pass
        if self.max_batch_size and used > self.max_batch_size:
            used, capped_by = int(self.max_batch_size), "max_batch_size"
        if n_train and used > n_train:
            used, capped_by = int(n_train), "train_dataset_size"

        eval_result = None
        if self.eval_check:
            _banner(f"Batch size finder: checking the validation/test passes at batch size {used}")
            checked_size, eval_result = self._check_eval(trainer, pl_module, used)
            if checked_size != used:
                used, capped_by = checked_size, "eval_passes"
        if used != found or getattr(datamodule, self._batch_arg_name) != used:
            setattr(datamodule, self._batch_arg_name, used)
            try:  # reload the dataloaders with the capped batch size
                from lightning.pytorch.tuner.batch_size_scaling import _reset_dataloaders

                _reset_dataloaders(trainer)
            except Exception:
                trainer.fit_loop._combined_loader = None
                trainer.fit_loop.setup_data()
        self.optimal_batch_size = used

        # The trial steps updated the train metrics and running train loss
        model = getattr(pl_module, "model", pl_module)
        for metrics in (getattr(model, "metrics", None) or {}).values():
            for metric in (metrics or {}).values():
                metric.reset()
        if hasattr(model, "running_train_loss"):
            model.running_train_loss.reset()

        tried = []
        if history is not None:
            for size in history[start:]:
                if not tried or tried[-1] != size:
                    tried.append(int(size))
        self.result = {
            "enabled": True,
            "mode": self._mode,
            "steps_per_trial": self._steps_per_trial,
            "max_trials": self._max_trials,
            "max_batch_size": self.max_batch_size,
            "configured_batch_size": initial,
            "start_batch_size": self._init_val,
            "tried_batch_sizes": tried,
            "found_batch_size": found,
            "used_batch_size": used,
            "capped_by": capped_by,
            "eval_check": eval_result if self.eval_check else {"enabled": False},
            "train_dataset_size": n_train,
            "search_seconds": round(time.time() - t0, 1),
        }
        _banner(
            f"Batch size finder: using batch size {used} (configured {initial}, found {found}"
            + (f", capped by {capped_by}" if capped_by else "")
            + f"; tried {tried}; {self.result['search_seconds']}s)"
        )


class ReduceLROnPlateauCallback(Callback):
    """`torch.optim.lr_scheduler.ReduceLROnPlateau` stepped once after every
    validation, on `monitor` (default `val_loss`).

    Patience therefore counts validations: every epoch when training with
    `epochs`, every `val_check_interval` steps with `max_steps` (Lightning's
    own plateau scheduling ties "step" schedulers to the batch index within an
    epoch, which never triggers when epochs are shorter than the validation
    interval, e.g. few-shot subsets).

    The learning rates used in each epoch are logged by the model
    (`lr/backbone`, `lr/head`); `history` records every reduction.
    """

    def __init__(
        self,
        monitor: str = "val_loss",
        mode: str = "min",
        factor: float = 0.5,
        patience: int = 5,
        threshold: float = 1e-4,
        threshold_mode: str = "rel",
        cooldown: int = 0,
        min_lr: float = 1e-7,
        eps: float = 1e-8,
    ) -> None:
        self.monitor = monitor
        self.kwargs = dict(
            mode=mode, factor=factor, patience=patience, threshold=threshold,
            threshold_mode=threshold_mode, cooldown=cooldown, min_lr=min_lr, eps=eps,
        )
        self.scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None
        self.history: list = []

    def on_train_start(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        # Created here (after a possible batch size search, which restores the
        # optimizer state) on the first optimizer.
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(trainer.optimizers[0], **self.kwargs)
        pending = getattr(self, "_pending_state", None)
        if pending:  # resuming from a full checkpoint
            self.scheduler.load_state_dict(pending)
            self._pending_state = None
        else:
            self.history = []

    @staticmethod
    def _lrs(trainer: "L.Trainer"):
        return [float(g["lr"]) for g in trainer.optimizers[0].param_groups]

    def on_validation_end(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        if self.scheduler is None or trainer.sanity_checking:
            return
        value = trainer.callback_metrics.get(self.monitor)
        if value is None:
            return
        before = self._lrs(trainer)
        self.scheduler.step(float(value))
        after = self._lrs(trainer)
        if after != before:
            self.history.append(
                {"epoch": trainer.current_epoch, "global_step": trainer.global_step,
                 self.monitor: float(value), "lr_before": before, "lr_after": after}
            )
            print(f"ReduceLROnPlateau: {self.monitor} did not improve; learning rates {before} -> {after}", flush=True)

    def state_dict(self) -> Dict[str, Any]:
        return {"scheduler": self.scheduler.state_dict() if self.scheduler else None, "history": self.history}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.history = state_dict.get("history", [])
        self._pending_state = state_dict.get("scheduler")

    @property
    def summary(self) -> Dict[str, Any]:
        return {"enabled": True, "monitor": self.monitor, **self.kwargs, "reductions": self.history}


class RunInfoUpdater(Callback):
    """When training actually starts (after a possible batch size search), add
    the resolved values to run_info.yaml and print them:

    - `datamodule`: recomputed with the batch size actually used (batches per
      epoch, ...);
    - `loop`: train/val batches, total training steps, validation schedule;
    - `batch_size_finder`: the search result (when enabled).
    """

    def __init__(self, path, batch_size_finder: Optional["LoggedBatchSizeFinder"] = None):
        self.path = Path(path)
        self.batch_size_finder = batch_size_finder

    def on_train_start(self, trainer: "L.Trainer", pl_module: "L.LightningModule") -> None:
        if not trainer.is_global_zero:
            return
        from deeprock.metadata import datamodule_info, loop_info, update_run_info

        dm = trainer.datamodule
        loop = loop_info(trainer)
        updates: Dict[str, Any] = {"datamodule": datamodule_info(dm), "loop": loop}
        if self.batch_size_finder is not None and self.batch_size_finder.result:
            updates["batch_size_finder"] = self.batch_size_finder.result
        update_run_info(self.path, updates)

        val = loop.get("val_batches")
        val_text = (
            " + ".join(str(v) for v in val) + (" (val + test)" if isinstance(val, list) and len(val) > 1 else "")
            if isinstance(val, list) else str(val)
        )
        schedule = (
            f"every {loop['validation_every_n_epochs']} epoch(s)" if loop.get("validation_every_n_epochs")
            else f"every {loop.get('validation_every_n_steps')} steps"
        )
        _banner(
            f"Training: batch size {getattr(dm, 'batch_size', '?')} | "
            f"{loop.get('train_batches_per_epoch')} train batches/epoch | {val_text} val batches | "
            f"{loop.get('total_training_steps')} steps (~{loop.get('epochs_planned')} epochs) | "
            f"validation {schedule} ({loop.get('validations_planned')} planned)"
        )
