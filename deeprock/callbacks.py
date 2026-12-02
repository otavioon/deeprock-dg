"""Training callbacks."""

import time
from pathlib import Path
from typing import Any, Dict, Optional

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger

_MB = 1024**2


class DeviceStatsCSVMonitor(Callback):
    """Log device (GPU/CPU) stats to a separate CSV, like Lightning's
    `DeviceStatsMonitor`.

    Lightning's `DeviceStatsMonitor` logs to every Trainer logger, which would add
    dozens of columns to `train/metrics.csv`. This callback writes its own
    `<save_dir>/<name>/<version>/metrics.csv` (by default
    `<run>/device_stats/metrics.csv`) instead, every `every_n_steps` training
    steps (and on the first batch of each epoch) and every `every_n_steps`
    validation batches of each validation run, on the main process only.

    Columns: `stage` (train/val), `epoch`, `global_step`, `batch_idx`,
    `elapsed_s`, and:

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
        cpu_stats: Optional[bool] = None,
        all_stats: bool = False,
    ):
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be >= 1")
        self.save_dir = save_dir
        self.name = name
        self.version = version
        self.every_n_steps = every_n_steps
        self.cpu_stats = cpu_stats
        self.all_stats = all_stats
        self._logger: Optional[CSVLogger] = None
        self._row = 0
        self._start = time.time()

    # ------------------------------------------------------------------ #
    def setup(self, trainer: "L.Trainer", pl_module: "L.LightningModule", stage: str) -> None:
        if stage == "fit" and trainer.is_global_zero and self._logger is None:
            self._logger = CSVLogger(
                save_dir=self.save_dir, name=self.name, version=self.version
            )
            self._start = time.time()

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
        row = {
            "stage": stage,
            "epoch": trainer.current_epoch,
            "global_step": trainer.global_step,
            "batch_idx": batch_idx,
            "elapsed_s": round(time.time() - self._start, 3),
            **self._stats(trainer),
        }
        self._logger.log_metrics(row, step=self._row)
        self._row += 1

    # ------------------------------------------------------------------ #
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        # global_step was already incremented for this batch
        if trainer.global_step % self.every_n_steps == 0 or batch_idx == 0:
            self._log(trainer, "train", batch_idx)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0) -> None:
        if trainer.sanity_checking:
            return
        if batch_idx % self.every_n_steps == 0:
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
