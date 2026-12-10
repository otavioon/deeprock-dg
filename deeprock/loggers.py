"""Loggers."""

import csv
import os
from typing import Any, Dict, List, Optional

from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.loggers.csv_logs import ExperimentWriter


class _MergingExperimentWriter(ExperimentWriter):
    """Like Lightning's CSV `ExperimentWriter`, but rows logged at the same
    `step` and `epoch` are merged into one row.

    Lightning logs validation-epoch-end metrics (`val_*`, `test_*`,
    `train_loss`) and train-epoch-end metrics (`train_<metric>`) in separate
    calls, so the default writer produces two rows per epoch. Here they end up
    on the same line. Rows are only merged when they agree on every key they
    share; otherwise a new row is started. The whole file is rewritten on
    each save (training metrics files are small).
    """

    def __init__(self, log_dir: str, keep_rows_before_step: Optional[int] = None) -> None:
        # Resumed training: keep the rows already logged up to the checkpoint
        # (step < its global_step); the base class deletes the old file.
        kept: List[Dict[str, Any]] = []
        path = os.path.join(log_dir, self.NAME_METRICS_FILE)
        if keep_rows_before_step is not None and os.path.isfile(path):
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        step = int(float(row.get("step") or "nan"))
                    except ValueError:
                        continue
                    if step < keep_rows_before_step:
                        kept.append({k: _parse(v) for k, v in row.items() if v not in ("", None)})
        super().__init__(log_dir=log_dir)
        self._rows: List[Dict[str, Any]] = kept
        if kept:
            print(f"Resuming {path}: kept {len(kept)} row(s) logged before step {keep_rows_before_step}")

    @staticmethod
    def _can_merge(last: Dict[str, Any], row: Dict[str, Any]) -> bool:
        if last.get("step") != row.get("step") or last.get("epoch") != row.get("epoch"):
            return False
        return all(last[k] == v for k, v in row.items() if k in last)

    def save(self) -> None:
        if not self.metrics:
            return
        for row in self.metrics:
            if self._rows and self._can_merge(self._rows[-1], row):
                self._rows[-1].update(row)
            else:
                self._rows.append(dict(row))
        self.metrics = []

        self.metrics_keys = sorted(set().union(*self._rows))
        with self._fs.open(self.metrics_file_path, mode="w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.metrics_keys)
            writer.writeheader()
            writer.writerows(self._rows)


def _parse(value: str) -> Any:
    """CSV cell back to int / float when possible (steps, epochs, metrics)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    return int(f) if f.is_integer() and "." not in value and "e" not in value.lower() else f


class MergingCSVLogger(CSVLogger):
    """`CSVLogger` writing one row per (epoch, step): train, validation and
    test-during-validation metrics of the same epoch share a line in
    metrics.csv. Same arguments and file layout as `CSVLogger`, plus
    `keep_rows_before_step`: when resuming training from a checkpoint, the
    rows of the existing metrics.csv with step < that value (the checkpoint's
    global_step) are kept instead of starting a new file."""

    def __init__(self, *args, keep_rows_before_step: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._keep_rows_before_step = keep_rows_before_step

    @property
    def experiment(self) -> _MergingExperimentWriter:
        if self._experiment is not None:
            return self._experiment
        self._fs.makedirs(self.root_dir, exist_ok=True)
        self._experiment = _MergingExperimentWriter(
            log_dir=self.log_dir, keep_rows_before_step=self._keep_rows_before_step
        )
        return self._experiment


class _AppendingExperimentWriter(ExperimentWriter):
    """CSV writer that appends to an existing metrics.csv instead of
    deleting it (resumed training)."""

    def _check_log_dir_exists(self) -> None:
        if os.path.isfile(self.metrics_file_path):
            with open(self.metrics_file_path, newline="") as f:
                self.metrics_keys = sorted(next(csv.reader(f), []))


class AppendingCSVLogger(CSVLogger):
    """`CSVLogger` that keeps (appends to) an existing metrics.csv."""

    @property
    def experiment(self) -> _AppendingExperimentWriter:
        if self._experiment is not None:
            return self._experiment
        self._fs.makedirs(self.root_dir, exist_ok=True)
        self._experiment = _AppendingExperimentWriter(log_dir=self.log_dir)
        return self._experiment
