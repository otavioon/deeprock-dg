"""Loggers."""

import csv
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

    def __init__(self, log_dir: str) -> None:
        super().__init__(log_dir=log_dir)
        self._rows: List[Dict[str, Any]] = []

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


class MergingCSVLogger(CSVLogger):
    """`CSVLogger` writing one row per (epoch, step): train, validation and
    test-during-validation metrics of the same epoch share a line in
    metrics.csv. Same arguments and file layout as `CSVLogger`."""

    @property
    def experiment(self) -> _MergingExperimentWriter:
        if self._experiment is not None:
            return self._experiment
        self._fs.makedirs(self.root_dir, exist_ok=True)
        self._experiment = _MergingExperimentWriter(log_dir=self.log_dir)
        return self._experiment
