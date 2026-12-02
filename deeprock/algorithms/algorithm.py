from abc import abstractmethod
from typing import Any, Dict, Optional, Tuple, Union

import lightning as L
import torch

from deeprock.datamodules.base import DomainBatch
from deeprock.model import DeepRockModel


def merge_domain_batches(
    domain_batches: DomainBatch,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Merge a `DomainBatch` ({domain: (x, y, metadata)}) into a single
    `(x, y, metadata)` batch, in the format `DeepRockModel._single_step`
    expects.

    Domains whose loader is exhausted (value `None`) are skipped. With a single
    active domain, its batch is returned as is, so single-domain training sees
    exactly the same batch as the plain (pre-algorithm) pipeline.
    """
    batches = [b for b in domain_batches.values() if b is not None]
    if len(batches) == 0:
        raise ValueError("All domain batches are empty!")
    if len(batches) == 1:
        return batches[0]

    if any("points" in meta for _, _, meta in batches):
        raise ValueError(
            "Patch inference batches (metadata with 'points') cannot be merged across domains."
        )
    x = torch.cat([x for x, _, _ in batches], dim=0)
    y = torch.cat([y for _, y, _ in batches], dim=0)
    # Training metadata (pad/pad_label) is not used by the train step, so
    # it's dropped when several domains are concatenated.
    return x, y, {}


class Algorithm(L.LightningModule):
    """Base class for (domain generalization) training algorithms.

    An algorithm wraps a `DeepRockModel` and only redefines how a training step
    is done (`update`). Validation, testing, epoch-end hooks, metric logging
    and optimizers are delegated to the wrapped model, so evaluation (including
    task-specific protocols such as BSDS for Thebe) is the same for all
    algorithms.
    """

    def __init__(
        self,
        model: DeepRockModel,
        num_domains: int = 1,
        use_unlabeled: bool = False,
    ):
        super().__init__()
        self.model = model
        self.num_domains = num_domains
        self.use_unlabeled = use_unlabeled
        # Lightning only sets the logging context (`_current_fx_name`) on the
        # top-level module the Trainer runs, so `self.log` calls made inside
        # the wrapped model would fail. Route them through this module.
        self.model.log = self.log

    # ------------------------------------------------------------------ #
    # Algorithm API
    # ------------------------------------------------------------------ #
    @abstractmethod
    def update(
        self,
        domain_batches: DomainBatch,
        unlabeled_domain_batches: Optional[DomainBatch] = None,
        batch_idx: Optional[int] = None,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """One training step. Must return the loss to optimize, or a dict
        with a "loss" key plus extra (scalar) values to log."""
        raise NotImplementedError

    def configure_optimizers(self):
        return self.model.configure_optimizers()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict(self, batch: torch.Tensor, batch_idx: Optional[int] = None, **kwargs):
        return self.model(batch)

    @property
    def metrics(self) -> Dict[str, Any]:
        # Tasks (e.g. BinaryTask.eval) replace val/test metrics in-place.
        return self.model.metrics

    # ------------------------------------------------------------------ #
    # Lightning hooks
    # ------------------------------------------------------------------ #
    def training_step(
        self,
        batch: Union[DomainBatch, Tuple[DomainBatch, DomainBatch]],
        batch_idx: int,
    ):
        if self.use_unlabeled:
            labeled_batch, unlabeled_batch = batch
            out = self.update(
                domain_batches=labeled_batch,  # type: ignore
                unlabeled_domain_batches=unlabeled_batch,  # type: ignore
                batch_idx=batch_idx,
            )
        else:
            out = self.update(domain_batches=batch, batch_idx=batch_idx)  # type: ignore

        if not isinstance(out, dict):
            out = {"loss": out}

        # The task loss is already logged by the model as `train_loss`; only
        # algorithm-specific extra values are logged here.
        for k, v in out.items():
            if k != "loss":
                self.log(f"train_step/{k}", v)
        return out

    def validation_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        return self.model.validation_step(batch, batch_idx, dataloader_idx)

    def test_step(self, batch, batch_idx: int):
        return self.model._single_step(batch, batch_idx, step_name="test")

    def on_train_epoch_start(self):
        self.model.on_train_epoch_start()

    def on_train_epoch_end(self):
        self.model.on_train_epoch_end()

    def on_validation_epoch_end(self):
        self.model.on_validation_epoch_end()

    def on_test_epoch_start(self):
        self.model.on_test_epoch_start()

    def on_test_epoch_end(self):
        self.model.on_test_epoch_end()

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        # Backwards compatibility: checkpoints saved before the algorithm API
        # hold the bare DeepRockModel state dict (no "model." prefix).
        state_dict = checkpoint.get("state_dict")
        if state_dict and not any(k.startswith("model.") for k in state_dict):
            checkpoint["state_dict"] = {f"model.{k}": v for k, v in state_dict.items()}

    def load_from_dg_checkpoint(
        self,
        ckpt_path,
        strict: bool = True,
    ):
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        self.on_load_checkpoint(checkpoint)
        self.load_state_dict(checkpoint["state_dict"], strict=strict)
        print(f"Loaded model weights from {ckpt_path!r} with strict={strict}.")
