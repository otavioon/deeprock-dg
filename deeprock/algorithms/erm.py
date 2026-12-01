from typing import Optional

from deeprock.algorithms.algorithm import Algorithm, merge_domain_batches
from deeprock.datamodules.base import DomainBatch
from deeprock.model import DeepRockModel


class ERM(Algorithm):
    """Empirical Risk Minimization: samples from all training domains are
    pooled and the task loss is minimized. Equivalent to plain
    `DeepRockModel` training (same batches, loss, logs and checkpoints
    monitors)."""

    def __init__(
        self,
        model: DeepRockModel,
        num_domains: int = 1,
    ):
        super().__init__(
            model=model,
            num_domains=num_domains,
            use_unlabeled=False,
        )

    def update(
        self,
        domain_batches: DomainBatch,
        unlabeled_domain_batches: Optional[DomainBatch] = None,
        batch_idx: Optional[int] = None,
    ):
        batch = merge_domain_batches(domain_batches)
        return self.model._single_step(batch, batch_idx or 0, step_name="train")
