from typing import Any, Dict, Optional
from deeprock.algorithms import Algorithm, DomainBatch
from deeprock.model import DeepRockModel
from tasks.channel_identification.cigChannel.examples.utils import loss
import torch


class ERM(Algorithm):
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
        print(
            f"[batch={batch_idx:03d}] Domain batches received in update: {list(domain_batches.keys())} Length of each batch: {[len(x) for x, _ in domain_batches.values()]}"
        )
        all_x = torch.cat([x for x, _ in domain_batches.values()], dim=0).to(
            self.device
        )
        all_y = torch.cat([y for _, y in domain_batches.values()], dim=0).to(
            self.device
        )

        batch = (all_x, all_y)

        task_loss = self.model._single_step(
            batch=batch, batch_idx=batch_idx or 0, step_name="train"
        )
        return {"loss": task_loss}


    def validation_step(self, batch: torch.Tensor, batch_idx: int):
        return self.model._single_step(batch, batch_idx, step_name="val")

    def test_step(self, batch: torch.Tensor, batch_idx: int):
        return self.model._single_step(batch, batch_idx, step_name="test")

    def on_train_epoch_end(self):
        self.model._epoch_metrics("train")
        self.model.running_train_loss.reset()

    def on_validation_epoch_end(self):
        self.model._epoch_metrics("val")
        current_avg_loss = self.model.running_train_loss.compute()
        self.model.log("train_loss", current_avg_loss)

    def on_test_epoch_end(self):
        self.model._epoch_metrics("test")

    def configure_optimizers(self):
        return self.model.configure_optimizers()
