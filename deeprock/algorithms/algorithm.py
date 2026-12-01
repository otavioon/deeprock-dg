from abc import abstractmethod
from collections import OrderedDict
from typing import Optional, Tuple, Union

from deeprock.model import DeepRockModel
from deeprock.datamodules.base import DomainBatch
import lightning as L
import torch



class Algorithm(L.LightningModule):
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

    @abstractmethod
    def update(
        self,
        domain_batches: DomainBatch,
        unlabeled_domain_batches: Optional[DomainBatch] = None,
        batch_idx: Optional[int] = None,
    ):
        raise NotImplementedError

    @abstractmethod
    def configure_optimizers(self):
        raise NotImplementedError

    def predict(self, batch: torch.Tensor, batch_idx: Optional[int] = None, **kwargs):
        return self.model(batch)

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

        if isinstance(out, dict):
            # add train_step/ prefix to all logged metrics
            for k, v in out.items():
                self.log(f"train_step/{k}", v)
            return out
        else:
            self.log("train_step/loss", out)
            return {"loss": out}

    def validation_step(
        self,
        batch: Union[DomainBatch, Tuple[DomainBatch, DomainBatch]],
        batch_idx: int,
    ):
        pass

    def test_step(
        self,
        batch: Union[DomainBatch, Tuple[DomainBatch, DomainBatch]],
        batch_idx: int,
    ):
        pass

    def load_from_dg_checkpoint(
        self,
        ckpt_path,
        strict: bool = True,
    ):
        state_dict = torch.load(ckpt_path, map_location="cpu")["state_dict"]
        self.load_state_dict(state_dict, strict=strict)
        print(f"Loaded model weights from {ckpt_path!r} with strict={strict}.")
