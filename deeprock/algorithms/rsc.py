from typing import Optional

import torch
import torch.nn.functional as F

from deeprock.algorithms.algorithm import Algorithm, merge_domain_batches
from deeprock.datamodules.base import DomainBatch
from deeprock.model import DeepRockModel


class RSC(Algorithm):
    """
    Representation Self-Challenging (RSC), Huang et al., ECCV 2020, adapted
    to dense prediction (binary / multiclass segmentation and regression).

    Steps (as in the DomainBed implementation):
      1. Compute gradients of the true-class score w.r.t. the features.
      2. Channel-wise feature dropping: per sample, mute the feature channels
         whose (spatially averaged) gradient is in the top
         `rsc_f_drop_factor` fraction.
      3. Batch-wise: only the `rsc_b_drop_factor` fraction of samples whose
         true-class confidence drops the most keep the mask; the other samples
         use all features.
      4. Train with the task loss on the challenged representation.

    Dense adaptation of the "true-class score", averaged per sample over
    valid pixels (label != -1):
      - multiclass: logit (score) / softmax probability (confidence) of the
        true class.
      - binary: signed logit (2y - 1) * logit / sigmoid of it.
      - regression: negative squared error (both score and confidence).
    """

    def __init__(
        self,
        model: DeepRockModel,
        num_domains: int = 1,
        rsc_f_drop_factor: float = 1.0 / 3.0,
        rsc_b_drop_factor: float = 1.0 / 3.0,
        warmup_epochs: int = 0,
    ):
        """
        Parameters
        ----------
        rsc_f_drop_factor : float
            Fraction of feature channels muted (per sample).
        rsc_b_drop_factor : float
            Fraction of the batch (most affected samples) that keeps the mask.
        warmup_epochs : int
            Number of initial epochs trained with plain ERM before RSC starts
            (epochs 0 .. warmup_epochs - 1 are ERM).
        """
        super().__init__(
            model=model,
            num_domains=num_domains,
            use_unlabeled=False,
        )

        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be >= 0.")
        self.warmup_epochs = warmup_epochs

        if not 0.0 <= rsc_f_drop_factor <= 1.0:
            raise ValueError("rsc_f_drop_factor must be in [0, 1].")
        if not 0.0 <= rsc_b_drop_factor <= 1.0:
            raise ValueError("rsc_b_drop_factor must be in [0, 1].")

        self.rsc_f_drop_factor = rsc_f_drop_factor
        self.rsc_b_drop_factor = rsc_b_drop_factor

        # Same convention as the original implementation:
        # drop_f = percentile threshold used to keep low-gradient features.
        self.drop_f_quantile = 1.0 - rsc_f_drop_factor
        self.drop_b_quantile = 1.0 - rsc_b_drop_factor

    @staticmethod
    def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Per-sample mean of `values` over `valid` positions -> [B]."""
        valid = valid.to(values.dtype)
        num = (values * valid).flatten(1).sum(1)
        den = valid.flatten(1).sum(1).clamp(min=1.0)
        return num / den

    def _true_class_score(
        self, y_hat: torch.Tensor, y: torch.Tensor, probability: bool
    ) -> torch.Tensor:
        """Per-sample score of the true class -> [B].

        `probability=False` returns the logit-based score (used for the
        gradient), `probability=True` the confidence (used for the
        batch-wise step).
        """
        task_type = self.model.task_type
        if task_type == "multiclass":
            y = y.squeeze(1) if y.ndim == y_hat.ndim else y  # [B, H, W]
            valid = y != -1
            target = y.clamp(min=0).long().unsqueeze(1)
            values = F.softmax(y_hat, dim=1) if probability else y_hat
            values = values.gather(1, target).squeeze(1)
        elif task_type == "binary":
            valid = y != -1
            signed_logit = (2.0 * y.to(y_hat.dtype) - 1.0) * y_hat
            values = torch.sigmoid(signed_logit) if probability else signed_logit
        elif task_type == "regression":
            valid = torch.ones_like(y, dtype=torch.bool)
            values = -((y_hat - y.to(y_hat.dtype)) ** 2)
        else:
            raise ValueError(f"RSC does not support task type {task_type!r}")
        return self._masked_mean(values, valid)

    def update(
        self,
        domain_batches: DomainBatch,
        unlabeled_domain_batches: Optional[DomainBatch] = None,
        batch_idx: Optional[int] = None,
    ):
        batch = merge_domain_batches(domain_batches)

        # Warmup: behave exactly like ERM.
        if self.current_epoch < self.warmup_epochs:
            loss = self.model._single_step(batch, batch_idx or 0, step_name="train")
            return {"loss": loss, "rsc_active": torch.zeros((), device=loss.device)}

        x, y, _ = batch
        y = self.model._prepare_target(y)
        dims = x.shape[-2:]

        # Features and original predictions.
        all_f = self.model.forward_features(x)
        if not all_f.requires_grad:
            # Frozen backbone: features are constants, but we still need
            # their gradients to build the mask.
            all_f = all_f.detach().requires_grad_(True)
        all_p = self.model.forward_head(all_f, dims)

        # Eq. (1): gradient of the true-class score w.r.t. the representation.
        score = self._true_class_score(all_p, y, probability=False)
        all_g = torch.autograd.grad(score.sum(), all_f, retain_graph=True)[0]

        # Eq. (2): channel-wise mask, keeping channels whose gradient is below
        # the per-sample quantile. Features are [B, C, ...]; gradients are
        # averaged over the remaining (spatial/token) dimensions.
        g_channel = all_g.detach().float()
        if g_channel.ndim > 2:
            g_channel = g_channel.flatten(2).mean(dim=-1)  # [B, C]
        feature_threshold = torch.quantile(
            g_channel, q=self.drop_f_quantile, dim=1, keepdim=True
        )
        broadcast_shape = (*g_channel.shape, *([1] * (all_f.ndim - 2)))
        mask_f = (g_channel < feature_threshold).view(broadcast_shape)

        # Eq. (3)-(4): mute high-gradient features, measure confidence drop.
        with torch.no_grad():
            all_p_muted = self.model.forward_head(all_f * mask_f.to(all_f.dtype), dims)
            changes = self._true_class_score(
                all_p.detach(), y, probability=True
            ) - self._true_class_score(all_p_muted, y, probability=True)

        batch_threshold = torch.quantile(changes.float(), q=self.drop_b_quantile)

        # Samples with small confidence change get mask_b=1 (all features
        # restored). The most affected samples keep the feature-level mask.
        mask_b = (changes < batch_threshold).view(-1, *([1] * (all_f.ndim - 1)))
        mask = torch.logical_or(mask_f, mask_b).to(dtype=all_f.dtype)

        # Eq. (5): train on the challenged representation.
        y_hat = self.model.forward_head(all_f * mask, dims)
        loss = self.model._loss_func(y_hat, y)
        # Same train logging as ERM (train_loss, running loss, train metrics).
        self.model._log_step(loss, y_hat, y, step_name="train")

        return {
            "loss": loss,
            "rsc_active": torch.ones((), device=loss.device),
            "rsc_mean_mask": mask.detach().mean(),
            "rsc_mean_change": changes.detach().mean(),
        }
