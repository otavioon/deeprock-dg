from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from minerva.dg import ERM, DGModel, DomainBatch


class RSC(ERM):
    """
    Representation Self-Challenging (RSC).

    Original idea:
      1. Compute gradients of the correct-class score w.r.t. features.
      2. Drop feature dimensions with high class-discriminative gradients.
      3. Estimate which samples are strongly affected by this feature masking.
      4. Apply the final mask and train with cross-entropy.

    This implementation assumes DGModel exposes:
        model.forward_backbone(x) -> features
        model.head(features) -> logits
    """

    def __init__(
        self,
        model: DGModel,
        input_shape: tuple,
        num_classes: int,
        num_domains: int,
        learning_rate: float = 1e-3,
        loss_fn: Optional[torch.nn.Module] = None,
        optimizer: type = torch.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        lr_scheduler: Optional[type] = None,
        lr_scheduler_kwargs: Optional[Dict[str, Any]] = None,
        rsc_f_drop_factor: float = 1.0 / 3.0,
        rsc_b_drop_factor: float = 1.0 / 3.0,
    ):
        super().__init__(
            model=model,
            input_shape=input_shape,
            num_classes=num_classes,
            num_domains=num_domains,
            learning_rate=learning_rate,
            loss_fn=loss_fn,
            optimizer=optimizer,
            optimizer_kwargs=optimizer_kwargs,
            lr_scheduler=lr_scheduler,
            lr_scheduler_kwargs=lr_scheduler_kwargs,
        )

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

    def update(
        self,
        domain_batches: DomainBatch,
        unlabeled_domain_batches: Optional[DomainBatch] = None,
        batch_idx: Optional[int] = None,
    ):
        device = self.device

        all_x = torch.cat([x for x, _ in domain_batches.values()], dim=0).to(device)
        all_y = torch.cat([y for _, y in domain_batches.values()], dim=0).to(device)

        # Features and original predictions.
        all_f = self.model.forward_backbone(all_x)
        all_p = self.model.head(all_f)

        # One-hot labels for selecting the correct-class score.
        all_o = F.one_hot(all_y, num_classes=self.num_classes).to(
            device=device,
            dtype=all_p.dtype,
        )

        # Eq. (1): gradient of correct-class score w.r.t. representation.
        correct_scores = (all_p * all_o).sum()
        all_g = torch.autograd.grad(
            correct_scores,
            all_f,
            retain_graph=True,
            create_graph=False,
        )[0]

        # Eq. (2): keep features whose gradients are below the per-sample threshold.
        # Shape: [B, 1], then broadcast to feature dimension.
        feature_threshold = torch.quantile(
            all_g.detach(),
            q=self.drop_f_quantile,
            dim=1,
            keepdim=True,
        )
        mask_f = (all_g.detach() < feature_threshold).to(dtype=all_f.dtype)

        # Eq. (3)-(4): mute high-gradient features and recompute logits.
        all_f_muted = all_f * mask_f
        all_p_muted = self.model.head(all_f_muted)

        # Batch-percentage step: measure confidence drop for the true class.
        all_s = F.softmax(all_p, dim=1)
        all_s_muted = F.softmax(all_p_muted, dim=1)

        changes = (all_s * all_o).sum(dim=1) - (all_s_muted * all_o).sum(dim=1)

        batch_threshold = torch.quantile(
            changes.detach(),
            q=self.drop_b_quantile,
        )

        # Samples with small confidence change get mask_b=1, meaning their features
        # are restored. More affected samples keep the feature-level RSC mask.
        mask_b = (changes.detach() < batch_threshold).to(dtype=all_f.dtype).view(-1, 1)

        # Final mask: either keep low-gradient features, or keep all features for
        # low-change examples.
        mask = torch.logical_or(mask_f.bool(), mask_b.bool()).to(dtype=all_f.dtype)

        # Eq. (5): train on challenged representation.
        all_p_muted_again = self.model.head(all_f * mask)
        loss = self.loss_fn(all_p_muted_again, all_y)

        return {
            "loss": loss,
            "rsc_mean_mask": mask.detach().mean(),
            "rsc_mean_change": changes.detach().mean(),
        }
