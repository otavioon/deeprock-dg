"""ERM++ (Teterwak et al., 2023), adapted from minerva-domainbed (HAROOD port)
to the DeepRock algorithm API (`deeprock.algorithms.Algorithm`)."""

import contextlib
import copy
from typing import Any, Dict, Optional, Sequence, Union

import torch
from torch import nn

from deeprock.algorithms.algorithm import Algorithm, merge_domain_batches
from deeprock.datamodules.base import DomainBatch
from deeprock.model import DeepRockModel

Steps = Union[int, float]


class LARS(torch.optim.Optimizer):
    """Layer-wise Adaptive Rate Scaling (You et al., 2017) with momentum.

    For weights (``ndim > 1``) the update ``grad + weight_decay * p`` is scaled
    by ``trust_coefficient * ||p|| / ||update||``; biases and norm parameters
    use the plain gradient. Supports per-group learning rates.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.9,
        trust_coefficient: float = 0.001,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            trust_coefficient=trust_coefficient,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                dp = p.grad

                if p.ndim > 1:
                    dp = dp.add(p, alpha=group["weight_decay"])
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)

                    q = torch.where(
                        param_norm > 0.0,
                        torch.where(
                            update_norm > 0.0,
                            group["trust_coefficient"] * param_norm / update_norm,
                            torch.ones_like(param_norm),
                        ),
                        torch.ones_like(param_norm),
                    )
                    dp = dp.mul(q)

                state = self.state[p]
                if "mu" not in state:
                    state["mu"] = torch.zeros_like(p)

                mu = state["mu"]
                mu.mul_(group["momentum"]).add_(dp)
                p.add_(mu, alpha=-group["lr"])

        return loss


def resolve_steps(value: Steps, total_steps: int, name: str) -> int:
    """`int` -> that many steps; `float` in [0, 1] -> that fraction of
    `total_steps` (rounded)."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int (steps) or a float in [0, 1] (fraction of training steps)")
    if isinstance(value, float):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name}={value}: a float is a fraction of the training steps and must be in [0, 1]")
        return int(round(value * total_steps))
    if int(value) < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return int(value)


class ERMPlusPlus(Algorithm):
    """ERM++: ERM with head warm-up, a simple moving average (SMA) of the
    weights and, optionally, the LARS optimizer.

    1. Head warm-up: during the first `head_steps` training steps only the
       head (the prediction head / decoder, e.g. ASPP for DeepLab or PUP for
       the ViTs, plus the adapter if it has parameters) is optimized; the
       whole model afterwards (backbone included, unless frozen).
    2. SMA: `sma` holds a copy of the backbone and prediction head. Until
       `sma_start_iter` it follows the online weights; from then on it is the
       running average of the weights after every step (floating point
       parameters and buffers; integer buffers are copied).
    3. With `use_sma_for_prediction` (default), validation, test (including
       the final evaluation of the checkpoints) and `predict` use the SMA
       weights: they are swapped into the model for the duration of the loop,
       so evaluation, metrics and checkpoint selection (val_loss) are the same
       code as ERM. Checkpoints store both (`model.*` online, `sma.*` average).

    `head_steps` and `sma_start_iter` are a number of steps (int) or a fraction
    of the total training steps (float in [0, 1], resolved when training
    starts, after a possible batch size search).

    Learning rates are the model's (backbone, head). The optimizer is LARS
    with `use_lars`, else the model's optimizer (benchmark's `optimizer`,
    Adam by default), created with `weight_decay` and `optimizer_kwargs`
    (`head_optimizer_kwargs` for the warm-up optimizer, default: the same).
    Uses manual optimization (two optimizers); ReduceLROnPlateau (if enabled)
    only acts on the full-model optimizer.
    """

    def __init__(
        self,
        model: DeepRockModel,
        num_domains: int = 1,
        weight_decay: float = 0.0,
        head_steps: Steps = 0,
        sma_start_iter: Steps = 0.05,
        use_sma_for_prediction: bool = True,
        use_lars: bool = False,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        head_optimizer_kwargs: Optional[Dict[str, Any]] = None,
        head_module_names: Sequence[str] = ("prediction_head", "adapter"),
    ):
        super().__init__(
            model=model,
            num_domains=num_domains,
            use_unlabeled=False,
        )
        # validate now (fractions are resolved at on_train_start)
        resolve_steps(head_steps, 0, "head_steps")
        resolve_steps(sma_start_iter, 0, "sma_start_iter")
        self.weight_decay = weight_decay
        self.head_steps = head_steps
        self.sma_start_iter = sma_start_iter
        self.use_sma_for_prediction = use_sma_for_prediction
        self.use_lars = use_lars
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        self.head_optimizer_kwargs = dict(
            self.optimizer_kwargs if head_optimizer_kwargs is None else head_optimizer_kwargs
        )
        self.head_module_names = tuple(head_module_names)
        self._head_params()  # fail early if there is no head

        # Averaged copy of the trainable parts of the model
        self.sma = nn.ModuleDict(
            {
                "backbone": copy.deepcopy(model.backbone),
                "prediction_head": copy.deepcopy(model.prediction_head),
            }
        )
        for p in self.sma.parameters():
            p.requires_grad_(False)

        # Saved in checkpoints
        self.register_buffer("global_iter", torch.zeros((), dtype=torch.long))
        self.register_buffer("sma_count", torch.zeros((), dtype=torch.long))
        # Step counts, resolved from the trainer's total steps (_resolve_steps)
        self.head_steps_resolved: Optional[int] = None
        self.sma_start_iter_resolved: Optional[int] = None
        self._swapped = False

        # Two optimizers selected per step
        self.automatic_optimization = False

    # ------------------------------------------------------------------ #
    # Parameters / optimizers
    # ------------------------------------------------------------------ #
    def _head_modules(self) -> Dict[str, nn.Module]:
        """Head modules of the model: `head_module_names` entries that are
        modules (the adapter is usually a plain function and is skipped)."""
        modules = {}
        for name in self.head_module_names:
            module = getattr(self.model, name, None)
            if isinstance(module, nn.Module):
                modules[name] = module
        return modules

    def _head_params(self):
        params = [p for m in self._head_modules().values() for p in m.parameters()]
        if not params:
            raise ValueError(
                f"No head parameters found in {self.head_module_names} "
                f"(model modules: {[n for n, _ in self.model.named_children()]})"
            )
        return params

    def _optimizer_cls(self):
        return LARS if self.use_lars else self.model.optimizer

    def configure_optimizers(self):
        self.model._set_trainable_params()
        lr_backbone, lr_head = self.model.learning_rate
        head_params = self._head_params()
        head_ids = {id(p) for p in head_params}
        other_params = [p for p in self.model.parameters() if id(p) not in head_ids]
        optimizer_cls = self._optimizer_cls()

        full_optimizer = optimizer_cls(
            [
                # same groups as DeepRockModel.configure_optimizers (lr/backbone, lr/head)
                {"params": other_params, "lr": lr_backbone},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=self.weight_decay,
            **self.optimizer_kwargs,
        )
        head_optimizer = optimizer_cls(
            [{"params": head_params, "lr": lr_head}],
            weight_decay=self.weight_decay,
            **self.head_optimizer_kwargs,
        )
        return [full_optimizer, head_optimizer]

    # ------------------------------------------------------------------ #
    # SMA
    # ------------------------------------------------------------------ #
    def _weight_pairs(self):
        """(online tensor, SMA tensor) for every parameter and buffer."""
        for name in ("backbone", "prediction_head"):
            online = getattr(self.model, name).state_dict()
            averaged = self.sma[name].state_dict()
            for key, value in online.items():
                yield key, value, averaged[key]

    @torch.no_grad()
    def update_sma(self) -> None:
        self.global_iter += 1
        it = int(self.global_iter)
        start = self.sma_start_iter_resolved
        if it == start:
            print(f"ERM++: SMA averaging starts at step {it}.", flush=True)
        if it >= start:
            self.sma_count += 1
            count = float(self.sma_count)
            for key, online, averaged in self._weight_pairs():
                if torch.is_floating_point(online) and "num_batches_tracked" not in key:
                    averaged.mul_(count / (count + 1.0)).add_(online, alpha=1.0 / (count + 1.0))
                else:
                    averaged.copy_(online)
        else:
            for _, online, averaged in self._weight_pairs():
                averaged.copy_(online)

    @torch.no_grad()
    def _swap_weights(self) -> None:
        for _, online, averaged in self._weight_pairs():
            tmp = online.clone()
            online.copy_(averaged)
            averaged.copy_(tmp)
        self._swapped = not self._swapped

    def _use_sma(self) -> None:
        if self.use_sma_for_prediction and not self._swapped:
            self._swap_weights()

    def _use_online(self) -> None:
        if self._swapped:
            self._swap_weights()

    @contextlib.contextmanager
    def sma_weights(self):
        """Run the model with the SMA weights inside the block."""
        was_swapped = self._swapped
        self._use_sma()
        try:
            yield
        finally:
            if not was_swapped:
                self._use_online()

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def _resolve_steps(self) -> int:
        total = int(self.trainer.estimated_stepping_batches)
        self.head_steps_resolved = resolve_steps(self.head_steps, total, "head_steps")
        self.sma_start_iter_resolved = resolve_steps(self.sma_start_iter, total, "sma_start_iter")
        return total

    def on_train_start(self) -> None:
        # (again) after a possible batch size search, which changes the step count
        total = self._resolve_steps()
        print(
            f"ERM++: {total} training steps; head-only steps: {self.head_steps_resolved} "
            f"(head_steps={self.head_steps}, modules {list(self._head_modules())}); "
            f"SMA from step {self.sma_start_iter_resolved} (sma_start_iter={self.sma_start_iter}); "
            f"optimizer {self._optimizer_cls().__name__}; SMA for prediction: {self.use_sma_for_prediction}",
            flush=True,
        )

    def update(
        self,
        domain_batches: DomainBatch,
        unlabeled_domain_batches: Optional[DomainBatch] = None,
        batch_idx: Optional[int] = None,
    ):
        batch = merge_domain_batches(domain_batches)
        # Same loss and train logging (train_loss, train metrics) as ERM
        return self.model._single_step(batch, batch_idx or 0, step_name="train")

    def training_step(self, batch: DomainBatch, batch_idx: int):
        self._use_online()
        if self.head_steps_resolved is None:  # steps run before on_train_start (batch size finder)
            self._resolve_steps()
        full_optimizer, head_optimizer = self.optimizers()
        head_only = int(self.global_iter) < self.head_steps_resolved
        optimizer = head_optimizer if head_only else full_optimizer

        loss = self.update(domain_batches=batch, batch_idx=batch_idx)  # type: ignore
        optimizer.zero_grad()
        self.manual_backward(loss)
        optimizer.step()
        self.update_sma()

        self.log("train_step/head_only", float(head_only))
        self.log("train_step/sma_count", float(self.sma_count))
        return {"loss": loss}

    # ------------------------------------------------------------------ #
    # Evaluation with the SMA weights
    # ------------------------------------------------------------------ #
    def on_validation_epoch_start(self):
        self._use_sma()

    def on_validation_epoch_end(self):
        try:
            super().on_validation_epoch_end()
        finally:
            self._use_online()

    def on_test_epoch_start(self):
        self._use_sma()
        super().on_test_epoch_start()

    def on_test_epoch_end(self):
        try:
            super().on_test_epoch_end()
        finally:
            self._use_online()

    def on_predict_epoch_start(self):
        self._use_sma()

    def on_predict_epoch_end(self):
        self._use_online()

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if self._swapped:  # never save swapped weights (model.* = online, sma.* = average)
            state = checkpoint.get("state_dict", {})
            for prefix in ("backbone", "prediction_head"):
                for key in [k for k in state if k.startswith(f"model.{prefix}.")]:
                    sma_key = f"sma.{key[len('model.'):]}"
                    state[key], state[sma_key] = state[sma_key], state[key]

    def predict(self, batch: torch.Tensor, batch_idx: Optional[int] = None, **kwargs):
        with self.sma_weights():
            return self.model(batch)
