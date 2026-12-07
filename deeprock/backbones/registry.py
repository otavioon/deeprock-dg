"""Backbones loaded from the MLflow model registry (`spfm.mlflow.load_model`).

`models_registry.csv` (repository root) lists the models: `pretrain` (model
family: dinov2, dinov3, ncs, sfm), `backbone` (vitb/vitl), `registry` (MLflow
registry name), `domain` and `reference`. `RegistryBackbone(registry=...)`
loads one of them; it only takes serializable arguments, so it can be described
in config.yaml and rebuilt by `python -m deeprock.cli --config ...`.

`registry_adapter` turns the model output into a feature map
(B, D, H / patch, W / patch) for the prediction heads (CLS token for
classification). How the patch tokens are obtained depends on the model type,
detected once when the model is loaded (`RegistryBackbone.mode`):

- ``hf``: Hugging Face ViT / ViTMAE model (`config.hidden_size`):
  `model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state`.
  ViTMAE is run without masking (mask ratio 0, tokens kept in order).
- ``dict``: `forward_features(x)` returns a dict with `x_norm_patchtokens`
  (DINOv2 / DINOv3), which handles any input size multiple of the patch size.
- ``vit``: ViT with a fixed-size `pos_embed` (timm / MAE style: `patch_embed`,
  `cls_token`, `pos_embed`, `blocks`, `norm`). The encoder is run here, with
  the positional embedding interpolated (bicubic) to the input grid.
- ``tokens``: `forward_features(x)` returns tokens (B, N, D); the leading
  N - (H / patch) * (W / patch) prefix tokens (CLS, registers) are dropped.

Inputs must have the model's number of channels and a size multiple of its
patch size (`benchmark(..., channels=num_channels, model_resolution=patch_size)`).
"""

import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

REGISTRY_FILE = Path(__file__).resolve().parents[2] / "models_registry.csv"
# wrappers that may hold the actual encoder
_WRAPPER_ATTRS = ("vit", "encoder", "backbone", "model")
_PROBE_SIZE = 224


def read_registry(path: Optional[str] = None) -> List[Dict[str, str]]:
    """Rows of models_registry.csv (blank lines skipped)."""
    with open(path or REGISTRY_FILE, newline="", encoding="utf-8") as f:
        return [
            {k.strip(): (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(f)
            if row.get("registry", "").strip()
        ]


def registry_models(pretrain: Optional[str] = None, path: Optional[str] = None) -> List[str]:
    """Registry names, optionally of one model family (`pretrain` column)."""
    return [r["registry"] for r in read_registry(path) if pretrain is None or r["pretrain"] == pretrain]


def registry_entry(registry: str, path: Optional[str] = None) -> Dict[str, str]:
    for row in read_registry(path):
        if row["registry"] == registry:
            return row
    raise ValueError(f"Model {registry!r} is not in {path or REGISTRY_FILE}")


def _first_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        value = list(value)[0]
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_hf(model: nn.Module) -> bool:
    config = getattr(model, "config", None)
    return config is not None and hasattr(config, "hidden_size") and hasattr(config, "patch_size")


def _unwrap(model: Any) -> nn.Module:
    """The encoder inside what `load_model` returned (e.g. ViTMAEForPreTraining.vit)."""
    if not isinstance(model, nn.Module):
        for attr in ("unwrap_python_model", "get_raw_model"):  # mlflow pyfunc wrappers
            if hasattr(model, attr):
                return _unwrap(getattr(model, attr)())
        raise TypeError(f"Expected a torch.nn.Module, got {type(model)}")
    if _is_hf(model) or hasattr(model, "forward_features") or hasattr(model, "patch_embed"):
        if _is_hf(model) and getattr(model.config, "model_type", "") == "vit_mae" and isinstance(
            getattr(model, "vit", None), nn.Module
        ):
            return model.vit  # ViTMAEForPreTraining -> ViTMAEModel (drop the decoder)
        return model
    for attr in _WRAPPER_ATTRS:
        inner = getattr(model, attr, None)
        if isinstance(inner, nn.Module):
            return _unwrap(inner)
    return model


def load_registry_model(registry: str) -> nn.Module:
    import spfm  # only available in the spfm containers

    return _unwrap(spfm.mlflow.load_model(registry))


class RegistryBackbone(nn.Module):
    """A model of the MLflow registry (see module docstring). The loaded model
    is `.model`; `patch_size`, `num_channels`, `embed_dim` and `mode` are read
    from it.

    Parameters
    ----------
    registry : str
        Registry name (column `registry` of models_registry.csv).
    """

    def __init__(self, registry: str):
        super().__init__()
        self.registry = registry
        self.model = load_registry_model(registry)
        self.patch_size = self._patch_size()
        self.num_channels = self._num_channels()
        self.embed_dim = self._embed_dim()
        self.mode = self._detect_mode()
        if self.mode == "hf" and getattr(self.model.config, "model_type", "") == "vit_mae":
            self.model.config.mask_ratio = 0.0  # read at every forward by the embeddings

    def describe(self) -> str:
        return (f"{self.registry}: {type(self.model).__module__}.{type(self.model).__name__} "
                f"(mode {self.mode}, patch {self.patch_size}, {self.num_channels} input channel(s), "
                f"dim {self.embed_dim})")

    # ---------------------------------------------------------------- #
    def _patch_size(self) -> int:
        m = self.model
        pe = getattr(m, "patch_embed", None)
        for value in (
            getattr(getattr(m, "config", None), "patch_size", None) if _is_hf(m) else None,
            getattr(m, "patch_size", None),
            getattr(pe, "patch_size", None),
            getattr(getattr(pe, "proj", None), "kernel_size", None),
        ):
            if _first_int(value):
                return _first_int(value)
        raise ValueError(f"{self.registry}: cannot find the patch size of {type(m).__name__}")

    def _num_channels(self) -> int:
        m = self.model
        pe = getattr(m, "patch_embed", None)
        for value in (
            getattr(m.config, "num_channels", None) if _is_hf(m) else None,
            getattr(getattr(pe, "proj", None), "in_channels", None),
            getattr(pe, "in_chans", None),
            getattr(m, "in_chans", None),
        ):
            if _first_int(value):
                return _first_int(value)
        conv = next((c for c in m.modules() if isinstance(c, nn.Conv2d)), None)
        if conv is not None:
            return conv.in_channels
        raise ValueError(f"{self.registry}: cannot find the input channels of {type(m).__name__}")

    def _embed_dim(self) -> int:
        m = self.model
        for value in (
            m.config.hidden_size if _is_hf(m) else None,
            getattr(m, "embed_dim", None),
            getattr(m, "num_features", None),
            getattr(getattr(getattr(m, "patch_embed", None), "proj", None), "out_channels", None),
        ):
            if _first_int(value):
                return _first_int(value)
        raise ValueError(f"{self.registry}: cannot find the embedding size of {type(m).__name__}")

    def _detect_mode(self) -> str:
        m = self.model
        if _is_hf(m):
            return "hf"
        if hasattr(m, "forward_features"):
            # one small forward pass to see what forward_features returns
            x = torch.zeros(1, self.num_channels, _PROBE_SIZE, _PROBE_SIZE)
            was_training = m.training
            m.eval()
            try:
                with torch.no_grad():
                    out = m.forward_features(x)
            finally:
                m.train(was_training)
            if isinstance(out, dict):
                if "x_norm_patchtokens" not in out:
                    raise ValueError(f"{self.registry}: forward_features returned keys {sorted(out)}, "
                                     "expected x_norm_patchtokens")
                return "dict"
        if all(hasattr(m, a) for a in ("patch_embed", "cls_token", "pos_embed", "blocks")) and hasattr(
            m.patch_embed, "proj"
        ):
            return "vit"
        if hasattr(m, "forward_features"):
            return "tokens"
        raise ValueError(f"{self.registry}: unsupported model {type(m).__name__} (no forward_features, "
                         "patch_embed/pos_embed/blocks or Hugging Face config)")

    # ---------------------------------------------------------------- #
    def _vit_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """timm/MAE ViT encoder with the positional embedding interpolated to
        the input grid. Returns all tokens (prefix first)."""
        m = self.model
        pe = m.patch_embed
        tokens = pe.proj(x)                                   # B, D, h, w
        h, w = tokens.shape[-2:]
        tokens = tokens.flatten(2).transpose(1, 2)            # B, h*w, D
        if isinstance(getattr(pe, "norm", None), nn.Module):
            tokens = pe.norm(tokens)
        pos = m.pos_embed
        n_pos = pos.shape[1]
        n_pos_prefix = next(k for k in range(n_pos) if math.isqrt(n_pos - k) ** 2 == n_pos - k)
        grid = math.isqrt(n_pos - n_pos_prefix)
        pos_prefix, pos_grid = pos[:, :n_pos_prefix], pos[:, n_pos_prefix:]
        if (h, w) != (grid, grid):
            pos_grid = pos_grid.reshape(1, grid, grid, -1).permute(0, 3, 1, 2)
            pos_grid = F.interpolate(pos_grid.float(), size=(h, w), mode="bicubic", align_corners=False)
            pos_grid = pos_grid.to(pos.dtype).permute(0, 2, 3, 1).flatten(1, 2)
        tokens = tokens + pos_grid
        prefix = [m.cls_token.expand(x.shape[0], -1, -1)]
        if getattr(m, "dist_token", None) is not None:
            prefix.append(m.dist_token.expand(x.shape[0], -1, -1))
        prefix = torch.cat(prefix, dim=1)
        if n_pos_prefix:
            prefix = prefix + pos_prefix[:, : prefix.shape[1]]
        reg = getattr(m, "reg_token", None)
        if isinstance(reg, torch.Tensor):
            prefix = torch.cat([prefix, reg.expand(x.shape[0], -1, -1)], dim=1)
        tokens = torch.cat([prefix, tokens], dim=1)
        if isinstance(getattr(m, "pos_drop", None), nn.Module):
            tokens = m.pos_drop(tokens)
        for blk in m.blocks:
            tokens = blk(tokens)
        if isinstance(getattr(m, "norm", None), nn.Module):
            tokens = m.norm(tokens)
        return tokens

    def tokens(self, x: torch.Tensor):
        """(patch tokens (B, h*w, D), CLS token (B, D) or None)."""
        n_patches = (x.shape[-2] // self.patch_size) * (x.shape[-1] // self.patch_size)
        if self.mode == "dict":
            out = self.model.forward_features(x)
            return out["x_norm_patchtokens"], out.get("x_norm_clstoken")
        if self.mode == "hf":
            kwargs = {"interpolate_pos_encoding": True}
            if getattr(self.model.config, "model_type", "") == "vit_mae":
                # keep tokens in order (the embeddings shuffle them by argsort(noise))
                kwargs["noise"] = torch.arange(n_patches, device=x.device, dtype=x.dtype).expand(x.shape[0], -1)
            all_tokens = self.model(pixel_values=x, **kwargs).last_hidden_state
        elif self.mode == "vit":
            all_tokens = self._vit_tokens(x)
        else:
            all_tokens = self.model.forward_features(x)
        n_prefix = all_tokens.shape[1] - n_patches
        if n_prefix < 0:
            raise RuntimeError(f"{self.registry}: {all_tokens.shape[1]} tokens for {n_patches} patches")
        return all_tokens[:, n_prefix:], (all_tokens[:, 0] if n_prefix else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tokens(x)[0]


def registry_adapter(backbone: nn.Module, input_data: torch.Tensor, task_type: str) -> torch.Tensor:
    """Patch tokens -> feature map (B, D, H / patch, W / patch); CLS token for
    classification."""
    patches, cls = backbone.tokens(input_data)
    if task_type == "classification":
        if cls is None:
            raise RuntimeError(f"{backbone.registry}: no CLS token for classification")
        return cls
    h, w = input_data.shape[-2] // backbone.patch_size, input_data.shape[-1] // backbone.patch_size
    return patches.transpose(-2, -1).reshape(patches.shape[0], patches.shape[-1], h, w).contiguous()
