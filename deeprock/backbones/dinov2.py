"""DINOv2 (with 4 register tokens) ViT backbones for DeepRock.

`DINOV2_CONFIGS` describes each model (same fields as the model list in the
benchmark configs): the minerva function that builds it (`instantiate_fn`) and
its arguments (`instantiate_kwargs`), the pretrained weights (`ckpt_path`),
the patch size (`model_resolution`) and the backbone adapter.

`instantiate_dinov2` is the instantiator: it builds the model and loads the
weights. `DinoV2Backbone` wraps it with serializable arguments only, so it can
be described in config.yaml and rebuilt by `python -m deeprock.cli --config`.
"""

import copy
import importlib
from typing import Any, Callable, Dict, Literal, Optional

import torch
from torch import nn

DINOV2_CONFIGS: Dict[str, Dict[str, Any]] = {
    "l": {
        "name": "DinoV2 ViT-L 4 Reg",
        "tag": "vitl_dinov2-4reg",
        "backbone": None,
        "ckpt_path": "/tatu/unicamp_spfm/pretrain_weights/dinov2/dinov2_vitl14_reg4_pretrain.pth",
        "model_resolution": 14,
        "instantiate_fn": "minerva.models.nets.image.dino.v2_vit.vit_large",
        "instantiate_kwargs": {
            "patch_size": 14,
            "img_size": 518,
            "layerscale_init": 1.0,
            "num_register_tokens": 4,
        },
        "backbone_adapter": "deeprock.adapters.vit.vit_adapter",
    },
    "b": {
        "name": "DinoV2 ViT-B 4 Reg",
        "tag": "vitb_dinov2-4reg",
        "backbone": None,
        "ckpt_path": "/tatu/unicamp_spfm/pretrain_weights/dinov2/dinov2_vitb14_reg4_pretrain.pth",
        "model_resolution": 14,
        "instantiate_fn": "minerva.models.nets.image.dino.v2_vit.vit_base",
        "instantiate_kwargs": {
            "patch_size": 14,
            "img_size": 518,
            "layerscale_init": 1.0,
            "num_register_tokens": 4,
        },
        "backbone_adapter": "deeprock.adapters.vit.vit_adapter",
    },
}

# wrappers that training checkpoints may put around the backbone weights
_STATE_DICT_KEYS = ("teacher", "student", "model", "state_dict")
_KEY_PREFIXES = ("module.", "backbone.")


def import_object(path: str) -> Any:
    """`"package.module.name"` -> the object."""
    module, _, name = path.rpartition(".")
    if not module:
        raise ValueError(f"Not a full import path: {path!r}")
    return getattr(importlib.import_module(module), name)


def dinov2_config(vit: str = "b") -> Dict[str, Any]:
    """Copy of the DINOV2_CONFIGS entry of `vit`."""
    if vit not in DINOV2_CONFIGS:
        raise ValueError(f"Unknown DINOv2 size {vit!r}. Available: {sorted(DINOV2_CONFIGS)}")
    return copy.deepcopy(DINOV2_CONFIGS[vit])


def load_dinov2_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """Backbone weights of a DINOv2 checkpoint (the official *_pretrain.pth
    files are a plain state dict; training checkpoints are unwrapped)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in _STATE_DICT_KEYS:
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    for prefix in _KEY_PREFIXES:
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}
    return state


def instantiate_dinov2(
    vit: str = "b",
    ckpt_path: Optional[str] = None,
    random: bool = False,
    instantiate_fn: Optional[str] = None,
    instantiate_kwargs: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Build the DINOv2 ViT of `vit` with its `instantiate_fn(**instantiate_kwargs)`
    and, unless `random`, load `ckpt_path` (default: the config's). The
    weights must match the model exactly. With `random=True` the checkpoint is
    not opened."""
    cfg = dinov2_config(vit)
    fn: Callable[..., nn.Module] = import_object(instantiate_fn or cfg["instantiate_fn"])
    kwargs = {**cfg["instantiate_kwargs"], **(instantiate_kwargs or {})}
    model = fn(**kwargs)
    if random:
        return model

    ckpt_path = ckpt_path or cfg["ckpt_path"]
    state = load_dinov2_state_dict(ckpt_path)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"DINOv2 checkpoint {ckpt_path} does not match {cfg['name']} ({fn.__name__}(**{kwargs})): "
            f"{len(result.missing_keys)} missing weights (e.g. {result.missing_keys[:5]}), "
            f"{len(result.unexpected_keys)} unexpected (e.g. {result.unexpected_keys[:5]})."
        )
    print(f"Loaded {cfg['name']} weights from {ckpt_path} ({len(state)} tensors)")
    return model


class DinoV2Backbone(nn.Module):
    """DINOv2 ViT-B/14 or ViT-L/14 with 4 registers (minerva implementation).

    Exposes `forward_features` and `patch_size` like the minerva model, so it
    works with `deeprock.adapters.vit.vit_adapter`. The minerva model is
    `.model`.

    Parameters
    ----------
    vit : "b" | "l"
        Model size (entry of DINOV2_CONFIGS).
    ckpt_path : str, optional
        Weights to load (default: the config's `ckpt_path`).
    random_init : bool
        Do not load (nor open) any weights.
    """

    def __init__(self, vit: Literal["b", "l"] = "b", ckpt_path: Optional[str] = None, random_init: bool = False):
        super().__init__()
        self.vit = vit
        self.model = instantiate_dinov2(vit=vit, ckpt_path=ckpt_path, random=random_init)
        self.patch_size = int(self.model.patch_size)
        self.embed_dim = int(self.model.embed_dim)
        self.num_channels = int(self.model.patch_embed.in_chans)

    def forward_features(self, x, masks=None):
        return self.model.forward_features(x, masks)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
