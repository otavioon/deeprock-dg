"""NCS backbone for DeepRock (wraps `deeprock.backbones.ncs.ncs_instantiate`).

`NCSBackbone` only takes serializable arguments (checkpoint path, model type,
random init), so it can be described in config.yaml and rebuilt by
`python -m deeprock.cli --config ...`. The Hugging Face model is in `.model`.

A 2D checkpoint is a Hugging Face folder with config.json + model.safetensors;
`checkpoint` may point to the folder or to the .safetensors file inside it.
"""

from pathlib import Path
from typing import Iterable, Union

import torch
from torch import nn

NCS_CHECKPOINTS = {
    "b": "/tatu/unicamp_spfm/pretrain_weights/maevit/ncs/NCS-v1-2d-base/model.safetensors",
}


def ncs_checkpoint_dir(checkpoint: Union[str, Path]) -> Path:
    """Folder of a Hugging Face checkpoint (the .safetensors file's folder)."""
    path = Path(checkpoint)
    return path.parent if path.suffix in (".safetensors", ".bin", ".json") else path


class NCSBackbone(nn.Module):
    """NCS ViT (2D: Hugging Face `ViTModel`, no pooling layer).

    Parameters
    ----------
    checkpoint : str
        Hugging Face checkpoint folder, or its model.safetensors file.
    model_type : float
        2 (ViT), 2.5 or 3 (see `ncs_instantiate`).
    random_init : bool
        Build the same architecture from config.json without loading the
        weights (2D only).
    """

    def __init__(self, checkpoint: str = NCS_CHECKPOINTS["b"], model_type: float = 2, random_init: bool = False):
        super().__init__()
        ckpt_dir = ncs_checkpoint_dir(checkpoint)
        self.checkpoint = str(checkpoint)
        self.loading_info = {}
        if model_type == 2:
            from transformers import ViTConfig, ViTModel

            if random_init:
                self.model = ViTModel(ViTConfig.from_pretrained(ckpt_dir), add_pooling_layer=False)
            else:
                # Hugging Face only *warns* about weights it cannot match (and
                # leaves them randomly initialized): fail loudly instead.
                load = dict(add_pooling_layer=False, output_loading_info=True)
                try:
                    self.model, info = ViTModel.from_pretrained(ckpt_dir, **load)
                except ValueError as e:
                    # recent transformers versions default to the optional `kernels` package
                    if "Kernels are not available" not in str(e):
                        raise
                    self.model, info = ViTModel.from_pretrained(ckpt_dir, use_kernels=False, **load)
                self.loading_info = {k: list(v) for k, v in info.items() if k != "error_msgs"}
                missing = [k for k in sorted(info.get("missing_keys", [])) if not k.startswith("pooler.")]
                if missing:
                    raise RuntimeError(
                        f"NCS checkpoint {ckpt_dir} does not match ViTModel: {len(missing)} weights were not loaded "
                        f"(e.g. {missing[:5]}). Check that it is a 2D ViT checkpoint."
                    )
                unexpected = sorted(info.get("unexpected_keys", []))
                if unexpected:
                    print(f"NCS: {len(unexpected)} checkpoint weights not used by ViTModel (e.g. {unexpected[:3]}), "
                          "usually MAE decoder weights.")
        else:
            if random_init:
                raise ValueError("random_init is only supported for model_type=2")
            from deeprock.backbones.ncs import ncs_instantiate

            self.model = ncs_instantiate(str(ckpt_dir), model_type=model_type)

        config = self.model.config
        patch = config.patch_size
        self.patch_size = int(patch[0] if isinstance(patch, Iterable) else patch)
        self.num_channels = int(getattr(config, "num_channels", 1))
        self.embed_dim = int(config.hidden_size)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


def ncs_adapter(backbone: nn.Module, input_data: torch.Tensor, task_type: str) -> torch.Tensor:
    """ViT tokens -> feature map (B, D, H / patch, W / patch) for the
    prediction heads (CLS token for classification). Same as
    `deeprock.backbones.ncs.ncs_vit_adapter`, with the model's patch size."""
    out = backbone(pixel_values=input_data, interpolate_pos_encoding=True)
    tokens = out.last_hidden_state
    if task_type == "classification":
        return tokens[:, 0, :]
    tokens = tokens[:, 1:, :]                                   # B, N_patches, D
    patch = getattr(backbone, "patch_size", 16)
    h, w = input_data.shape[-2] // patch, input_data.shape[-1] // patch
    return tokens.transpose(-2, -1).reshape(tokens.shape[0], tokens.shape[-1], h, w).contiguous()
