import torch
from transformers import ViTModel
from .vit25d import ViT25DModel
from .vit3d import ViT3DModel


def ncs_instantiate(ckpt_path, add_pooling_layer=False, model_type=2, **kwargs):
    if model_type == 2:
        backbone = ViTModel.from_pretrained(ckpt_path, add_pooling_layer=add_pooling_layer)
    elif model_type == 2.5:
        backbone = ViT25DModel.from_pretrained(ckpt_path)
    elif model_type == 3:
        backbone = ViT3DModel.from_pretrained(ckpt_path)
    else:
        raise ValueError(f"Invalid model type: {model_type}D")
    return backbone

def ncs_vit_adapter(
    backbone: torch.nn.Module, input_data: torch.Tensor, task_type: str
) -> torch.Tensor:
    x = backbone(pixel_values=input_data, interpolate_pos_encoding=True)
    if task_type == "classification":
        x = x.last_hidden_state[:, 0, :]
    else:  # regression and segmentation use patch tokens and not CLS tokens
        x = x.last_hidden_state[:, 1:, :]  # B, H_patches*W_patches, N
        H, W = input_data.shape[-2:]
        H_patches, W_patches = (
            H // 16,
            W // 16,
        )
        x = torch.transpose(x, -2, -1)  # B, N, H_patches*W_patches
        x = x.view(
            *x.shape[:-1], H_patches, W_patches
        ).contiguous()  # B, N, H_patches, W_patches
    return x


