"""SFM (Seismic Foundation Model) ViT backbone, adapter and loading helpers.

Moved from eval_sfm.py (unchanged behavior) so it is importable, which is
needed to save the backbone/adapter in config.yaml (jsonargparse class paths).
"""

from functools import partial
from typing import Literal, Optional, Tuple

import timm.models.vision_transformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import to_2tuple

SFM_CHECKPOINTS = {
    "b": "/tatu/unicamp_spfm/pretrain_weights/sfm/sfm_vitb16_224.pth",
    "l": "/tatu/unicamp_spfm/pretrain_weights/sfm/sfm_vitl16_224.pth",
}
SFM_ARCHS = {
    "b": dict(embed_dim=768, depth=12, num_heads=12),
    "l": dict(embed_dim=1024, depth=24, num_heads=16),
}


# Gemini
def interpolate_pos_embed(checkpoint_pos_embed, target_shape, new_grid_size):
    # 1. Separate the class token from the spatial tokens
    cls_token = checkpoint_pos_embed[:, :1, :]
    spatial_tokens = checkpoint_pos_embed[:, 1:, :]

    # 2. Reshape the spatial tokens back into a 2D grid
    # The original checkpoint had 196 spatial tokens (14x14 grid)
    embed_dim = spatial_tokens.shape[-1]
    orig_grid_size = int(spatial_tokens.shape[1] ** 0.5) # 14

    spatial_tokens = spatial_tokens.reshape(1, orig_grid_size, orig_grid_size, embed_dim)
    # Permute to (Batch, Channels, Height, Width) for interpolation
    spatial_tokens = spatial_tokens.permute(0, 3, 1, 2)

    # 3. Interpolate to the new grid size (63x37)
    new_h, new_w = new_grid_size
    spatial_tokens_resized = F.interpolate(
        spatial_tokens, size=(new_h, new_w), mode='bicubic', align_corners=False
    )

    # 4. Flatten back to 1D sequence (Batch, Sequence, Channels)
    spatial_tokens_resized = spatial_tokens_resized.permute(0, 2, 3, 1).flatten(1, 2)

    # 5. Re-attach the class token
    new_pos_embed = torch.cat((cls_token, spatial_tokens_resized), dim=1)
    return new_pos_embed


# Older implementation of PatchEmbed from timm (version from SFM repo)
class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size, patch_size=16, in_chans=3, embed_dim=768, **kwargs):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


# VisionTransformer from SFM repo
class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, **kwargs):
        super(VisionTransformer, self).__init__(**kwargs)
        self.patch_embed = PatchEmbed(**kwargs)
        self.head = nn.Identity()

        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)
            del self.norm  # remove the original norm

    def forward_features(self, x):
        B,C,H,W = x.shape
        x = self.patch_embed(x)
        _H,_W = H //self.patch_embed.patch_size[0],W //self.patch_embed.patch_size[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        featureskip = []
        featureskipnum = 1
        for blk in self.blocks:
            x = blk(x)
            if featureskipnum%(len(self.blocks)//4)==0:
                featureskip.append(x[:,1:,:])
            featureskipnum += 1

        return x

    def forward(self, x):
        x = self.forward_features(x)
        return x


class SFMViT(VisionTransformer):
    """SFM ViT-B/16 or ViT-L/16 (1 input channel), built only from
    serializable arguments (so it can be described in config.yaml)."""

    def __init__(
        self,
        vit: Literal["b", "l"] = "b",
        img_size: Tuple[int, int] = (224, 224),
        global_pool: bool = False,
    ):
        super().__init__(
            global_pool=global_pool,
            patch_size=16,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            in_chans=1,
            img_size=tuple(img_size),
            **SFM_ARCHS[vit],
        )


def instantiate(img_size, is_vit_B=True, random=False, ckpt: Optional[str] = None):
    """Build an SFM ViT for `img_size` inputs. Unless `random`, load the
    pretrained weights (interpolating the positional embedding to the new
    grid). With `random=True` the checkpoint is not opened."""
    vit = "b" if is_vit_B else "l"
    model = SFMViT(vit=vit, img_size=img_size)
    if random:
        return model

    ckpt = ckpt or SFM_CHECKPOINTS[vit]
    state_dict = torch.load(ckpt, weights_only=True)

    new_grid_size = (img_size[0] // 16, img_size[1] // 16)

    # Check if pos_embed needs resizing
    if 'pos_embed' in state_dict and state_dict['pos_embed'].shape != model.pos_embed.shape:
        print(f"Interpolating pos_embed from {state_dict['pos_embed'].shape} to {model.pos_embed.shape}")
        state_dict['pos_embed'] = interpolate_pos_embed(
            state_dict['pos_embed'],
            model.pos_embed.shape,
            new_grid_size
        )

    model.load_state_dict(state_dict, strict=True)
    return model


def sfm_vit_adapter(
    backbone: nn.Module, input_data: torch.Tensor, task_type: str
) -> torch.Tensor:
    x = backbone.forward_features(input_data)
    if task_type == "classification":
        x = x = x[:, 0, :]
    else:  # regression and segmentation use patch tokens and not CLS tokens
        x = x = x[:, 1:, :]  # B, H_patches*W_patches, N
        H, W = input_data.shape[-2:]
        patch_size = backbone.patch_embed.patch_size[0]
        H_patches, W_patches = (
            H // patch_size,
            W // patch_size,
        )
        x = torch.transpose(x, -2, -1)  # B, N, H_patches*W_patches
        x = x.view(
            *x.shape[:-1], H_patches, W_patches
        ).contiguous()  # B, N, H_patches, W_patches
    return x
