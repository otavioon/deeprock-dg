"""DeepLabV3 (ResNet-50) evaluation on DeepRock tasks.

    python eval_deeplab.py --eval regular  [--algorithm_config rsc_default] ...
    python eval_deeplab.py --eval fewshot  [--subset_type random binary_tree] ...

See eval_common.py for the log folder layout. Run with --help for all options.
"""

import os

import torch
import torch.nn as nn
from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone

from eval_common import Backbone, EvalSpec, main

task_images = {
    "salt:tgs": (112, 112),
    "salt:tgs_augmented": (112, 112),                # training split augmented
    "facies:aicrowd_seamai": (1008, 592),            # no augmentation
    "facies:f3": (256, 704),                         # 255 x 701 sections
    "facies:f3_augmented": (256, 704),               # training split augmented
    "facies:aicrowd_seamai_augmented": (1008, 592),  # training split augmented
    "binary_channel_identification:cigChannel": (256, 256),
    "binary_channel_identification:cigChannel_augmented": (256, 256),  # training split augmented
    "channel_identification:cigChannel": (256, 256),
    "faults:thebe": (96, 96),
    "seismic_attribute_computation:F3:envelope": (256, 704),
    "seismic_attribute_computation:F3:semblance": (256, 704),
    "super_resolution:seismic_super_resolution": (128, 128),
}

BACKBONE_CKPT = "/tatu/unicamp_spfm/pretrain_weights/resnet50/deeplabv3_resnet50_coco-cd0a2569.pth"
BACKBONE_CONFIG = {
    "class_path": "minerva.models.nets.image.deeplabv3.DeepLabV3Backbone",
    "init_args": {"pretrained": False},
}


def instantiate(random=False):
    model = DeepLabV3Backbone(pretrained=False)
    if not random:
        state_dict = torch.load(BACKBONE_CKPT, map_location="cpu", weights_only=True)

        # Keep only backbone weights and strip the "backbone." prefix
        backbone_state_dict = {
            k[len("backbone."):]: v
            for k, v in state_dict.items()
            if k.startswith("backbone.") and not k.startswith("backbone.fc.")
        }

        missing, unexpected = model.RN50model.load_state_dict(
            backbone_state_dict,
            strict=False,
        )
        print("Loaded model")
        print("Missing:", missing)
        print("Unexpected:", unexpected)

    return model


def adapter(
    backbone: nn.Module, input_data: torch.Tensor, task_type: str
) -> torch.Tensor:
    x = backbone(input_data)
    if task_type == "classification":
        pass
    else:  # regression and segmentation use patch tokens and not CLS tokens
        pass
    return x


def build_backbone(task, img_size, args) -> Backbone:
    return Backbone(
        module=instantiate(random=args.random),
        config=BACKBONE_CONFIG,
        adapter=None,
        weights=None if args.random else BACKBONE_CKPT,
    )


SPEC = EvalSpec(
    prefix=lambda args: "deeplab",
    task_images=task_images,
    prediction_heads=["linear", "mlp", "aspp", "linear-regression", "mlp-regression"],
    build_backbone=build_backbone,
    benchmark_kwargs=dict(
        optimizer=torch.optim.Adam,
        model_resolution=16,  # is it 8 or 16?
        channels=3,
    ),
    # F3 sections (255 x 701) are fed unpadded: the CNN accepts any input size
    task_benchmark_kwargs={
        "facies:f3": {"model_resolution": None},
        "facies:f3_augmented": {"model_resolution": None},
    },
    logs_root={"regular": "logs", "fewshot": "logs_fewshot"},
    eval_defaults={
        "regular": dict(
            stages="train+evaluate",
            skip_completed=True,
            progress_bar_refresh_rate=20,
        ),
        "fewshot": dict(
            stages="evaluate",
            skip_completed=True,
            progress_bar_refresh_rate=50,
            drop_last_train=True,
        ),
    },
)


if __name__ == "__main__":
    main(SPEC, script=os.path.basename(__file__))
