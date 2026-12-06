"""SFM ViT-B/16 / ViT-L/16 evaluation on DeepRock tasks.

    python eval_sfm.py --vit b --eval regular  [--algorithm_config rsc_default] ...
    python eval_sfm.py --vit b --eval fewshot  [--subset_type random binary_tree] ...

See eval_common.py for the log folder layout. Run with --help for all options.
The SFM model code lives in deeprock/backbones/sfm.py.
"""

import os

import torch

from deeprock.backbones.sfm import SFM_CHECKPOINTS, instantiate, sfm_vit_adapter
from eval_common import Backbone, EvalSpec, main

task_images = {
    "salt:tgs": (112, 112),
    "salt:tgs_augmented": (112, 112),                # training split augmented
    "facies:aicrowd_seamai_original": (1008, 592),   # no augmentation
    "facies:f3": (256, 704),                         # 255 x 701 sections
    "facies:f3_augmented": (256, 704),               # training split augmented
    "facies:aicrowd_seamai": (1008, 592),            # training split augmented
    "seismic_attribute_computation:F3:envelope": (256, 704),
    "seismic_attribute_computation:F3:semblance": (256, 704),
    "super_resolution:seismic_super_resolution": (128, 128),
    "binary_channel_identification:cigChannel": (256, 256),
    "binary_channel_identification:cigChannel_augmented": (256, 256),  # training split augmented
    "faults:thebe": (96, 96),
}


def add_args(parser):
    parser.add_argument("--vit", "-v", choices=["b", "l"], default="b", help="SFM ViT size")


def build_backbone(task, img_size, args) -> Backbone:
    return Backbone(
        module=instantiate(
            img_size=img_size,
            is_vit_B=args.vit == "b",
            random=args.random,
        ),
        config={
            "class_path": "deeprock.backbones.sfm.SFMViT",
            "init_args": {"vit": args.vit, "img_size": list(img_size)},
        },
        adapter=sfm_vit_adapter,
        weights=None if args.random else SFM_CHECKPOINTS[args.vit],
    )


SPEC = EvalSpec(
    prefix=lambda args: f"sfm-{args.vit}",
    task_images=task_images,
    prediction_heads=["linear", "mlp", "pup", "linear-regression", "mlp-regression"],
    build_backbone=build_backbone,
    benchmark_kwargs=dict(
        optimizer=torch.optim.Adam,
        model_resolution=16,  # SFM ViTs use patch_size = 16, so input dimensions MUST be divisible by 16
        channels=1,
    ),
    logs_root={"regular": "logs", "fewshot": "logs_fewshot_sfm"},
    eval_defaults={
        "regular": dict(
            stages="train+evaluate",
            skip_completed=True,
            progress_bar_refresh_rate=20,
        ),
        "fewshot": dict(
            stages="train+evaluate",
            skip_completed=True,
            progress_bar_refresh_rate=50,
            drop_last_train=False,
        ),
    },
    add_args=add_args,
)


if __name__ == "__main__":
    main(SPEC, script=os.path.basename(__file__))
