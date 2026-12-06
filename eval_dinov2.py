"""DINOv2 ViT-B/14 / ViT-L/14 (4 registers) evaluation on DeepRock tasks.

    python eval_dinov2.py --vit b --eval regular  [--algorithm_config rsc_default] ...
    python eval_dinov2.py --vit l --eval fewshot  [--subset_type random binary_tree] ...
    python eval_dinov2.py --vit b --ckpt /path/to/other_dinov2_vitb14_reg4.pth ...

See eval_common.py for the log folder layout. Run with --help for all options.
The model configs (minerva instantiate function and kwargs, checkpoint, patch
size, adapter) are DINOV2_CONFIGS in deeprock/backbones/dinov2.py.
"""

import os

import torch

from deeprock.backbones.dinov2 import DINOV2_CONFIGS, DinoV2Backbone, dinov2_config, import_object
from eval_common import Backbone, EvalSpec, main

task_images = {
    "facies:aicrowd_seamai": (1008, 592),            # training split augmented
    "facies:aicrowd_seamai_original": (1008, 592),   # no augmentation
    "facies:f3": (256, 704),                         # 255 x 701 sections
    "facies:f3_augmented": (256, 704),               # training split augmented
    # "salt:tgs": (112, 112),
    # "salt:tgs_augmented": (112, 112),                # training split augmented
    # "seismic_attribute_computation:F3:envelope": (256, 704),
    # "seismic_attribute_computation:F3:semblance": (256, 704),
    # "super_resolution:seismic_super_resolution": (128, 128),
    # "binary_channel_identification:cigChannel": (256, 256),
    # "binary_channel_identification:cigChannel_augmented": (256, 256),  # training split augmented
    # "faults:thebe": (96, 96),
}


def add_args(parser):
    parser.add_argument("--vit", "-v", choices=sorted(DINOV2_CONFIGS), default="b", help="DINOv2 ViT size (default: b)")
    parser.add_argument("--ckpt", default=None,
                        help="Weights to load (default: ckpt_path of the --vit config)")


def build_backbone(task, img_size, args) -> Backbone:
    cfg = dinov2_config(args.vit)
    checkpoint = args.ckpt or cfg["ckpt_path"]
    module = DinoV2Backbone(vit=args.vit, ckpt_path=args.ckpt, random_init=args.random)
    print(f"{cfg['name']}: {cfg['instantiate_fn']}(**{cfg['instantiate_kwargs']}), "
          f"{'random init' if args.random else checkpoint} "
          f"(patch {module.patch_size}, {module.num_channels} input channel(s), dim {module.embed_dim})")
    return Backbone(
        module=module,
        config={
            "class_path": "deeprock.backbones.dinov2.DinoV2Backbone",
            "init_args": {"vit": args.vit, "ckpt_path": args.ckpt, "random_init": args.random},
        },
        adapter=import_object(cfg["backbone_adapter"]),
        weights=None if args.random else checkpoint,
        # inputs padded to a multiple of the patch size (14), grayscale repeated
        # to the model's input channels (3)
        benchmark_kwargs={"model_resolution": cfg["model_resolution"], "channels": module.num_channels},
    )


SPEC = EvalSpec(
    prefix=lambda args: f"dinov2-{args.vit}",
    task_images=task_images,
    prediction_heads=["linear", "mlp", "pup", "linear-regression", "mlp-regression"],
    build_backbone=build_backbone,
    benchmark_kwargs=dict(
        optimizer=torch.optim.Adam,
        model_resolution=14,   # replaced by the config's model_resolution
        channels=3,            # replaced by the model's input channels
    ),
    logs_root={"regular": "logs", "fewshot": "logs_fewshot_dinov2"},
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
