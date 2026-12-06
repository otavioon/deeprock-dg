"""NCS ViT-B evaluation on DeepRock tasks (NCS-v1-2d-base by default).

    python eval_ncs.py --eval regular  [--algorithm_config rsc_default] ...
    python eval_ncs.py --eval fewshot  [--subset_type random binary_tree] ...
    python eval_ncs.py --ckpt /path/to/other/model.safetensors ...

See eval_common.py for the log folder layout. Run with --help for all options.
The backbone wrapper lives in deeprock/backbones/ncs_backbone.py; the input
channels and patch size (model_resolution) are read from the checkpoint's
config.json.
"""

import os

import torch

from deeprock.backbones.ncs_backbone import NCS_CHECKPOINTS, NCSBackbone, ncs_adapter
from eval_common import Backbone, EvalSpec, main

task_images = {
    "salt:tgs": (112, 112),
    "salt:tgs_augmented": (112, 112),                # training split augmented
    "facies:aicrowd_seamai": (1008, 592),            # training split augmented
    "facies:aicrowd_seamai_original": (1008, 592),   # no augmentation
    "facies:f3": (256, 704),                         # 255 x 701 sections
    "facies:f3_augmented": (256, 704),               # training split augmented
    "seismic_attribute_computation:F3:envelope": (256, 704),
    "seismic_attribute_computation:F3:semblance": (256, 704),
    "super_resolution:seismic_super_resolution": (128, 128),
    "binary_channel_identification:cigChannel": (256, 256),
    "binary_channel_identification:cigChannel_augmented": (256, 256),  # training split augmented
    "faults:thebe": (96, 96),
}


def add_args(parser):
    parser.add_argument("--vit", "-v", choices=sorted(NCS_CHECKPOINTS), default="b", help="NCS ViT size")
    parser.add_argument("--ckpt", default=None,
                        help="Checkpoint folder or model.safetensors (default: the NCS checkpoint of --vit)")
    parser.add_argument("--model-type", type=float, default=2, choices=[2, 2.5, 3],
                        help="NCS model type (2 = 2D ViT)")


def build_backbone(task, img_size, args) -> Backbone:
    checkpoint = args.ckpt or NCS_CHECKPOINTS[args.vit]
    module = NCSBackbone(checkpoint=checkpoint, model_type=args.model_type, random_init=args.random)
    print(f"NCS backbone: {checkpoint} (patch {module.patch_size}, {module.num_channels} input channel(s), "
          f"dim {module.embed_dim}{', random init' if args.random else ''})")
    return Backbone(
        module=module,
        config={
            "class_path": "deeprock.backbones.ncs_backbone.NCSBackbone",
            "init_args": {"checkpoint": checkpoint, "model_type": args.model_type, "random_init": args.random},
        },
        adapter=ncs_adapter,
        weights=None if args.random else checkpoint,
        # from the checkpoint's config.json: inputs padded to a multiple of the
        # patch size, grayscale repeated to the model's input channels
        benchmark_kwargs={"model_resolution": module.patch_size, "channels": module.num_channels},
    )


SPEC = EvalSpec(
    prefix=lambda args: f"ncs-{args.vit}",
    task_images=task_images,
    prediction_heads=["linear", "mlp", "pup", "linear-regression", "mlp-regression"],
    build_backbone=build_backbone,
    benchmark_kwargs=dict(
        optimizer=torch.optim.Adam,
        model_resolution=16,   # replaced by the checkpoint's patch size
        channels=1,            # replaced by the checkpoint's num_channels
    ),
    logs_root={"regular": "logs", "fewshot": "logs_fewshot_ncs"},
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
