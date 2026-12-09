"""Pretrained CNN segmentation models (UPerNet ConvNeXt, DeepLabV3 ResNet) on DeepRock tasks.

    python eval_conv.py --model upernet-convnext-large --eval regular  [--prediction-head linear] ...
    python eval_conv.py --model deeplabv3-resnet101 --eval fewshot  [--subset_type random binary_tree] ...

The backbone is the whole pretrained segmentation network (encoder + decoder)
without its last classifier layer; the prediction head replaces it: `aspp`
(default; the DeepLabV3 ASPP head of eval_deeplab.py: ASPP + 3x3 conv + 1x1
conv + bilinear upsampling) or `linear` (1x1 convolution + bilinear upsampling). Pretrained weights are
the DEFAULT ones (Hugging Face openmmlab/upernet-convnext-*, torchvision
DeepLabV3 COCO), downloaded on first use; `--random` builds the same
architecture without weights. Models and details: deeprock/backbones/conv_seg.py.

The model name is the <model> part of the log folder. See eval_common.py for
the log folder layout. Run with --help for all options.
"""

import os

import torch

from deeprock.backbones.conv_seg import CONV_SEG_MODELS, ConvSegBackbone
from eval_common import Backbone, EvalSpec, main
from eval_registry import TASK_IMAGES

MODELS = ["upernet-convnext-large", "upernet-convnext-base", "deeplabv3-resnet101",
          *[m for m in CONV_SEG_MODELS if m not in ("upernet-convnext-large", "upernet-convnext-base", "deeplabv3-resnet101")]]

# Training batch size of the large models on SEAM-AI (1008 x 592): the default
# (8) runs out of memory on a 48 GB GPU.
LARGE_BATCH_SIZE = {"upernet-convnext-large": {"facies:aicrowd_seamai": 4, "facies:aicrowd_seamai_augmented": 4}}


def add_args(parser):
    parser.add_argument("--model", "-m", choices=MODELS, default=MODELS[0],
                        help=f"CNN segmentation model (default: {MODELS[0]})")


def build_backbone(task, img_size, args) -> Backbone:
    module = ConvSegBackbone(model=args.model, random_init=args.random)
    print(f"{args.model}: {type(module.model).__name__} without classifier "
          f"({module.embed_dim} features at 1/{4 if module.family == 'upernet' else 8} resolution, "
          f"input padded to a multiple of {module.stride}{', random init' if args.random else ', DEFAULT weights'})")
    return Backbone(
        module=module,
        config={
            "class_path": "deeprock.backbones.conv_seg.ConvSegBackbone",
            "init_args": {"model": args.model, "random_init": args.random},
        },
        adapter=None,
        weights=None if args.random else f"DEFAULT:{args.model}",
        benchmark_kwargs={
            "model_resolution": module.stride,
            "channels": module.num_channels,
            **({"batch_size": bs} if (bs := LARGE_BATCH_SIZE.get(args.model, {}).get(task)) else {}),
        },
    )


SPEC = EvalSpec(
    prefix=lambda args: args.model,
    task_images=dict(TASK_IMAGES),
    # Heads that interpolate their output to the input size (the -regression
    # heads unfold by model_resolution, which does not match the decoder stride)
    prediction_heads=["aspp", "linear", "mlp"],
    build_backbone=build_backbone,
    benchmark_kwargs=dict(
        optimizer=torch.optim.Adam,
        model_resolution=32,   # replaced by the model's stride
        channels=3,
    ),
    logs_root={"regular": "logs", "fewshot": "logs_fewshot_conv"},
    eval_defaults={
        "regular": dict(
            prediction_head="aspp",
            stages="train+evaluate",
            skip_completed=True,
            progress_bar_refresh_rate=20,
        ),
        "fewshot": dict(
            prediction_head="aspp",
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
