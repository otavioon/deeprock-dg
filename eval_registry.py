"""Evaluation spec shared by the MLflow registry backbones (eval_sfm.py,
eval_ncs.py, eval_dinov2.py, eval_dinov3.py).

The model is chosen with ``--model <registry name>`` among the rows of
models_registry.csv of the script's model family (column ``pretrain``) and is
loaded with ``spfm.mlflow.load_model`` (see deeprock/backbones/registry.py).
The registry name is the ``<model>`` part of the log folder:

    logs/<registry>__<head>__pretrain__<fullft|freeze>__lr=<lr>__algo=<config>/<task>/<seed>/

Patch size (model_resolution) and input channels are read from the loaded
model. All registry models are pretrained at 224 x 224; inputs of other sizes
use interpolated positional embeddings (or RoPE for DINOv3).
"""

from typing import Dict, Tuple

import torch

from deeprock.backbones.registry import RegistryBackbone, registry_adapter, registry_entry, registry_models
from eval_common import Backbone, EvalSpec

# Tasks and image sizes (the input is padded to a multiple of the model's patch size)
TASK_IMAGES: Dict[str, Tuple[int, int]] = {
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


def registry_spec(pretrain: str) -> EvalSpec:
    """EvalSpec for the models of family `pretrain` (dinov2, dinov3, ncs, sfm)."""
    models = registry_models(pretrain)
    if not models:
        raise ValueError(f"No model of family {pretrain!r} in models_registry.csv")

    def add_args(parser):
        parser.add_argument("--model", "-m", choices=models, default=models[0],
                            help=f"{pretrain} model, registry name from models_registry.csv (default: {models[0]})")

    def build_backbone(task, img_size, args) -> Backbone:
        if args.random:
            raise ValueError("--random is not supported for MLflow registry models (pretrained only)")
        module = RegistryBackbone(registry=args.model)
        print(module.describe())
        entry = registry_entry(args.model)
        return Backbone(
            module=module,
            config={
                "class_path": "deeprock.backbones.registry.RegistryBackbone",
                "init_args": {"registry": args.model},
            },
            adapter=registry_adapter,
            weights=f"mlflow:{args.model}",
            # inputs padded to a multiple of the patch size, grayscale repeated
            # to the model's input channels
            benchmark_kwargs={"model_resolution": module.patch_size, "channels": module.num_channels},
        )

    return EvalSpec(
        prefix=lambda args: args.model,
        task_images=dict(TASK_IMAGES),
        prediction_heads=["linear", "mlp", "pup", "linear-regression", "mlp-regression"],
        build_backbone=build_backbone,
        benchmark_kwargs=dict(
            optimizer=torch.optim.Adam,
            model_resolution=16,   # replaced by the model's patch size
            channels=1,            # replaced by the model's input channels
        ),
        logs_root={"regular": "logs", "fewshot": f"logs_fewshot_{pretrain}"},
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
