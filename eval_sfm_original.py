"""SFM ViT-B/16 / ViT-L/16 evaluation with the original implementation (not the
MLflow registry): the SFM ViT is built for each task's image size and the
pretrained weights are loaded from SFM_CHECKPOINTS (positional embedding
interpolated to the task's grid), as eval_sfm.py did before the registry.

    python eval_sfm_original.py --vit b --eval regular  [--algorithm_config erm_fixed] ...
    python eval_sfm_original.py --vit l --eval fewshot  [--subset_type random binary_tree] ...

Log folder <model> part: sfm_original-<vit> (e.g. sfm_original-b). For the
registry SFM models use eval_sfm.py. The SFM model code lives in
deeprock/backbones/sfm.py. See eval_common.py for the log folder layout. Run
with --help for all options.
"""

import os

import torch

from deeprock.backbones.sfm import SFM_CHECKPOINTS, instantiate, sfm_vit_adapter
from eval_common import Backbone, EvalSpec, main
from eval_registry import TASK_IMAGES


def add_args(parser):
    parser.add_argument("--vit", "-v", choices=sorted(SFM_CHECKPOINTS), default="b", help="SFM ViT size (default: b)")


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
    prefix=lambda args: f"sfm_original-{args.vit}",
    task_images=dict(TASK_IMAGES),
    prediction_heads=["linear", "mlp", "pup", "linear-regression", "mlp-regression"],
    build_backbone=build_backbone,
    benchmark_kwargs=dict(
        optimizer=torch.optim.Adam,
        model_resolution=16,  # SFM ViTs use patch_size = 16, so input dimensions MUST be divisible by 16
        channels=1,
    ),
    logs_root={"regular": "logs", "fewshot": "logs_fewshot_sfm_original"},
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
