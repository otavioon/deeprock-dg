import argparse
import copy
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn
import yaml
from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone

from deeprock.main import TASKS, benchmark
from deeprock.metadata import build_experiment_metadata

task_images = {
    "facies:aicrowd_seamai": (1008, 592),
    # "binary_channel_identification:cigChannel": (256, 256),
    # "channel_identification:cigChannel": (256, 256),
    # "faults:thebe": (96, 96),
    # "salt:tgs": (112, 112),
    # "seismic_attribute_computation:F3:envelope": (256, 704),
    # "seismic_attribute_computation:F3:semblance": (256, 704),
    # "super_resolution:seismic_super_resolution": (128, 128),
}

DEFAULT_ALGORITHM_CONFIG = "erm_default"
ALGORITHM_CONFIGS_FILE = Path(__file__).resolve().parent / "algorithm_configs.yaml"
with open(ALGORITHM_CONFIGS_FILE, "r", encoding="utf-8") as f:
    valid_algorithm_configs = yaml.safe_load(f)

BACKBONE_CKPT = "/tatu/unicamp_spfm/pretrain_weights/resnet50/deeplabv3_resnet50_coco-cd0a2569.pth"
DATA_DIR = "/tatu/unicamp_spfm/datasets/DeepRock"
BSDS_PATH = "/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/.cache/an_pybsds500/CNNforFaultInterpretation/py-bsds500"
NO_NORM_TASKS = [
    "seismic_attribute_computation:F3:envelope",
    "seismic_attribute_computation:F3:semblance",
    "super_resolution:seismic_super_resolution",
]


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


def get_algorithm_config(name: str):
    config = valid_algorithm_configs[name]
    return config["algorithm"], dict(config.get("algorithm_kwargs") or {})


def get_logs_dir(args) -> str:
    lr_str = "" if args.lr == 1e-4 else f"_lr={args.lr}"
    # The default ERM config keeps the pre-algorithm-API folder name, so
    # existing ERM results are reused/compared as is.
    algo_str = (
        ""
        if args.algorithm_config == DEFAULT_ALGORITHM_CONFIG
        else f"_algo={args.algorithm_config}"
    )
    return os.path.join(
        "logs",
        f"deeplab_{args.prediction_head}_{'random' if args.random else 'pretrain'}_{'freeze' if args.freeze else 'fullft'}{lr_str}{algo_str}",
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prediction-head",
        "-p",
        choices=["linear", "mlp", "aspp", "linear-regression", "mlp-regression"],
        default="linear-regression",
    )
    parser.add_argument("--random", "-r", action="store_true")
    parser.add_argument("--freeze", "-f", action="store_true")
    parser.add_argument("--seed", "-s", type=int, default=0)
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(task_images.keys()),
        default=None,
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--stages",
        default="train+evaluate",
        choices=["train", "evaluate", "train+evaluate"],
    )
    parser.add_argument(
        "--algorithm_config",
        "--algorithm-config",
        "-a",
        dest="algorithm_config",
        choices=list(valid_algorithm_configs.keys()),
        default=DEFAULT_ALGORITHM_CONFIG,
        help=f"Algorithm config name from {ALGORITHM_CONFIGS_FILE.name}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logs_dir = get_logs_dir(args)
    algorithm, algorithm_kwargs = get_algorithm_config(args.algorithm_config)

    tasks_to_run = args.tasks
    if tasks_to_run is None:
        tasks_to_run = list(task_images.keys())

    print(f"The following tasks will be executed (in order): {tasks_to_run}")

    failed = []
    for task in tasks_to_run:
        try:
            print(
                f"**Running {task} with DeepLabV3 + {args.prediction_head} head"
                f"\n\talgorithm_config: {args.algorithm_config} ({algorithm}, {algorithm_kwargs})"
                f"\n\tfreeze_backbone: {args.freeze}\n\tseed: {args.seed}"
                f"\n\trandom: {args.random}\n\tLog dir {logs_dir}"
            )
            backbone = instantiate(random=args.random)
            norm = None if task in NO_NORM_TASKS else "znorm"
            # Task defaults (batch sizes, dataset) are copied before
            # benchmark() runs, as it updates them in place.
            task_defaults = copy.deepcopy(TASKS[task][1])

            benchmark_kwargs: Dict[str, Any] = dict(
                backbone=backbone,
                task=task,
                data_dir=DATA_DIR,
                logs_dir=logs_dir,
                algorithm=algorithm,
                algorithm_kwargs=algorithm_kwargs,
                prediction_head=args.prediction_head.replace("-regression", ""),
                epochs=100,
                learning_rate=args.lr,
                optimizer=torch.optim.Adam,
                model_resolution=8,  # is it 8 or 16?
                channels=3,
                accelerator="gpu",
                freeze_backbone=args.freeze,
                norm=norm,
                # use small prediction head (smaller output) and interpolate image to original size (input)
                enforce_interpolation=False if "regression" in args.prediction_head else True,
                execution_id=args.seed,
                progress_bar_refresh_rate=None,
                skip_completed=False,
                stages=args.stages,
                bsds_path=BSDS_PATH,
            )

            # Like deeprock/cli.py: only (over)write config.yaml when training,
            # so evaluation-only runs keep the training config.
            experiment_metadata = None
            if "train" in args.stages:
                experiment_metadata = build_experiment_metadata(
                    benchmark_kwargs,
                    extra={
                        "script": Path(__file__).name,
                        "script_args": vars(args),
                        "algorithm_config": {
                            "name": args.algorithm_config,
                            "file": ALGORITHM_CONFIGS_FILE,
                            **valid_algorithm_configs[args.algorithm_config],
                        },
                        "backbone": {
                            "class_path": "minerva.models.nets.image.deeplabv3.DeepLabV3Backbone",
                            "init_args": {"pretrained": False},
                            "weights": None if args.random else BACKBONE_CKPT,
                        },
                        "task_defaults": task_defaults,
                    },
                )

            benchmark(**benchmark_kwargs, experiment_metadata=experiment_metadata)

            print("-" * 80)
            print()
        except Exception:
            failed.append(task)
            print(f"Error executing experiment to log_dir: {logs_dir} (task={task})")
            traceback.print_exc()
            print("-" * 80)
            print()

    if failed:
        print(f"{len(failed)} task(s) failed: {failed}")
        sys.exit(1)
    print("All jobs evaluated!")


if __name__ == "__main__":
    main()
