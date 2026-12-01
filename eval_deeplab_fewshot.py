from deeprock.main import benchmark
import torch
import os
import yaml
import argparse

from functools import partial

from timm.layers import to_2tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm.models.vision_transformer
import torch
from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone
import yaml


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
ALGORITHM_CONFIGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "algorithm_configs.yaml")
with open(ALGORITHM_CONFIGS_FILE, "r", encoding="utf-8") as f:
    valid_algorithm_configs = yaml.safe_load(f)

def instantiate(random=False):
    model = DeepLabV3Backbone(pretrained=False)
    ckpt = '/tatu/unicamp_spfm/pretrain_weights/resnet50/deeplabv3_resnet50_coco-cd0a2569.pth'
    if not random:
        state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prediction-head",
        "-p",
        choices=["linear", "mlp", "aspp", "linear-regression", "mlp-regression"],
        default="linear"
    )

    parser.add_argument(
        "--random",
        "-r",
        action="store_true"
    )
    
    parser.add_argument(
        "--freeze",
        "-f",
        action="store_true"
    )

    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=0,
    )

    parser.add_argument(
        '--tasks',
        nargs="+",
        required=False,
        default=None
    )

    parser.add_argument(
        "--algorithm_config",
        "--algorithm-config",
        "-a",
        dest="algorithm_config",
        choices=list(valid_algorithm_configs.keys()),
        default="erm_default"
    )

    parser.add_argument(
        '--subset_type',
        nargs="+",
        required=False,
        default=["random", "binary_tree"]
    )
    parser.add_argument(
        "--lr",
        default=1e-4,
        required=None,
        type=float
    )

    parser.add_argument(
        "--stages",
        default="evaluate",
        required=False,
        choices=["train", "evaluate", "train+evaluate"]
    )

    args = parser.parse_args()
    lr_str = "" if args.lr == 1e-4 else f"_lr={args.lr}"
    # The default ERM config keeps the pre-algorithm-API folder name.
    algo_str = "" if args.algorithm_config == DEFAULT_ALGORITHM_CONFIG else f"_algo={args.algorithm_config}"
    tasks_to_run = args.tasks
    if tasks_to_run is None:
        tasks_to_run = list(task_images.keys())

    algorithm = valid_algorithm_configs[args.algorithm_config]["algorithm"]
    algorithm_kwargs = dict(valid_algorithm_configs[args.algorithm_config].get("algorithm_kwargs") or {})

    print(f"The following tasks will be executed (in order): {tasks_to_run}")

    with open("sizes.yaml", "r", encoding="utf-8") as f:
        task_sizes = yaml.safe_load(f)

    for task in tasks_to_run:
        img_size = task_images[task]
        try:
            record = [t for t in task_sizes if t["dataset"] == task][0]
        except Exception as e:
            print(f"Error obtaining task size from task: {task}")
            print(e)
            raise
        batch_size = record["batch_size"]
        total_train_samples_in_dataset =  record["train_samples"]
        max_steps = ((total_train_samples_in_dataset//batch_size) * 100) // 10 
        for subset_type in args.subset_type:
            for size_dict in record["data_sizes"]:
                subset_name = size_dict["name"]
                num_samples = size_dict["num_samples"]
                logs_dir = os.path.join(
                    "logs_fewshot",
                    f"deeplab_{args.prediction_head}_{'random' if args.random else 'pretrain'}_{'freeze' if args.freeze else 'fullft'}{lr_str}{algo_str}_subset={subset_type}__{subset_name}",
                )
                try:
                    print(f"**Running {task} with DeepLabV3 + {args.prediction_head} head \n\tfreeze_backbone: {args.freeze}\n\tseed: {args.seed}\n\trandom: {args.random}\n\tsteps: {max_steps}\n\tsubset_type: {subset_type} ({subset_name})\n\tLog dir: {logs_dir}")
                    backbone = instantiate(
                        random=args.random,
                    )
                    
                    if task in ["seismic_attribute_computation:F3:envelope", "seismic_attribute_computation:F3:semblance", "super_resolution:seismic_super_resolution"]:
                        norm=None
                    else:
                        norm="znorm"
                    benchmark(
                        backbone=backbone,
                        task=task,
                        data_dir="/tatu/unicamp_spfm/datasets/DeepRock",
                        logs_dir=logs_dir,
                        algorithm=algorithm,
                        algorithm_kwargs=algorithm_kwargs,
                        prediction_head=args.prediction_head.replace("-regression", ""),
                        backbone_adapter = None,
                        max_steps = max_steps,
                        learning_rate = args.lr,
                        optimizer= torch.optim.Adam,
                        model_resolution=8, # is it 8 or 16?
                        channels=3,
                        accelerator="gpu",
                        freeze_backbone=args.freeze,
                        norm=norm, # ?
                        enforce_interpolation=False if "regression" in args.prediction_head  else True, # use small prediction head (smaller output) and interpolate image to original size (input)
                        execution_id=args.seed,
                        progress_bar_refresh_rate=50,
                        subset_type=subset_type,
                        subset_size=num_samples,
                        drop_last_train=True,
                        skip_completed=True,
                        stages=args.stages,
                        bsds_path="/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/.cache/an_pybsds500/CNNforFaultInterpretation/py-bsds500",
                    )

                    print("-" * 80)
                    print()
                except Exception as e:
                    print(f"Error executing experiment to log_dir: {logs_dir} (task={task})")
                    print(e)
                    print("-" * 80)
                    print()