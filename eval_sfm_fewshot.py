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

from eval_sfm import instantiate, sfm_vit_adapter

task_images = {
    # "facies:aicrowd_seamai": (1008, 592),
    # "salt:tgs": (112, 112),
    "seismic_attribute_computation:F3:envelope": (256, 704),
    "seismic_attribute_computation:F3:semblance": (256, 704),
    # "super_resolution:seismic_super_resolution": (128, 128),
    # "binary_channel_identification:cigChannel": (256, 256),
    # "faults:thebe": (96, 96),
}



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--vit",
        "-v",
        choices=["b", "l"],
        default="b"
    )

    parser.add_argument(
        "--prediction-head",
        "-p",
        choices=["linear", "mlp", "pup", "linear-regression", "mlp-regression"],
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
        '--subset_type',
        nargs="+",
        required=False,
        default=["random", "binary_tree"]
    )

    args = parser.parse_args()
    tasks_to_run = args.tasks
    if tasks_to_run is None:
        tasks_to_run = list(task_images.keys())

    print(f"The following tasks will be executed (in order): {tasks_to_run}")

    with open("sizes.yaml", "r", encoding="utf-8") as f:
        task_sizes = yaml.safe_load(f)

    for task in tasks_to_run:
        if task not in task_images:
            continue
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
                    "logs_fewshot_sfm",
                    f"sfm-{args.vit}_{args.prediction_head}_{'random' if args.random else 'pretrain'}_{'freeze' if args.freeze else 'fullft'}_subset={subset_type}__{subset_name}",
                )
                if task in ["seismic_attribute_computation:F3:envelope", "seismic_attribute_computation:F3:semblance", "super_resolution:seismic_super_resolution"]:
                    norm=None
                else:
                    norm="znorm"
                print(f"**Running {task} with SFM ViT-{args.vit.upper()} + {args.prediction_head} head \n\tfreeze_backbone: {args.freeze}\n\tseed: {args.seed}\n\trandom: {args.random}\n\tsteps: {max_steps}\n\tsubset_type: {subset_type} ({subset_name})\n\tLog dir: {logs_dir}\n\t Norm {norm}")
                backbone = instantiate(
                    img_size=img_size,
                    is_vit_B=args.vit == "b",
                    random=args.random,
                )
                
                benchmark(
                    backbone=backbone,
                    task=task,
                    data_dir="/tatu/unicamp_spfm/datasets/DeepRock",
                    logs_dir=logs_dir,
                    prediction_head=args.prediction_head.replace("-regression", ""),
                    backbone_adapter = sfm_vit_adapter,
                    max_steps = max_steps,
                    learning_rate = 1e-4,
                    optimizer= torch.optim.Adam,
                    model_resolution=16, # SFM ViTs use patch_size = 16, so input dimensions MUST be divisible by 16
                    channels=1,
                    accelerator="gpu",
                    freeze_backbone=args.freeze,
                    norm=norm, # SFM works better with per instance Z-normalization
                    enforce_interpolation=False if "regression" in args.prediction_head  else True, # use small prediction head (smaller output) and interpolate image to original size (input)
                    execution_id=args.seed,
                    progress_bar_refresh_rate=50,
                    subset_type=subset_type,
                    subset_size=num_samples,
                    drop_last_train=False,
                    skip_completed=False,
                    stages="train+evaluate",
                    bsds_path="/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/.cache/an_pybsds500/CNNforFaultInterpretation/py-bsds500",
                )

                print("-" * 80)
                print()