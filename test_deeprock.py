import argparse
import json
from pathlib import Path

import torch
from minerva.models.nets.image.deeplabv3 import DeepLabV3Backbone

from deeprock.main import ALGORITHMS, PREDICTION_HEADS, TASKS, benchmark


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a DeepRock benchmark with a DeepLabV3 backbone.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # What to run
    parser.add_argument("--task", default="salt:tgs", choices=list(TASKS), help="Task to benchmark")
    parser.add_argument("--algorithm", default="erm", choices=list(ALGORITHMS), help="Training algorithm")
    parser.add_argument(
        "--algorithm-kwargs",
        type=json.loads,
        default=None,
        help='Extra algorithm args as JSON, e.g. \'{"rsc_f_drop_factor": 0.33, "rsc_b_drop_factor": 0.33}\'',
    )
    parser.add_argument("--prediction-head", default="aspp", choices=list(PREDICTION_HEADS), help="Prediction head")
    parser.add_argument(
        "--stages",
        default="train+evaluate",
        choices=["train", "evaluate", "train+evaluate"],
        help="Stages to run",
    )
    # Paths
    parser.add_argument("--data-dir", type=Path, default=Path("/home/shared/deeprock_datasets/"), help="Root of deeprock datasets")
    parser.add_argument("--logs-dir", type=Path, default=Path("./logs_teste"), help="Where to save logs and checkpoints")
    # Training
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int, default=None, help="Number of epochs (default: 1 if --max-steps is not given)")
    duration.add_argument("--max-steps", type=int, default=None, help="Number of training steps")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--freeze-backbone", action=argparse.BooleanOptionalAction, default=True, help="Freeze the backbone")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the task's train batch size")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Override the task's eval batch size")
    # Data / model
    parser.add_argument("--norm", default="znorm", choices=["znorm", "clipnorm", "none"], help="Per-instance input normalization")
    parser.add_argument("--model-resolution", type=int, default=None, help="Model resolution (input is padded to a multiple of it)")
    parser.add_argument("--channels", type=int, default=3, help="Number of input channels the model expects (SFM=1, DLv3=3)")
    # Execution
    parser.add_argument("--accelerator", default="gpu", choices=["cpu", "gpu"], help="Accelerator")
    parser.add_argument("--devices", type=int, default=1, help="Number of devices")
    parser.add_argument("--execution-id", type=int, default=0, help="Execution id (also used as seed)")
    parser.add_argument("--progress-bar-refresh-rate", type=int, default=50, help="Progress bar refresh rate (steps)")
    parser.add_argument("--skip-completed", action="store_true", help="Skip stages already completed")
    parser.add_argument("--debug", action="store_true", help="Debug mode (only 10 batches per stage)")
    parser.add_argument("--fast-mode", action="store_true", help="Fast mode (single test metric, fewer checkpoints)")
    parser.add_argument("--dry-run", action="store_true", help="Only check model instantiation")
    parser.add_argument("--batch-size-finder", action=argparse.BooleanOptionalAction, default=False,
                        help="Search the largest training batch size that fits in memory before training")
    parser.add_argument("--lr-plateau", action=argparse.BooleanOptionalAction, default=False,
                        help="ReduceLROnPlateau on val_loss (factor 0.5, patience 5 validations)")

    args = parser.parse_args()
    if args.epochs is None and args.max_steps is None:
        args.epochs = 1
    if args.norm == "none":
        args.norm = None
    return args


def main():
    args = parse_args()
    backbone = DeepLabV3Backbone(pretrained=True)

    # The model is composed of backbone + adapter + prediction head. The adapter is optional and can be used to adapt the backbone features to the prediction head. If no adapter is provided, the backbone features are directly fed to the prediction head (torch.nn.Identity).
    # Thus, a forward involves: y_hat = prediction_head(backbone_adapter(backbone(x)))
    benchmark(
        backbone=backbone,
        task=args.task,                                         # The task to benchmark (check deeprock.main.TASKS)
        data_dir=args.data_dir,                                 # Root of deeprock datasets (should contain the folders for each dataset)
        logs_dir=args.logs_dir,                                 # Where to save the logs and checkpoints
        algorithm=args.algorithm,                               # Training algorithm (check deeprock.main.ALGORITHMS)
        algorithm_kwargs=args.algorithm_kwargs,                 # Extra algorithm args
        prediction_head=args.prediction_head,                   # Can be a string or a torch.nn.Module
        backbone_adapter=None,                                  # Adapts backbone features to the prediction head. If None, features are fed directly.
        epochs=args.epochs,                                     # Number of epochs (mutually exclusive with max_steps)
        max_steps=args.max_steps,                               # Number of steps (mutually exclusive with epochs)
        learning_rate=args.learning_rate,                       # Learning rate for the optimizer
        optimizer=torch.optim.Adam,                             # Optimizer class to use for training
        model_resolution=args.model_resolution,                 # Resolution of the model
        channels=args.channels,                                 # Number of channels that model expects as input (SFM=1, DLv3=3)
        freeze_backbone=args.freeze_backbone,                   # Whether to freeze the backbone during training
        norm=args.norm,                                         # Normalization applied per-instance to the input data
        batch_size=args.batch_size,                             # Override task train batch size
        eval_batch_size=args.eval_batch_size,                   # Override task eval batch size
        accelerator=args.accelerator,                           # Accelerator to use for training
        devices=args.devices,                                   # Number of accelerators to use
        execution_id=args.execution_id,                         # Execution id (seed)
        progress_bar_refresh_rate=args.progress_bar_refresh_rate,  # How often to refresh the progress bar (in steps)
        stages=args.stages,                                     # "train", "evaluate" or "train+evaluate"
        skip_completed=args.skip_completed,                     # Skip training/evaluation already completed
        debug_mode=args.debug,                                  # Limit to 10 batches per stage
        fast_mode=args.fast_mode,                               # Single test metric, fewer checkpoints
        dry_run=args.dry_run,                                   # Only check model instantiation
        batch_size_finder=args.batch_size_finder,               # Largest batch size that fits (printed + run_info.yaml)
        reduce_lr_on_plateau=args.lr_plateau,                   # ReduceLROnPlateau on val_loss
    )


if __name__ == "__main__":
    main()
