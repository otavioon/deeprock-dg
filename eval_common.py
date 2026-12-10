"""Shared runner for the eval_<backbone>.py scripts (DeepLab, SFM, ...).

One script per backbone, with `--eval regular|fewshot`:

- regular: train on the whole train set for `REGULAR_EPOCHS` epochs.
  Logs: <logs_root["regular"]>/<model_name>/<task>/<seed>/...
- fewshot: for each subset type and subset size in sizes.yaml, train for
  max_steps = (train_samples // batch_size) * 100 // 10 steps.
  Logs: <logs_root["fewshot"]>/<model_name>__subset=<type>__<size>/<task>/<seed>/...

<model_name> = <prefix>__<head>__<pretrain|random>__<fullft|freeze>__lr=<lr>__algo=<config>
(parts separated by "__", e.g. deeplab__aspp__pretrain__fullft__lr=0.001__algo=erm_fixed).
"""

import argparse
import os
import sys
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml
from torch import nn

from deeprock.cli import run_benchmark
from deeprock.main import is_training

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ALGORITHM_CONFIGS_FILE = os.path.join(SCRIPT_DIR, "algorithm_configs.yaml")
SIZES_FILE = os.path.join(SCRIPT_DIR, "sizes.yaml")
DEFAULT_ALGORITHM_CONFIG = "erm_plusplus_fixed"
DEFAULT_LR = 1e-4
REGULAR_EPOCHS = 100
EVAL_TYPES = ["regular", "fewshot"]

DATA_DIR = "/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/data"
# DATA_DIR = "/tatu/unicamp_spfm/datasets/DeepRock"
BSDS_PATH = "/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/.cache/an_pybsds500/CNNforFaultInterpretation/py-bsds500"
NO_NORM_TASKS = [
    "seismic_attribute_computation:F3:envelope",
    "seismic_attribute_computation:F3:semblance",
    "super_resolution:seismic_super_resolution",
]

# Keys an experiment config (algorithm_configs.yaml) may set. Training options
# missing from a config take TRAINING_OPTION_DEFAULTS; the --[no-]batch-size-finder
# / --[no-]lr-plateau flags override both.
TRAINING_OPTION_DEFAULTS: Dict[str, Any] = {
    "batch_size_finder": True,
    "batch_size_finder_kwargs": {},
    "reduce_lr_on_plateau": True,
    "reduce_lr_on_plateau_kwargs": {},
}
CONFIG_KEYS = {"algorithm", "algorithm_kwargs", *TRAINING_OPTION_DEFAULTS}


def load_algorithm_configs(path: str) -> Dict[str, Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        configs = yaml.safe_load(f) or {}
    for name, cfg in configs.items():
        if not isinstance(cfg, dict) or "algorithm" not in cfg:
            raise ValueError(f"{path}: config '{name}' must be a mapping with an 'algorithm' key")
        unknown = set(cfg) - CONFIG_KEYS
        if unknown:
            raise ValueError(f"{path}: config '{name}' has unknown keys {sorted(unknown)} (allowed: {sorted(CONFIG_KEYS)})")
        for key in ("batch_size_finder", "reduce_lr_on_plateau"):
            if key in cfg and not isinstance(cfg[key], bool):
                raise ValueError(f"{path}: config '{name}': {key} must be true or false")
    return configs


VALID_ALGORITHM_CONFIGS: Dict[str, Dict[str, Any]] = load_algorithm_configs(ALGORITHM_CONFIGS_FILE)


def training_options(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """benchmark() training options: from the config, unless overridden on the command line."""
    options = {key: config.get(key, default) for key, default in TRAINING_OPTION_DEFAULTS.items()}
    options["batch_size_finder_kwargs"] = dict(options["batch_size_finder_kwargs"] or {})
    options["reduce_lr_on_plateau_kwargs"] = dict(options["reduce_lr_on_plateau_kwargs"] or {})
    if args.batch_size_finder is not None:
        options["batch_size_finder"] = args.batch_size_finder
    if args.lr_plateau is not None:
        options["reduce_lr_on_plateau"] = args.lr_plateau
    return options


@dataclass
class Backbone:
    """What `EvalSpec.build_backbone` returns for one experiment."""

    module: nn.Module
    # class_path/init_args description saved in config.yaml
    config: Dict[str, Any]
    adapter: Optional[Callable] = None
    weights: Optional[str] = None  # pretrained weights path (None = random)
    # benchmark() arguments that depend on the loaded model (e.g. channels,
    # model_resolution read from its config); they override the spec's
    benchmark_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalSpec:
    """Backbone-specific part of an evaluation script."""

    # Log folder prefix, e.g. "deeplab" or "sfm-b" (may depend on args)
    prefix: Callable[[argparse.Namespace], str]
    task_images: Dict[str, Tuple[int, int]]
    prediction_heads: List[str]
    # (task, img_size, args) -> Backbone
    build_backbone: Callable[[str, Tuple[int, int], argparse.Namespace], Backbone]
    # Fixed benchmark() args (model_resolution, channels, ...)
    benchmark_kwargs: Dict[str, Any]
    # Per eval type: logs root and benchmark()/CLI defaults
    logs_root: Dict[str, str] = field(
        default_factory=lambda: {"regular": "logs", "fewshot": "logs_fewshot"}
    )
    eval_defaults: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    add_args: Optional[Callable[[argparse.ArgumentParser], None]] = None
    # Per-task benchmark() overrides, e.g. {"facies:f3": {"model_resolution": None}};
    # applied last, so they win over every other kwargs source
    task_benchmark_kwargs: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def build_parser(spec: EvalSpec) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--eval",
        "-e",
        dest="eval_type",
        choices=EVAL_TYPES,
        default="regular",
        help="Evaluation type",
    )
    parser.add_argument(
        "--prediction-head",
        "-p",
        choices=spec.prediction_heads,
        default=None,
        help="Prediction head (default: linear-regression for regular, linear for fewshot)",
    )
    parser.add_argument("--random", "-r", action="store_true", help="Random (not pretrained) backbone")
    parser.add_argument("--freeze", "-f", action="store_true", help="Freeze the backbone")
    parser.add_argument("--seed", "-s", type=int, default=0)
    parser.add_argument("--tasks", nargs="+", choices=list(spec.task_images), default=None)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument(
        "--algorithm_config",
        "--algorithm-config",
        "-a",
        dest="algorithm_config",
        choices=list(VALID_ALGORITHM_CONFIGS),
        default=DEFAULT_ALGORITHM_CONFIG,
        help=f"Algorithm config from {os.path.basename(ALGORITHM_CONFIGS_FILE)}",
    )
    parser.add_argument(
        "--stages",
        choices=["train", "evaluate", "train+evaluate"],
        default=None,
        help="Stages to run (default depends on the backbone/eval type)",
    )
    parser.add_argument(
        "--skip-completed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip completed stages (default depends on the backbone/eval type)",
    )
    parser.add_argument(
        "--skip-running",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip runs that are training: TRAIN_START and no TRAIN_DONE (a run that crashed "
        "during training looks the same and is skipped too). Default: off",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume an interrupted training (TRAIN_START, no TRAIN_DONE) from its "
        "checkpoints/last.ckpt instead of starting over (default: on; --no-resume to restart)",
    )
    parser.add_argument(
        "--batch-size-finder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Search the largest training batch size that fits in memory before training "
        "(default: the algorithm config's batch_size_finder, or on)",
    )
    parser.add_argument(
        "--lr-plateau",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ReduceLROnPlateau on val_loss "
        "(default: the algorithm config's reduce_lr_on_plateau, or on)",
    )
    parser.add_argument(
        "--progress-bar-refresh-rate",
        type=int,
        default=None,
        help="Progress bar refresh rate in steps; 0 disables it "
        "(default depends on the eval type: regular=20, fewshot=50)",
    )
    parser.add_argument(
        "--subset_type",
        "--subset-type",
        dest="subset_type",
        nargs="+",
        default=["random", "binary_tree"],
        help="(fewshot only) subset types",
    )
    if spec.add_args is not None:
        spec.add_args(parser)
    return parser


def parse_args(spec: EvalSpec, argv: Optional[List[str]] = None) -> argparse.Namespace:
    args = build_parser(spec).parse_args(argv)
    defaults = {
        "prediction_head": "linear-regression" if args.eval_type == "regular" else "linear",
        "stages": "train+evaluate",
        "skip_completed": False,
        **spec.eval_defaults.get(args.eval_type, {}),
    }
    for name in ("prediction_head", "stages", "skip_completed"):
        if getattr(args, name) is None:
            setattr(args, name, defaults[name])
    return args


def model_name(spec: EvalSpec, args: argparse.Namespace) -> str:
    # "__" separates the parts (names may contain "_"); the learning rate and
    # the algorithm config (whose options decide the run) are always included
    return "__".join([
        spec.prefix(args),
        args.prediction_head,
        "random" if args.random else "pretrain",
        "freeze" if args.freeze else "fullft",
        f"lr={args.lr}",
        f"algo={args.algorithm_config}",
    ])


def experiments(spec: EvalSpec, args: argparse.Namespace):
    """Yield (task, logs_dir, benchmark kwargs, extra run metadata)."""
    name = model_name(spec, args)
    logs_root = spec.logs_root[args.eval_type]
    tasks = args.tasks or list(spec.task_images)

    if args.eval_type == "regular":
        for task in tasks:
            yield task, os.path.join(logs_root, name), {"epochs": REGULAR_EPOCHS}, {}
        return

    with open(SIZES_FILE, "r", encoding="utf-8") as f:
        task_sizes = yaml.safe_load(f)
    for task in tasks:
        records = [t for t in task_sizes if t["dataset"] == task]
        if not records:
            raise ValueError(f"Task {task} not found in {SIZES_FILE}")
        record = records[0]
        batch_size = record["batch_size"]
        train_samples = record["train_samples"]
        max_steps = ((train_samples // batch_size) * 100) // 10
        for subset_type in args.subset_type:
            for size_dict in record["data_sizes"]:
                subset_name = size_dict["name"]
                num_samples = size_dict["num_samples"]
                logs_dir = os.path.join(logs_root, f"{name}__subset={subset_type}__{subset_name}")
                kwargs = {
                    "max_steps": max_steps,
                    "subset_type": subset_type,
                    "subset_size": num_samples,
                }
                meta = {
                    "fewshot": {
                        "subset_type": subset_type,
                        "subset_name": subset_name,
                        "num_samples": num_samples,
                        "sizes_file": SIZES_FILE,
                        "sizes_record_batch_size": batch_size,
                        "sizes_record_train_samples": train_samples,
                        "max_steps_rule": "(train_samples // batch_size) * 100 // 10",
                    }
                }
                yield task, logs_dir, kwargs, meta


def run(spec: EvalSpec, script: str, argv: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """Run the experiments of `argv` (default: sys.argv). Returns the failed
    ones: [{"task", "logs_dir", "error"}] (error = last line of the exception)."""
    args = parse_args(spec, argv)
    algorithm_config = VALID_ALGORITHM_CONFIGS[args.algorithm_config]
    algorithm = algorithm_config["algorithm"]
    algorithm_kwargs = dict(algorithm_config.get("algorithm_kwargs") or {})
    options = training_options(algorithm_config, args)
    eval_defaults = {
        k: v
        for k, v in spec.eval_defaults.get(args.eval_type, {}).items()
        if k not in ("prediction_head", "stages", "skip_completed")
    }
    if args.progress_bar_refresh_rate is not None:
        eval_defaults["progress_bar_refresh_rate"] = args.progress_bar_refresh_rate or None

    print(f"Arguments: {vars(args)}")
    print(f"The following tasks will be executed (in order): {args.tasks or list(spec.task_images)}")

    failed = []
    for task, logs_dir, exp_kwargs, exp_meta in experiments(spec, args):
        try:
            norm = None if task in NO_NORM_TASKS else "znorm"
            print(
                f"**Running {task} ({args.eval_type}) with {spec.prefix(args)} + {args.prediction_head} head"
                f"\n\talgorithm_config: {args.algorithm_config} ({algorithm}, {algorithm_kwargs})"
                f"\n\tbatch_size_finder: {options['batch_size_finder']} {options['batch_size_finder_kwargs'] or ''}"
                f"\n\treduce_lr_on_plateau: {options['reduce_lr_on_plateau']} {options['reduce_lr_on_plateau_kwargs'] or ''}"
                f"\n\tfreeze_backbone: {args.freeze}\n\tseed: {args.seed}\n\trandom: {args.random}"
                f"\n\tnorm: {norm}\n\t{exp_kwargs}\n\tLog dir: {logs_dir}"
            )
            if args.skip_running:
                # checked again by benchmark(); here it avoids building the backbone
                run_dir = os.path.join(logs_dir, *task.lower().split(":"), str(args.seed))
                if is_training(run_dir):
                    print(f"\tSkipping: {run_dir} is training (TRAIN_START, no TRAIN_DONE)")
                    continue
            backbone = spec.build_backbone(task, spec.task_images[task], args)

            # config.yaml: every benchmark() argument (jsonargparse format).
            # run_info.yaml: run_metadata + runtime-resolved values.
            run_benchmark(
                backbone=backbone.module,
                backbone_config=backbone.config,
                task=task,
                data_dir=DATA_DIR,
                logs_dir=logs_dir,
                algorithm=algorithm,
                algorithm_kwargs=algorithm_kwargs,
                prediction_head=args.prediction_head.replace("-regression", ""),
                backbone_adapter=backbone.adapter,
                learning_rate=args.lr,
                accelerator="gpu",
                freeze_backbone=args.freeze,
                norm=norm,
                # use small prediction head (smaller output) and interpolate image to original size (input)
                enforce_interpolation=False if "regression" in args.prediction_head else True,
                execution_id=args.seed,
                skip_completed=args.skip_completed,
                skip_running=args.skip_running,
                resume=args.resume,
                stages=args.stages,
                bsds_path=BSDS_PATH,
                **options,
                run_metadata={
                    "script": script,
                    "script_args": vars(args),
                    "eval_type": args.eval_type,
                    "algorithm_config": {
                        "name": args.algorithm_config,
                        "file": ALGORITHM_CONFIGS_FILE,
                        **algorithm_config,
                    },
                    "training_options": options,
                    "backbone_weights": backbone.weights,
                    **exp_meta,
                },
                **{
                    **spec.benchmark_kwargs,
                    **backbone.benchmark_kwargs,
                    **eval_defaults,
                    **exp_kwargs,
                    **spec.task_benchmark_kwargs.get(task, {}),
                },
            )
            print("-" * 80)
            print()
        except Exception as exc:
            failed.append({"task": task, "logs_dir": logs_dir, "error": f"{type(exc).__name__}: {exc}".strip()})
            print(f"Error executing experiment to log_dir: {logs_dir} (task={task})")
            traceback.print_exc()
            print("-" * 80)
            print()

    if failed:
        print(f"{len(failed)} experiment(s) failed:")
        for f in failed:
            print(f"\t{f['task']} -> {f['logs_dir']}: {f['error'].splitlines()[-1] if f['error'] else ''}")
    else:
        print("All jobs evaluated!")
    return failed


def main(spec: EvalSpec, script: str, argv: Optional[List[str]] = None):
    if run(spec, script, argv):
        sys.exit(1)
