from pathlib import Path, PosixPath, PurePath
from typing import Any, Dict, List, Optional

import yaml
from jsonargparse import auto_cli, capture_parser, strip_meta
from torch import nn

from deeprock.main import benchmark
from deeprock.metadata import build_experiment_metadata, to_serializable


def path_representer(dumper, data):
    return dumper.represent_str(str(data))


yaml.add_representer(Path, path_representer)
yaml.add_representer(PosixPath, path_representer)


def get_parser():
    return capture_parser(
        lambda: auto_cli(benchmark, as_positional=False, fail_untyped=True)
    )


def _class_path(obj: Any) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def dump_benchmark_config(
    backbone: nn.Module,
    backbone_config: Optional[Dict[str, Any]] = None,
    prediction_head_config: Optional[Dict[str, Any]] = None,
    **benchmark_kwargs: Any,
) -> str:
    """Build the `experiment_metadata` (config.yaml) for a `benchmark()` call
    made from Python, in the same format as `deeprock.cli` (it can be passed
    back to it with `--config`).

    Objects can't be dumped by jsonargparse, so they are described as
    `class_path`/`init_args` dicts: `backbone_config` (default: only the
    backbone class path) and `prediction_head_config` (when the prediction
    head is a module). Weights loaded into the backbone are not part of this
    config; record them in `run_metadata`.
    """
    cfg: Dict[str, Any] = {
        k: v
        for k, v in benchmark_kwargs.items()
        if k != "experiment_metadata"
    }
    cfg["backbone"] = backbone_config or {"class_path": _class_path(backbone)}
    if isinstance(cfg.get("prediction_head"), nn.Module):
        cfg["prediction_head"] = prediction_head_config or {
            "class_path": _class_path(cfg["prediction_head"])
        }
    if cfg.get("backbone_adapter") is not None:
        cfg["backbone_adapter"] = to_serializable(cfg["backbone_adapter"])
    if cfg.get("run_metadata") is not None:
        cfg["run_metadata"] = to_serializable(cfg["run_metadata"])
    cfg = {k: (str(v) if isinstance(v, PurePath) else v) for k, v in cfg.items()}

    try:
        parser = get_parser()
        args = strip_meta(parser.parse_object(cfg))
        args.pop("config", None)
        return parser.dump(args, format="parser_mode")
    except Exception as e:
        # Never fail a run because of the config dump: fall back to a plain
        # YAML (not loadable with --config, but with the same information).
        print(f"WARNING: jsonargparse could not dump the config ({e!r}). Using plain YAML.")
        return build_experiment_metadata(
            {**benchmark_kwargs, "backbone": cfg["backbone"]}
        )


def run_benchmark(
    backbone: nn.Module,
    backbone_config: Optional[Dict[str, Any]] = None,
    prediction_head_config: Optional[Dict[str, Any]] = None,
    **benchmark_kwargs: Any,
):
    """Call `benchmark()` from Python saving the full config, like `main()`.

    Same arguments as `benchmark()` (with already instantiated objects), plus
    `backbone_config`/`prediction_head_config` describing the objects for the
    saved config (see `dump_benchmark_config`). As in `main()`, config.yaml is
    only (over)written when training. `run_metadata` (a `benchmark()`
    argument) and runtime-resolved values go to run_info.yaml.
    """
    if "experiment_metadata" in benchmark_kwargs:
        raise ValueError("experiment_metadata is built by run_benchmark; do not pass it.")

    experiment_metadata = None
    if "train" in benchmark_kwargs.get("stages", "train+evaluate"):
        experiment_metadata = dump_benchmark_config(
            backbone=backbone,
            backbone_config=backbone_config,
            prediction_head_config=prediction_head_config,
            **benchmark_kwargs,
        )

    return benchmark(
        backbone=backbone,
        experiment_metadata=experiment_metadata,
        **benchmark_kwargs,
    )


def main(args: Optional[List[Any]] = None):
    parser = get_parser()
    args = parser.parse_args(args=args, with_meta=False)
    args = strip_meta(args)
    objects = parser.instantiate_classes(args).as_dict()
    objects.pop("config", None)  # Remove config if it exists

    if "train" in objects["stages"]:
        args.pop("config", None)  # Remove config from args if it exists
        objects["experiment_metadata"] = parser.dump(args, format="parser_mode")

    benchmark(**objects)

if __name__ == "__main__":
    main()
    # main(args=[
    #     "--backbone", "class_path: minerva.models.nets.image.deeplabv3.DeepLabV3Backbone",
    #     "--task", "facies:aicrowd_seamai",
    #     "--data_dir", "data/",
    #     "--logs_dir", "logs_teste",
    #     "--prediction_head", "linear",
    #     "--epochs", "1",
    #     "--learning_rate", "1e-3",
    #     "--freeze_backbone", "True",
    #     "--norm", "znorm",
    #     "--accelerator", "gpu",
    #     "--devices", "1",
    #     "--batch_size", "16",
    # ])
