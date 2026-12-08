"""Helpers to build the `experiment_metadata` string that `benchmark()` saves
as `<logs_dir>/<task>/<execution_id>/config.yaml`.

`deeprock/cli.py` builds it with jsonargparse. These helpers do the same for
plain Python scripts that call `benchmark()` directly (e.g. eval_deeplab.py).
"""

import inspect
import os
import re
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path, PurePath
from typing import Any, Dict, Optional

import yaml
from torch import nn

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _qualname(obj: Any) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


def to_serializable(value: Any) -> Any:
    """Convert a value into something `yaml.safe_dump` can write."""
    if value is None:
        return None
    # Cast subclasses (e.g. torch.__version__ is a TorchVersion(str), enums,
    # numpy bools) to plain builtins: yaml.safe_dump rejects subclasses.
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, PurePath):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_serializable(v) for v in value]
    if isinstance(value, nn.Module):
        return {"class_path": _qualname(type(value))}
    if inspect.isclass(value) or inspect.isfunction(value):
        return _qualname(value)
    if getattr(value, "ndim", None) == 0 and hasattr(value, "item"):
        return to_serializable(value.item())  # numpy/torch scalars
    return repr(value)


def _git_info() -> Dict[str, Any]:
    def run(*cmd: str) -> Optional[str]:
        try:
            out = subprocess.run(
                ["git", *cmd],
                cwd=_REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
    }


def build_experiment_metadata(
    benchmark_kwargs: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Return a YAML string with the full experiment configuration.

    Parameters
    ----------
    benchmark_kwargs : dict
        Every keyword argument passed to `benchmark()`. Objects (backbone,
        optimizer class, ...) are written as their class path; describe them
        in more detail via `extra` if needed.
    extra : dict, optional
        Extra script-level configuration (backbone weights, algorithm config
        name, CLI args, ...). Written as top-level keys.
    """
    config: Dict[str, Any] = {
        "benchmark": to_serializable(
            {k: v for k, v in benchmark_kwargs.items() if k != "experiment_metadata"}
        ),
    }
    if extra:
        config.update(to_serializable(extra))
    config["run_info"] = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join(sys.argv),
        "hostname": socket.gethostname(),
        "git": _git_info(),
    }
    return yaml.safe_dump(config, sort_keys=False, default_flow_style=False)


def _count_params(module: Any) -> Dict[str, int]:
    if not isinstance(module, nn.Module):
        return {}
    params = list(module.parameters())
    return {
        "total": sum(p.numel() for p in params),
        "trainable": sum(p.numel() for p in params if p.requires_grad),
    }


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def _shape(x: Any) -> Any:
    shape = getattr(x, "shape", None)
    return list(shape) if shape is not None else None


def _datamodule_info(datamodule: Any) -> Dict[str, Any]:
    dm = datamodule
    train_ds = getattr(dm, "train_dataset", None)
    val_ds = getattr(dm, "val_dataset", None)
    test_ds = getattr(dm, "test_dataset", None)
    batch_size = getattr(dm, "batch_size", None)
    drop_last = getattr(dm, "drop_last_train", None)
    num_train = _safe(lambda: len(train_ds))
    train_batches = None
    if num_train is not None and batch_size:
        train_batches = (
            num_train // batch_size if drop_last else -(-num_train // batch_size)
        )
    sample = _safe(lambda: train_ds[0])
    attrs = [
        "dataset", "partition", "batch_size", "eval_batch_size", "crop_size",
        "model_resolution", "norm", "domain_norm", "channels", "seed",
        "drop_last_train", "num_domains", "train_subset_type",
        "train_subset_size", "train_subset_kwargs",
    ]
    info: Dict[str, Any] = {"class_path": _qualname(type(dm))}
    info.update({a: getattr(dm, a, None) for a in attrs})
    info.update(
        {
            # Same rule as DeepRockDataModule.val_dataloader
            "val_batch_size": _safe(
                lambda: batch_size if val_ds.crop_size is None else 1
            ),
            "out_channels": _safe(lambda: dm.out_channels),
            "output_shape": _safe(lambda: dm.output_shape),
            "num_train_samples": num_train,
            "num_val_samples": _safe(lambda: len(val_ds)),
            "num_test_samples": _safe(lambda: len(test_ds)),
            "train_batches_per_epoch": train_batches,
            "train_input_shape": _safe(lambda: _shape(sample[0])),
            "train_label_shape": _safe(lambda: _shape(sample[1])),
        }
    )
    return info


def _environment_info() -> Dict[str, Any]:
    import platform

    import torch

    info: Dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "lightning": _safe(lambda: __import__("lightning").__version__),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda_version"] = torch.version.cuda
        info["gpus"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    return info


# Variables whose name contains one of these words have their value masked
_SECRET_NAME = re.compile(r"SECRET|PASSW|TOKEN|KEY|CREDENTIAL|AUTH|PRIVATE|COOKIE|SESSION", re.IGNORECASE)
_URL_USERINFO = re.compile(r"(://)[^/@\s]+@")


def environment_variables() -> Dict[str, str]:
    """The process environment variables, sorted, with secrets masked: values
    of variables named like *SECRET*, *PASSWORD*, *TOKEN*, *KEY*, ... become
    "***", and credentials in URLs (scheme://user:pass@host) become ***@."""
    out = {}
    for name in sorted(os.environ):
        value = os.environ[name]
        if _SECRET_NAME.search(name):
            value = "***" if value else value
        else:
            value = _URL_USERINFO.sub(r"\1***@", value)
        out[name] = value
    return out


def datamodule_info(datamodule: Any) -> Dict[str, Any]:
    """Public alias of the datamodule section of run_info.yaml (recomputed
    with the datamodule's current values, e.g. after a batch size search)."""
    return _datamodule_info(datamodule)


def loop_info(trainer: Any) -> Dict[str, Any]:
    """Batch/step counts of a Lightning Trainer once its dataloaders are set up
    (e.g. at on_train_start): batches per epoch, validation schedule and the
    total number of training steps."""
    def num(v):
        if v is None:
            return None
        if isinstance(v, (list, tuple)):
            return [num(x) for x in v]
        try:
            f = float(v)
        except (TypeError, ValueError):
            return str(v)
        return None if f == float("inf") else (int(f) if f.is_integer() else f)

    max_steps = _safe(lambda: trainer.max_steps)
    max_epochs = _safe(lambda: trainer.max_epochs)
    train_batches = num(_safe(lambda: trainer.num_training_batches))
    val_check_batch = num(_safe(lambda: trainer.val_check_batch))
    total_steps = num(_safe(lambda: trainer.estimated_stepping_batches))
    check_every_n_epoch = _safe(lambda: trainer.check_val_every_n_epoch)
    if check_every_n_epoch is None and val_check_batch:
        validations = total_steps // val_check_batch if total_steps else None
    elif check_every_n_epoch and max_epochs and max_epochs > 0:
        validations = max_epochs // check_every_n_epoch
    else:
        validations = None
    return {
        "max_epochs": max_epochs if max_epochs is not None and max_epochs >= 0 else None,
        "max_steps": max_steps if max_steps is not None and max_steps >= 0 else None,
        "train_batches_per_epoch": train_batches,
        "val_batches": num(_safe(lambda: trainer.num_val_batches)),  # one per validation dataloader (val[, test])
        "total_training_steps": total_steps,
        "epochs_planned": (
            -(-total_steps // train_batches) if total_steps and train_batches else max_epochs
        ),
        "validation_every_n_epochs": check_every_n_epoch,
        "validation_every_n_steps": val_check_batch if check_every_n_epoch is None else None,
        "validations_planned": validations,
        # as given to Lightning: a float is a fraction (1.0 = all), an int a count
        "limit_train_batches": _safe(lambda: trainer.limit_train_batches),
        "limit_val_batches": _safe(lambda: trainer.limit_val_batches),
        "precision": str(_safe(lambda: trainer.precision)),
        "devices": num(_safe(lambda: trainer.num_devices)),
        "world_size": num(_safe(lambda: trainer.world_size)),
    }


def update_run_info(path, updates: Dict[str, Any]) -> None:
    """Add/replace top-level sections of an existing run_info.yaml (e.g. values
    only known after training, such as the batch size found). Never raises."""
    try:
        path = Path(path)
        info = yaml.safe_load(path.read_text()) if path.exists() else {}
        info = info or {}
        info.update(to_serializable(updates))
        path.write_text(yaml.safe_dump(info, sort_keys=False, default_flow_style=False))
        print(f"Run info updated: {path} ({', '.join(updates)})")
    except Exception as e:
        print(f"WARNING: could not update run info {path}: {e!r}")


def build_run_info(
    task: str,
    deeprock_task: Any,
    model: Any,
    algorithm_module: Any,
    training: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """YAML with values resolved at runtime by `benchmark()` (task defaults,
    datamodule batch sizes, dataset sizes, shapes, parameter counts, ...),
    complementing `config.yaml` (which only holds the given arguments)."""
    info: Dict[str, Any] = {
        "task": {
            "name": task,
            "class_path": _qualname(type(deeprock_task)),
            "task_type": getattr(deeprock_task, "task_type", None),
            "num_domains": getattr(deeprock_task, "num_domains", None),
            "default_metric": getattr(deeprock_task, "default_metric", None),
            "fast_mode": getattr(deeprock_task, "fast_mode", None),
            "loss": _safe(lambda: _qualname(type(deeprock_task.loss))),
            "test_metrics": _safe(lambda: list(deeprock_task.test_metrics or {})),
        },
        "datamodule": _datamodule_info(getattr(deeprock_task, "datamodule", None)),
        "model": {
            "class_path": _qualname(type(model)),
            "algorithm_class_path": _qualname(type(algorithm_module)),
            "backbone": {
                "class_path": _qualname(type(model.backbone)),
                "params": _count_params(model.backbone),
            },
            "prediction_head": {
                "class_path": _qualname(type(model.prediction_head)),
                "params": _count_params(model.prediction_head),
            },
            "adapter": to_serializable(getattr(model, "adapter", None)),
            "params": _count_params(model),
        },
        "training": training or {},
        "extra": extra or {},
        "environment": {
            **_safe(_environment_info, {}),
            "variables": _safe(environment_variables, {}),
        },
        "run_info": {
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "hostname": socket.gethostname(),
            "git": _git_info(),
        },
    }
    return yaml.safe_dump(
        to_serializable(info), sort_keys=False, default_flow_style=False
    )
