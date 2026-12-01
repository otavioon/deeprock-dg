"""Helpers to build the `experiment_metadata` string that `benchmark()` saves
as `<logs_dir>/<task>/<execution_id>/config.yaml`.

`deeprock/cli.py` builds it with jsonargparse. These helpers do the same for
plain Python scripts that call `benchmark()` directly (e.g. eval_deeplab.py).
"""

import inspect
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
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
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
