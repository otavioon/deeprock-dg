from collections import OrderedDict
from pathlib import Path
import pandas as pd
import json


def check_metrics_file(run_path: Path, task_name: str = None, dataset_name: str = None):
    ckpt_eval_files = {}
    eval_path = run_path / "evaluate"
    completed = True

    for ckpt in ["best_train", "best_val", "last"]:
        if task_name == "faults" and dataset_name == "thebe":
            # print(f"Using bsds_original.json for {task_name}/{dataset_name}/{ckpt}")
            csv_file = eval_path / ckpt / "bsds_original.json"
        else:
            csv_file = eval_path / ckpt / "metrics.csv"
        name = f"{ckpt}/path"
        if csv_file.exists():
            ckpt_eval_files[name] = csv_file
        else:
            ckpt_eval_files[name] = None
            completed = False

    return ckpt_eval_files, completed


def logs_traverse(logs_path: Path):
    for model_config_dir in logs_path.iterdir():
        if not model_config_dir.is_dir():
            continue
        model_config = model_config_dir.name
        if "regression" in model_config:
            continue
        for task_dir in model_config_dir.iterdir():
            if not task_dir.is_dir():
                continue
            task_name = task_dir.name

            for dataset_dir in task_dir.iterdir():
                if not dataset_dir.is_dir():
                    continue
                dataset_name = dataset_dir.name

                if task_name == "seismic_attribute_computation":
                    for attribute_dir in dataset_dir.iterdir():
                        if not attribute_dir.is_dir():
                            continue
                        task_name = (
                            f"seismic_attribute_computation/{attribute_dir.name}"
                        )

                        for run_dir in attribute_dir.iterdir():
                            if not run_dir.is_dir():
                                continue
                            run_name = run_dir.name
                            metric_files, completed = check_metrics_file(
                                run_dir, task_name=task_name, dataset_name=dataset_name
                            )

                            yield {
                                "model/config": model_config,
                                "task/name": task_name,
                                "dataset/name": dataset_name,
                                "run/name": run_name,
                                "run/path": run_dir,
                                "completed": completed,
                                **metric_files,
                            }

                else:
                    for run_dir in dataset_dir.iterdir():
                        if not run_dir.is_dir():
                            continue
                        run_name = run_dir.name
                        metric_files, completed = check_metrics_file(
                            run_dir, task_name=task_name, dataset_name=dataset_name
                        )
                        yield {
                            "model/config": model_config,
                            "task/name": task_name,
                            "dataset/name": dataset_name,
                            "run/name": run_name,
                            "run/path": run_dir,
                            "completed": completed,
                            **metric_files,
                        }


def get_logs(logs_path: Path):
    res = list(logs_traverse(logs_path))
    df = pd.DataFrame(res)
    return df


def bsds_parse_metrics(
    metrics_file: Path, metrics: list[str], metric_name_map: dict[str, str] = None
):
    with open(metrics_file, "r") as f:
        data = json.load(f)

    metric_values = OrderedDict()
    for m in metrics:
        if metric_name_map and m in metric_name_map:
            m_name = f"{metric_name_map[m]}"
        if m not in data:
            print(f"Key '{m}' not found in {metrics_file}")
            metric_values[m_name] = None
            continue

        metric_values[m_name] = float(data[m])

    return metric_values


def parse_metrics(
    metrics_file: Path, metrics: list[str], metric_name_map: dict[str, str] = None
):
    if metrics_file.suffix == ".json":
        return bsds_parse_metrics(metrics_file, metrics, metric_name_map)

    df = pd.read_csv(metrics_file)

    metric_values = OrderedDict()
    for m in metrics:
        if metric_name_map and m in metric_name_map:
            m_name = f"{metric_name_map[m]}"
        if m not in df.columns:
            print(f"Column '{m}' not found in {metrics_file}")
            metric_values[m_name] = None
            continue

        df_non_nan = df.dropna(subset=[m])
        if df_non_nan.empty:
            print(f"No non-NaN values found for '{m}' in {metrics_file}")
            metric_values[m_name] = None
            continue

        last_value = df_non_nan[m].iloc[-1]
        metric_values[m_name] = float(last_value)

    return metric_values


# =============================================================================
# Leaderboard (same rules as the "Leaderboard" tab of monitor_metrics.py)
#
#   runs  = find_runs(["logs", "logs_fewshot"])                 # 1. runs + status
#   runs  = filter_runs(runs, "deeplab*rsc*", status=["evaluated"])   # 2. filter
#   data  = load_all_metrics(runs)                                # 3. train/metrics.csv
#   table = pick_rows(runs, data, "min_val_loss", ["val_loss"])   # 4. one epoch per run
#   table = add_name_columns(table)                               #    model, head, ...
#   agg   = aggregate_runs(table, ["val_loss"])                   # 5. mean ± std over run_no
#
# or all at once: leaderboard(["logs"], pattern=..., metrics=[...], aggregate=True)
# =============================================================================
import math
import re
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

EVAL_CHECKPOINTS = ("best_train", "best_val", "last")
# folders a run writes into: anything below them is part of the run, never a run
RUN_SUBFOLDERS = {"train", "evaluate", "device_stats", "outputs", "checkpoints"}
STATUS_ORDER = {"training": 0, "stalled": 1, "evaluating": 2, "trained": 3, "evaluated": 4, "not_started": 5}
PathLikeList = Union[str, Path, Sequence[Union[str, Path]]]


def _as_list(paths: PathLikeList) -> List[Path]:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    return [Path(p) for p in paths]


def _mtime(path: Path) -> Optional[float]:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _stamp(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8").strip()[:40] or None
    except OSError:
        return None


def _planned(run_dir: Path) -> Dict[str, Optional[int]]:
    """Planned epochs/steps from run_info.yaml ("loop" section)."""
    out = {"planned_epochs": None, "planned_steps": None}
    try:
        text = (run_dir / "run_info.yaml").read_text(encoding="utf-8")
    except OSError:
        return out
    for key, pattern in (("planned_epochs", r"^\s+(?:epochs_planned|max_epochs):\s*(\d+)\s*$"),
                         ("planned_steps", r"^\s+total_training_steps:\s*(\d+)\s*$")):
        m = re.search(pattern, text, re.M)
        if m:
            out[key] = int(m.group(1))
    return out


# -----------------------------------------------------------------------------
# 1. Runs and their status
# -----------------------------------------------------------------------------
def run_status(run_dir: Path, stall_minutes: Optional[float] = 30, now: Optional[float] = None) -> dict:
    """Lifecycle of a run from its files (as check_status.py / the monitor):
    not_started, training, stalled (training, no output for > stall_minutes),
    trained (TRAIN_DONE), evaluating (some evaluate/<ckpt>/metrics.csv, no
    EVALUATE_DONE), evaluated (EVALUATE_DONE)."""
    run_dir = Path(run_dir)
    now = time.time() if now is None else now
    metrics_mtime = _mtime(run_dir / "train" / "metrics.csv")
    evaluated = [c for c in EVAL_CHECKPOINTS if (run_dir / "evaluate" / c / "metrics.csv").exists()]
    eval_mtimes = [m for m in (_mtime(run_dir / "evaluate" / c / "metrics.csv") for c in evaluated) if m]
    if (run_dir / "EVALUATE_DONE").exists():
        status = "evaluated"
    elif (run_dir / "TRAIN_DONE").exists():
        status = "evaluating" if evaluated else "trained"
    elif metrics_mtime is not None or (run_dir / "TRAIN_START").exists():
        status = "training"
    else:
        status = "not_started"
    activity = [m for m in [metrics_mtime, _mtime(run_dir / "TRAIN_START"),
                            *[_mtime(p) for p in (run_dir / "outputs").glob("*.log")]] if m]
    last_output = max(activity) if activity else None
    idle = None if last_output is None else max(0.0, now - last_output)
    if status == "training" and stall_minutes is not None and idle is not None and idle > stall_minutes * 60:
        status = "stalled"
    return {
        "status": status,
        "idle_s": idle,
        "last_output": pd.to_datetime(last_output, unit="s") if last_output else pd.NaT,
        "train_started": _stamp(run_dir / "TRAIN_START"),
        "train_done": _stamp(run_dir / "TRAIN_DONE"),
        "evaluate_done": _stamp(run_dir / "EVALUATE_DONE"),
        "evaluated": ",".join(evaluated),
        # an evaluation older than the training metrics it should evaluate
        "anomaly": bool(eval_mtimes and metrics_mtime and metrics_mtime > max(eval_mtimes)),
        **_planned(run_dir),
    }


def find_runs(log_dirs: PathLikeList, stall_minutes: Optional[float] = 30) -> pd.DataFrame:
    """All runs under one or several log folders: folders with their own
    train/metrics.csv (or TRAIN_START). One row per run with `run` (path
    relative to its log folder, used as the run's name), `log_dir`, `path`
    and the status columns of `run_status`."""
    rows, seen = [], set()
    now = time.time()
    for root in _as_list(log_dirs):
        if not root.is_dir():
            raise FileNotFoundError(f"Not a directory: {root}")
        candidates = {p.parent.parent for p in root.rglob("train/metrics.csv")}
        candidates |= {p.parent for p in root.rglob("TRAIN_START")}
        kept = [d for d in candidates if not any(part in RUN_SUBFOLDERS for part in d.relative_to(root).parts)]
        kept_set = set(kept)
        kept = [d for d in kept if not any(parent in kept_set for parent in d.parents)]
        for run_dir in sorted(kept):
            key = run_dir.resolve()
            if key in seen:
                continue
            seen.add(key)
            rows.append({"run": str(run_dir.relative_to(root)), "log_dir": str(root), "path": run_dir,
                         **run_status(run_dir, stall_minutes, now)})
    cols = ["run", "log_dir", "path", "status", "idle_s", "last_output", "train_started", "train_done",
            "evaluate_done", "evaluated", "anomaly", "planned_epochs", "planned_steps"]
    return pd.DataFrame(rows, columns=cols)


# -----------------------------------------------------------------------------
# 2. Filtering runs
# -----------------------------------------------------------------------------
def _glob_regex(text: str) -> "re.Pattern":
    escaped = re.sub(r"([.+^${}()|\[\]\\])", r"\\\1", text)
    return re.compile(escaped.replace("*", ".*").replace("?", "."), re.I)


def run_matcher(pattern: Optional[str], regex: bool = True):
    """Case-insensitive matcher on the run path: wildcards (* any text, ? one
    character) OR, with `regex`, a regular expression. None/empty matches all."""
    if not pattern:
        return lambda name: True
    tests = [_glob_regex(pattern)]
    if regex:
        try:
            tests.append(re.compile(pattern, re.I))
        except re.error:
            pass
    return lambda name: any(t.search(name) for t in tests)


def filter_runs(runs: pd.DataFrame, pattern: Optional[str] = None, status: Optional[Iterable[str]] = None,
                regex: bool = True, on: str = "run") -> pd.DataFrame:
    """Keep the runs whose `on` column (default: the run path) matches
    `pattern` (wildcards or regex) and whose status is in `status`
    (e.g. ["evaluated"] or ["training", "stalled"])."""
    mask = runs[on].astype(str).map(run_matcher(pattern, regex))
    if status is not None:
        status = [status] if isinstance(status, str) else list(status)
        mask &= runs["status"].isin(status)
    return runs[mask].reset_index(drop=True)


# -----------------------------------------------------------------------------
# 3. train/metrics.csv
# -----------------------------------------------------------------------------
def load_metrics(run_dir: Union[str, Path]) -> pd.DataFrame:
    """train/metrics.csv of a run as one row per epoch: each metric takes its
    value at the last step it was logged in that epoch (Lightning writes partial
    rows). Columns: epoch, step (last step of the epoch), then the metrics.
    Only train/metrics.csv is read (never evaluate/...)."""
    path = Path(run_dir) / "train" / "metrics.csv"
    if not path.exists():
        return pd.DataFrame(columns=["epoch", "step"])
    df = pd.read_csv(path)
    if df.empty or "epoch" not in df.columns:
        return pd.DataFrame(columns=["epoch", "step"])
    df = df.dropna(subset=["epoch"]).copy()
    if "step" not in df.columns:
        df["step"] = np.nan
    df = df.sort_values(["epoch", "step"], kind="stable")
    metrics = [c for c in df.columns if c not in ("epoch", "step")]
    for c in metrics:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    agg = {c: "last" for c in metrics}     # groupby "last" skips NaN: last logged value
    agg["step"] = "max"
    out = df.groupby("epoch", sort=True).agg(agg).reset_index()
    out["epoch"] = out["epoch"].astype(int)
    return out[["epoch", "step", *metrics]]


def load_all_metrics(runs: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """`load_metrics` for every run of `find_runs`, keyed by run name."""
    return {row.run: load_metrics(row.path) for row in runs.itertuples()}


# -----------------------------------------------------------------------------
# 4. One epoch per run (criterion)
# -----------------------------------------------------------------------------
Criterion = Union[str, "Callable[[pd.DataFrame], Optional[pd.Series]]"]


def normalize_criterion(criterion: Criterion) -> Criterion:
    """Criterion names accepted everywhere a criterion is:
    "last" / "last_epoch", "min_val_loss", "min_train_loss", "min_<metric>",
    "max_<metric>", or the explicit "min:<metric>" / "max:<metric>".
    A callable (epochs DataFrame -> chosen row Series or None) is a custom criterion."""
    if callable(criterion):
        return criterion
    c = str(criterion).strip()
    if c in ("last", "last_epoch"):
        return "last"
    if ":" in c:
        return c
    m = re.fullmatch(r"(min|max)_(.+)", c)
    if m:
        return f"{m.group(1)}:{m.group(2)}"
    raise ValueError(f"Invalid criterion {criterion!r}: use 'last', 'min_val_loss', 'max_<metric>', 'min:<metric>' or a function")


def criterion_label(criterion: Criterion) -> str:
    c = normalize_criterion(criterion)
    if callable(c):
        return getattr(c, "__name__", "custom")
    return "last epoch" if c == "last" else c.replace(":", " ")


def pick_epoch(epochs: pd.DataFrame, criterion: Criterion = "min_val_loss") -> Optional[pd.Series]:
    """The epoch row chosen by `criterion` (see `normalize_criterion`):
    "last", "min_val_loss", "max:<metric>", ... (ties: earliest epoch), or a
    custom function epochs -> row. None if the metric was never logged."""
    if epochs is None or epochs.empty:
        return None
    criterion = normalize_criterion(criterion)
    if callable(criterion):
        chosen = criterion(epochs)
        if chosen is None or isinstance(chosen, pd.Series):
            return chosen
        return epochs.loc[chosen]          # an index label is also accepted
    if criterion == "last":
        return epochs.iloc[-1]
    kind, _, metric = criterion.partition(":")
    if kind not in ("min", "max") or not metric:
        raise ValueError(f"Invalid criterion {criterion!r}: use 'last', 'min:<metric>' or 'max:<metric>'")
    if metric not in epochs.columns or epochs[metric].notna().sum() == 0:
        return None
    idx = epochs[metric].idxmin() if kind == "min" else epochs[metric].idxmax()
    return epochs.loc[idx]


def default_metrics(data: Dict[str, pd.DataFrame], criterion: Criterion = "min_val_loss") -> List[str]:
    """val_loss, train_loss and up to 4 test_* metrics present in the data,
    plus the criterion's metric (as the monitor's leaderboard)."""
    names = sorted({c for df in data.values() for c in df.columns if c not in ("epoch", "step")})
    picked = [m for m in ["val_loss", "train_loss"] if m in names] + [m for m in names if m.startswith("test_")][:4]
    criterion = normalize_criterion(criterion)
    crit_metric = "" if callable(criterion) else criterion.partition(":")[2]
    if crit_metric and crit_metric in names and crit_metric not in picked:
        picked.insert(0, crit_metric)
    return picked


def pick_rows(runs: pd.DataFrame, data: Dict[str, pd.DataFrame], criterion: Criterion = "min_val_loss",
              metrics: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """One row per run: status columns, current (latest) epoch, the epoch/step
    chosen by `criterion` and the values of `metrics` at that epoch."""
    metrics = list(metrics) if metrics is not None else default_metrics(data, criterion)
    rows = []
    for row in runs.itertuples():
        epochs = data.get(row.run)
        chosen = pick_epoch(epochs, criterion)
        rec = {
            "run": row.run, "log_dir": row.log_dir, "status": row.status, "anomaly": row.anomaly,
            "current_epoch": int(epochs["epoch"].iloc[-1]) if epochs is not None and not epochs.empty else None,
            "planned_epochs": row.planned_epochs, "idle_s": row.idle_s,
            "picked_epoch": int(chosen["epoch"]) if chosen is not None else None,
            "picked_step": chosen["step"] if chosen is not None else None,
        }
        for m in metrics:
            rec[m] = chosen[m] if chosen is not None and m in chosen.index else np.nan
        rows.append(rec)
    out = pd.DataFrame(rows)
    for c in ("current_epoch", "picked_epoch", "planned_epochs"):
        if c in out:
            out[c] = out[c].astype("Int64")
    out.attrs["criterion"], out.attrs["metrics"] = criterion_label(criterion), metrics
    return out


# -----------------------------------------------------------------------------
# Run name -> columns
# -----------------------------------------------------------------------------
NAME_FIELDS = ["model", "head", "pretrain", "scenario", "algo", "args", "task", "dataset", "run_no"]


def parse_run_name(name: str) -> Dict[str, str]:
    """Run path (relative to its log folder) -> name fields.

    Current format (5+ parts separated by "__"):
    <model>__<head>__<pretrain>__<scenario>__lr=<lr>__algo=<config>[__subset=<type>__<key>=<n>]/<task>/<dataset...>/<run_no>
    Older format, "_" separators (key=value parts start at "_<key>=", so
    values may contain "_"): <model>_<head>_<pretrain>_<scenario>[_<key>=<value>...]/...
    `args` holds every key=value except algo ("lr=0.001 subset=random perc=10")."""
    segs = str(name).split("/")
    exp, rest = segs[0], segs[1:]
    kv = []
    parts = exp.split("__")
    if len(parts) >= 5:  # model, head, pretrain, scenario, lr=, algo=, ...
        p = [x for x in parts if "=" not in x]
        for part in (x for x in parts if "=" in x):
            k, _, v = part.partition("=")
            kv.append((k, v))
    else:
        m = re.search(r"_[A-Za-z][A-Za-z0-9-]*=", exp)
        prefix, arg_str = (exp[: m.start()], exp[m.start() + 1:]) if m else (exp, "")
        for part in (re.split(r"_(?=[A-Za-z][A-Za-z0-9-]*=)", arg_str) if arg_str else []):
            k, _, v = part.partition("=")
            kv.append((k, v.rstrip("_")))
        p = prefix.split("_")
    return {
        "model": p[0] if p else "", "head": p[1] if len(p) > 1 else "", "pretrain": p[2] if len(p) > 2 else "",
        "scenario": "_".join(p[3:]),
        "algo": next((v for k, v in kv if k == "algo"), ""),
        "args": " ".join(f"{k}={v}" for k, v in kv if k != "algo"),
        "task": rest[0] if len(rest) > 1 else "",
        "dataset": "/".join(rest[1:-1]) if len(rest) > 2 else "",
        "run_no": rest[-1] if rest else "",
    }


def add_name_columns(df: pd.DataFrame, on: str = "run", args_columns: bool = False) -> pd.DataFrame:
    """Add model, head, pretrain, scenario, algo, args, task, dataset, run_no
    (parsed from `on`) after it. `args_columns=True` also adds one column per
    key=value argument (lr, subset, ...)."""
    parsed = df[on].map(parse_run_name).apply(pd.Series)
    if args_columns:
        def kv(args):
            return dict(a.split("=", 1) for a in args.split() if "=" in a)
        parsed = parsed.join(parsed["args"].map(kv).apply(pd.Series))
    pos = df.columns.get_loc(on) + 1
    out = df.drop(columns=[c for c in parsed.columns if c in df.columns and c != on])
    for i, c in enumerate(parsed.columns):
        out.insert(pos + i, c, parsed[c])
    return out


# -----------------------------------------------------------------------------
# 5. Aggregation over run_no
# -----------------------------------------------------------------------------
AGG_STATS = {
    "mean": lambda v: v.mean() if len(v) else np.nan,
    "std": lambda v: v.std(ddof=1) if len(v) > 1 else np.nan,      # sample std
    "sem": lambda v: v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else np.nan,
    "median": lambda v: v.median() if len(v) else np.nan,
    "min": lambda v: v.min() if len(v) else np.nan,
    "max": lambda v: v.max() if len(v) else np.nan,
    "n": len,
}


def aggregate_runs(table: pd.DataFrame, metrics: Optional[Sequence[str]] = None, on: str = "run",
                   stats: Sequence[str] = ("mean", "std", "n")) -> pd.DataFrame:
    """One row per experiment: rows whose run path differs only in the last
    part (run_no). Columns: group (path with /*), runs (run numbers), count,
    status (e.g. "2 evaluated · 1 training"), and <metric>_<stat> for each
    metric and stat in `stats` (mean, std = sample std, sem, median, min,
    max, n = runs with a value)."""
    unknown = [st for st in stats if st not in AGG_STATS]
    if unknown:
        raise ValueError(f"Unknown stats {unknown}; available: {list(AGG_STATS)}")
    metrics = list(metrics) if metrics is not None else list(table.attrs.get("metrics", []))
    t = table.copy()
    t["group"] = t[on].str.replace(r"/[^/]*$", "/*", regex=True)
    t["_run_no"] = t[on].str.rsplit("/", n=1).str[-1]
    rows = []
    for group, g in t.groupby("group", sort=False):
        g = g.sort_values("_run_no", key=lambda s: s.map(lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x))))
        counts = g["status"].value_counts()
        status = " · ".join(f"{counts[s]} {s.replace('_', ' ')}" for s in sorted(counts.index, key=lambda s: STATUS_ORDER.get(s, 9)))
        rec = {"group": group, "runs": ",".join(g["_run_no"]), "count": len(g), "status": status}
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            for st in stats:
                rec[f"{m}_{st}"] = AGG_STATS[st](vals)
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.attrs.update(table.attrs)
    return out


# -----------------------------------------------------------------------------
# All in one
# -----------------------------------------------------------------------------
def leaderboard(
    log_dirs: PathLikeList,
    pattern: Optional[str] = None,
    status: Optional[Iterable[str]] = None,
    criterion: Criterion = "min_val_loss",
    metrics: Optional[Sequence[str]] = None,
    split_name: bool = True,
    aggregate: bool = False,
    stats: Sequence[str] = ("mean", "std", "n"),
    query: Optional[str] = None,
    sort_by: Optional[Union[str, Sequence[str]]] = None,
    ascending: Optional[Union[bool, Sequence[bool]]] = None,
    stall_minutes: Optional[float] = 30,
    regex: bool = True,
) -> pd.DataFrame:
    """Leaderboard table (like the monitor's), as a DataFrame.

    log_dirs   one or several log folders
    pattern    run filter on the run path: wildcards (sfm*pretrain*) or regex (rsc|erm)
    status     keep only these statuses (training, stalled, trained, evaluating, evaluated, not_started)
    criterion  epoch picked per run: "min_val_loss" (default), "last_epoch", "min_train_loss",
               "min_<metric>" / "max_<metric>", "min:<metric>" / "max:<metric>", or a function
               (per-epoch DataFrame of one run -> chosen row)
    metrics    metric columns (default: val_loss, train_loss, test_* + the criterion's metric)
    split_name add model, head, pretrain, scenario, algo, args, task, dataset, run_no columns
    aggregate  one row per experiment (runs differing only in run_no): count and <metric>_<stat>
    stats      statistics when aggregating: mean, std, sem, median, min, max, n
    query      post-filter with DataFrame.query, e.g. "model == 'deeplab' and val_loss_mean < 0.5"
    sort_by    column(s) to sort by (default: the criterion's metric, best first; NaN last)
    """
    runs = filter_runs(find_runs(log_dirs, stall_minutes), pattern, status, regex=regex)
    data = load_all_metrics(runs)
    table = pick_rows(runs, data, criterion, metrics)
    metrics = table.attrs["metrics"]
    if aggregate:
        table = aggregate_runs(table, metrics, stats=stats)
        if split_name:
            table = add_name_columns(table, on="group").drop(columns=["run_no"])
    elif split_name:
        table = add_name_columns(table, on="run")
    if query:
        table = table.query(query)
    crit = normalize_criterion(criterion)
    kind, _, crit_metric = ("", "", "") if callable(crit) else crit.partition(":")
    if sort_by is None and crit_metric:
        stat = next((st for st in ("mean", "median") if st in stats), None)
        sort_by = (f"{crit_metric}_{stat}" if stat else None) if aggregate else crit_metric
        if sort_by is not None and sort_by not in table.columns:
            sort_by = None
        ascending = kind != "max" if ascending is None else ascending
    if sort_by is not None and len(table):
        table = table.sort_values(sort_by, ascending=True if ascending is None else ascending, na_position="last", kind="stable")
    table = table.reset_index(drop=True)
    table.attrs.update({"criterion": criterion_label(criterion), "metrics": metrics})
    return table


# =============================================================================
# Evaluation results and analysis pipeline (see leaderboard_pipeline.ipynb)
#
#   runs  = runs_table(LOG_DIRS, source="evaluate", eval_ckpt="best_val")   # one row per run
#   runs  = add_display_names(runs, ALGO_NAMES, DATASET_NAMES)              # algo_name, dataset_name, ...
#   execution_summary(runs_all, expected=3)                                 # done / missing per config
#   agg   = scale_metrics(aggregate(runs), r"iou", 100)                     # <metric>_mean / _std
#   best  = select_hyperparams(agg, SELECTION_METRIC)                       # best config per group
#   tabs  = results_tables(best, TABLE_METRIC)                              # model x algo, mean ± std
#
# Monitor-like tools: filter_values (column value filters), top_per_group
# (rows per group, picked by a column), add_improvement (Δ to the first row
# of each group), hide_empty (runs without the criterion metric).
# =============================================================================

# Checkpoint evaluated in evaluate/<ckpt>/ -> epoch of train/metrics.csv it
# comes from (ModelCheckpoint monitors of deeprock/main.py)
CKPT_CRITERION = {"best_val": "min:val_loss", "best_train": "min:train_loss", "last": "last"}
# IoU metrics reported by default, as val_<name> and test_<name>, when present
DEFAULT_METRIC_NAMES = ("miou-macro", "tgs-iou")
DISPLAY_FIELDS = ["algo_name", "algo_config", "dataset_name", "dataset_config"]
TIMESTAMP_COLUMNS = ["train_started", "train_done", "evaluate_done", "evaluated_at", "last_output"]


_FILE_CACHE: Dict[tuple, object] = {}


def _cached(path: Path, parse):
    """parse(path), cached while the file's mtime and size do not change (re-running
    notebook cells does not re-read unchanged files)."""
    try:
        st = path.stat()
    except OSError:
        return parse(path)
    key = (str(path), parse.__name__, st.st_mtime_ns, st.st_size)
    if key not in _FILE_CACHE:
        _FILE_CACHE[key] = parse(path)
    value = _FILE_CACHE[key]
    return value.copy() if hasattr(value, "copy") else value


def load_evaluation(run_dir: Union[str, Path], ckpt: str = "best_val") -> Optional[Dict[str, float]]:
    """Final result of evaluate/<ckpt>/metrics.csv, as the monitor reads it:
    the row(s) logged at the end of the test epoch (with `epoch` set; the other
    rows are per batch). `epoch_test_<metric>` is reported as `test_<metric>`.
    None when the file is missing or the evaluation has not finished."""
    path = Path(run_dir) / "evaluate" / ckpt / "metrics.csv"
    if not path.is_file():
        return None
    return _cached(path, _parse_evaluation)


def _parse_evaluation(path: Path) -> Optional[Dict[str, float]]:
    try:
        df = pd.read_csv(path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return None
    if "epoch" not in df.columns:
        return None
    final = df[pd.to_numeric(df["epoch"], errors="coerce").notna()]
    vals: Dict[str, float] = {}
    for col in final.columns:
        if col in ("epoch", "step"):
            continue
        v = pd.to_numeric(final[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(v):
            vals[col[len("epoch_"):] if col.startswith("epoch_test_") else col] = float(v.iloc[-1])
    return vals or None


def _natural_key(x):
    return (0, int(x), "") if str(x).isdigit() else (1, 0, str(x))


def _args_map(args: str) -> Dict[str, str]:
    return dict(a.split("=", 1) for a in str(args).split() if "=" in a)


def _load_metrics_file(path: Path) -> pd.DataFrame:
    return load_metrics(path.parent.parent)


def runs_table(
    log_dirs: PathLikeList,
    source: str = "evaluate",
    eval_ckpt: str = "best_val",
    only_complete: bool = True,
    criterion: Optional[Criterion] = None,
    metrics: Optional[Sequence[str]] = None,
    pattern: Optional[str] = None,
    status: Optional[Iterable[str]] = None,
    hide_empty: bool = False,
    stall_minutes: Optional[float] = 30,
    regex: bool = True,
) -> pd.DataFrame:
    """One row per run, with the same columns for every run:

        model, head, pretrain, scenario, algo, args, <one column per key=value
        argument of the name, e.g. lr>, task, dataset, run_no, status, completed,
        train_started, train_done, evaluate_done, evaluated_at, last_output,
        current_epoch, planned_epochs, picked_epoch, picked_step, <metrics>,
        run, log_dir

    source="evaluate" (default): results of finished evaluations, like the
        monitor's "Evaluation results" option. test_* metrics come from
        evaluate/<eval_ckpt>/metrics.csv; the other metrics (val_*, train_*)
        from train/metrics.csv at the checkpoint's epoch (best_val: lowest
        val_loss, best_train: lowest train_loss, last: last epoch).
        `completed` = that evaluation exists; `only_complete` keeps only those.
    source="train": every metric from train/metrics.csv at the epoch picked by
        `criterion` (default "min_val_loss"); `completed` = training finished
        (TRAIN_DONE). `only_complete` keeps only those.

    metrics      metric columns (default: val_/test_ + DEFAULT_METRIC_NAMES that exist)
    pattern      run filter on the run path (wildcards or regex), status: keep these statuses
    hide_empty   drop runs without a value for the criterion's metric (train) or
                 without the evaluation (evaluate), like "Hide runs without ..."
    Timestamps are pandas datetimes (evaluated_at: time the evaluation file was written).
    """
    if source not in ("evaluate", "train"):
        raise ValueError("source must be 'evaluate' or 'train'")
    if source == "evaluate" and eval_ckpt not in CKPT_CRITERION:
        raise ValueError(f"eval_ckpt must be one of {list(CKPT_CRITERION)}")
    crit = CKPT_CRITERION[eval_ckpt] if source == "evaluate" else normalize_criterion(criterion or "min_val_loss")
    runs = filter_runs(find_runs(log_dirs, stall_minutes), pattern, status, regex=regex)

    loaded, names = [], set()
    for r in runs.itertuples():
        mpath = Path(r.path) / "train" / "metrics.csv"
        epochs = _cached(mpath, _load_metrics_file) if mpath.is_file() else load_metrics(r.path)
        chosen = pick_epoch(epochs, crit)
        ev = load_evaluation(r.path, eval_ckpt) if source == "evaluate" else None
        names |= {c for c in epochs.columns if c not in ("epoch", "step")}
        names |= set(ev or {})
        loaded.append((r, epochs, chosen, ev))
    if metrics is None:
        metrics = [f"{split}_{n}" for n in DEFAULT_METRIC_NAMES for split in ("val", "test") if f"{split}_{n}" in names]
    metrics = list(metrics)

    rows, arg_keys = [], []
    for r, epochs, chosen, ev in loaded:
        parsed = parse_run_name(r.run)
        args = _args_map(parsed["args"])
        for k in args:
            if k not in arg_keys:
                arg_keys.append(k)
        eval_path = Path(r.path) / "evaluate" / eval_ckpt / "metrics.csv"
        if source == "evaluate":
            completed = ev is not None
        else:
            completed = r.status in ("trained", "evaluating", "evaluated")
        rec = {**parsed, "_args": args, "status": r.status, "completed": completed,
               "train_started": r.train_started, "train_done": r.train_done, "evaluate_done": r.evaluate_done,
               "evaluated_at": _mtime(eval_path) if ev is not None else None, "last_output": r.last_output,
               "current_epoch": int(epochs["epoch"].iloc[-1]) if not epochs.empty else None,
               "planned_epochs": r.planned_epochs,
               "picked_epoch": int(chosen["epoch"]) if chosen is not None else None,
               "picked_step": chosen["step"] if chosen is not None else None,
               "run": r.run, "log_dir": r.log_dir}
        for m in metrics:
            if source == "evaluate" and m.startswith("test_"):
                rec[m] = (ev or {}).get(m, np.nan)
            else:
                rec[m] = chosen[m] if chosen is not None and m in chosen.index else np.nan
        rec["_empty"] = (ev is None) if source == "evaluate" else (chosen is None)
        rows.append(rec)

    head = ["model", "head", "pretrain", "scenario", "algo", "args", *arg_keys, "task", "dataset", "run_no"]
    state = ["status", "completed", *TIMESTAMP_COLUMNS, "current_epoch", "planned_epochs", "picked_epoch", "picked_step"]
    columns = [*head, *state, *metrics, "run", "log_dir"]
    for rec in rows:
        for k in arg_keys:
            rec[k] = rec["_args"].get(k)
    df = pd.DataFrame(rows, columns=[*columns, "_empty"])
    if hide_empty:
        df = df[~df["_empty"].astype(bool)]
    if only_complete:
        df = df[df["completed"].astype(bool)]
    df = df[columns].reset_index(drop=True)
    for c in ("train_started", "train_done", "evaluate_done"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["evaluated_at"] = pd.to_datetime(df["evaluated_at"], unit="s", errors="coerce")
    for c in ("current_epoch", "planned_epochs", "picked_epoch"):
        df[c] = df[c].astype("Int64")
    df["completed"] = df["completed"].astype(bool)
    df.attrs.update({"metrics": metrics, "arg_columns": arg_keys, "source": source,
                     "eval_ckpt": eval_ckpt if source == "evaluate" else None, "criterion": criterion_label(crit)})
    return df


def _split_prefix(value: str, names: Dict[str, str], default_config: str) -> tuple:
    """'erm_plusplus_fixed' with {'erm': 'ERM', 'erm_plusplus': 'ERM++'} -> ('ERM++', 'fixed'):
    longest prefix of `names` ending at a '_' (or the end); the rest is the config."""
    value = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    for prefix in sorted(names, key=len, reverse=True):
        if value == prefix or value.startswith(prefix + "_"):
            return names[prefix], value[len(prefix):].lstrip("_") or default_config
    return value, default_config


def add_display_names(df: pd.DataFrame, algo_names: Dict[str, str], dataset_names: Dict[str, str],
                      default_config: str = "default") -> pd.DataFrame:
    """Add algo_name / algo_config after `algo` and dataset_name / dataset_config
    after `dataset`. The name is the longest key of the dict that prefixes the
    value (up to a "_"); the config is the rest ("default" when nothing is left).
    Values matching no key keep their own name."""
    out = df.copy()
    for col, names in (("algo", algo_names), ("dataset", dataset_names)):
        if col not in out:
            continue
        split = out[col].map(lambda v: _split_prefix(v, names, default_config))
        for i, suffix in enumerate(("name", "config")):
            new = f"{col}_{suffix}"
            if new in out:
                out = out.drop(columns=new)
            out.insert(out.columns.get_loc(col) + 1 + i, new, split.str[i])
    out.attrs.update(df.attrs)
    return out


def id_columns(df: pd.DataFrame) -> List[str]:
    """Columns that identify an experiment configuration (name fields, display
    names and key=value arguments such as lr), in table order."""
    ids = set(NAME_FIELDS) | set(DISPLAY_FIELDS) | set(df.attrs.get("arg_columns", []))
    return [c for c in df.columns if c in ids]


def aggregate(df: pd.DataFrame, metrics: Optional[Sequence[str]] = None, by: Optional[Sequence[str]] = None,
              stats: Sequence[str] = ("mean", "std")) -> pd.DataFrame:
    """One row per configuration (by default: every id column except run_no),
    with n_runs, runs (run numbers), status summary and <metric>_<stat> for each
    metric (mean, std = sample std, sem, median, min, max, n = runs with a value)."""
    unknown = [st for st in stats if st not in AGG_STATS]
    if unknown:
        raise ValueError(f"Unknown stats {unknown}; available: {list(AGG_STATS)}")
    metrics = list(metrics) if metrics is not None else list(df.attrs.get("metrics", []))
    by = list(by) if by is not None else [c for c in id_columns(df) if c != "run_no"]
    rows = []
    for key, g in df.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        counts = g["status"].value_counts() if "status" in g else pd.Series(dtype=int)
        rec = {**dict(zip(by, key)), "n_runs": len(g),
               "runs": ",".join(sorted(g["run_no"].astype(str), key=_natural_key)) if "run_no" in g else "",
               "status": " · ".join(f"{counts[s]} {s.replace('_', ' ')}"
                                    for s in sorted(counts.index, key=lambda s: STATUS_ORDER.get(s, 9)))}
        for m in metrics:
            vals = pd.to_numeric(g[m], errors="coerce").dropna()
            for st in stats:
                rec[f"{m}_{st}"] = AGG_STATS[st](vals)
        rows.append(rec)
    out = pd.DataFrame(rows, columns=[*by, "n_runs", "runs", "status", *[f"{m}_{st}" for m in metrics for st in stats]])
    out.attrs.update({**df.attrs, "aggregated": True, "stats": list(stats)})
    return out


def scale_metrics(df: pd.DataFrame, pattern: str = r"iou", factor: float = 100.0) -> pd.DataFrame:
    """Multiply the metric columns whose name matches `pattern` (regex) by
    `factor` (e.g. IoU -> %). Also scales aggregated <metric>_<stat> columns
    (not the _n counts)."""
    out = df.copy()
    metrics = df.attrs.get("metrics", [])
    for c in out.columns:
        base = next((m for m in metrics if c == m or c.startswith(m + "_")), None)
        if base is None or not re.search(pattern, base) or c.endswith("_n"):
            continue
        if pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c] * factor
    out.attrs.update({**df.attrs, "scaled": {"pattern": pattern, "factor": factor}})
    return out


# ---- monitor-like tools -----------------------------------------------------
def filter_values(df: pd.DataFrame, include: Optional[Dict[str, object]] = None,
                  exclude: Optional[Dict[str, object]] = None) -> pd.DataFrame:
    """Column value filters (the monitor's checkbox filters): keep rows whose
    column value is in include[col], drop rows whose value is in exclude[col].
    Values: one value or a list."""
    mask = pd.Series(True, index=df.index)
    as_list = lambda v: list(v) if isinstance(v, (list, tuple, set)) else [v]  # noqa: E731
    for col, values in (include or {}).items():
        mask &= df[col].isin(as_list(values))
    for col, values in (exclude or {}).items():
        mask &= ~df[col].isin(as_list(values))
    out = df[mask].reset_index(drop=True)
    out.attrs.update(df.attrs)
    return out


def top_per_group(df: pd.DataFrame, by: Sequence[str], metric: str, n: int = 1, ascending: bool = False) -> pd.DataFrame:
    """The `n` best rows of each group by `metric` (highest first; ascending=True
    for the lowest). Rows without a value come last. Like the monitor's
    "Top N per group, picked by <column>"."""
    out = (df.sort_values(metric, ascending=ascending, na_position="last", kind="stable")
             .groupby(list(by), dropna=False, sort=True, group_keys=False).head(n)
             .sort_values(list(by), kind="stable").reset_index(drop=True))
    out.attrs.update(df.attrs)
    return out


def add_improvement(df: pd.DataFrame, metric: str, by: Optional[Sequence[str]] = None,
                    order_by: Optional[str] = None, ascending: bool = True, relative: bool = False,
                    name: Optional[str] = None) -> pd.DataFrame:
    """Δ column (the monitor's "Improvement"): each row's `metric` minus the
    value of the first row of its group (`by`; the whole table when None), in
    the order given by `order_by` (default: current row order). relative=True
    gives the difference in % of the reference value."""
    out = df.sort_values(order_by, ascending=ascending, na_position="last", kind="stable") if order_by else df.copy()
    groups = out.groupby(list(by), dropna=False, sort=False) if by else None
    ref = groups[metric].transform("first") if groups is not None else pd.Series(out[metric].iloc[0] if len(out) else np.nan, index=out.index)
    delta = out[metric] - ref
    if relative:
        delta = 100 * delta / ref.abs()
    col = name or (f"Δ% {metric}" if relative else f"Δ {metric}")
    out.insert(out.columns.get_loc(metric) + 1, col, delta)
    out.attrs.update(df.attrs)
    return out


# ---- pipeline ---------------------------------------------------------------
def execution_summary(runs: pd.DataFrame, by: Sequence[str] = ("model", "head", "pretrain", "scenario", "algo", "args", "task", "dataset"),
                      expected: Optional[int] = None, grid: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Executions per configuration, from a runs_table(..., only_complete=False):
    n_found (run folders), n_completed, one column per status, n_missing =
    expected - n_completed (expected default: the largest n_found), and the
    completed run numbers. `grid` (e.g. ["model", "algo"]) also lists the
    combinations of those columns never run (for each combination of the
    other `by` columns), with n_found = 0."""
    by = list(by)
    rows = []
    for key, g in runs.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        done = g[g["completed"]]
        rows.append({**dict(zip(by, key)), "n_found": len(g), "n_completed": len(done),
                     **{f"n_{s}": int((g["status"] == s).sum()) for s in STATUS_ORDER},
                     "completed_runs": ",".join(sorted(done["run_no"].astype(str), key=_natural_key))})
    out = pd.DataFrame(rows, columns=[*by, "n_found", "n_completed", *[f"n_{s}" for s in STATUS_ORDER], "completed_runs"])
    if grid:
        grid = list(grid)
        rest = [c for c in by if c not in grid]
        combos = pd.DataFrame(list(pd.MultiIndex.from_product([sorted(runs[c].dropna().unique()) for c in grid]).to_list()), columns=grid)
        others = runs[rest].drop_duplicates() if rest else pd.DataFrame(index=[0])
        full = others.merge(combos, how="cross")[by]
        out = full.merge(out, on=by, how="left")
        for c in ["n_found", "n_completed", *[f"n_{s}" for s in STATUS_ORDER]]:
            out[c] = out[c].fillna(0).astype(int)
        out["completed_runs"] = out["completed_runs"].fillna("")
    expected = int(out["n_found"].max()) if expected is None and len(out) else (expected or 0)
    out.insert(len(by) + 2, "n_missing", (expected - out["n_completed"]).clip(lower=0))
    # drop status columns that are 0 everywhere
    out = out.drop(columns=[c for c in out.columns if c.startswith("n_") and c[2:] in STATUS_ORDER and not out[c].any()])
    out.attrs["expected"] = expected
    return out.sort_values(by, kind="stable").reset_index(drop=True)


def _per_key(spec, key: str, what: str):
    """spec: one value for every task/dataset, or a dict "task/dataset" -> value
    (optional "default")."""
    if not isinstance(spec, dict):
        return spec
    if key in spec:
        return spec[key]
    if "default" in spec:
        return spec["default"]
    raise KeyError(f"No {what} for {key!r}: add it to the dict (keys: {list(spec)})")


def _metric_column(df: pd.DataFrame, metric: str, stat: str = "mean") -> str:
    col = f"{metric}_{stat}"
    if col in df.columns:
        return col
    if metric in df.columns:
        return metric
    raise KeyError(f"Neither {col!r} nor {metric!r} in the table")


def select_hyperparams(agg: pd.DataFrame, metric, by: Sequence[str] = ("model", "algo_name", "task", "dataset_name"),
                       key: Sequence[str] = ("task", "dataset_name"), mode: str = "max", stat: str = "mean",
                       verbose: bool = True) -> pd.DataFrame:
    """Best configuration of each group `by`: the row of `agg` (aggregate()
    output, or a per-run table) with the highest (mode="max") or lowest
    (mode="min") <metric>_<stat>.

    metric  a metric name, or a dict "<task>/<dataset_name>" (the `key`
            columns joined by "/") -> metric name or (metric name, mode), with
            an optional "default" entry.
    Returns one row per group with selection_metric and selection_value
    columns; groups without any value are skipped (and reported). Prints the
    chosen configuration per group when verbose."""
    by, key = list(by), list(key)
    config_cols = [c for c in id_columns(agg) if c not in by and c != "run_no"]
    # the raw algo/dataset/args are redundant with their split columns
    if "algo_name" in agg.columns:
        config_cols = [c for c in config_cols if c != "algo"]
    if "dataset_name" in agg.columns:
        config_cols = [c for c in config_cols if c != "dataset"]
    if any(c in config_cols for c in agg.attrs.get("arg_columns", [])):
        config_cols = [c for c in config_cols if c != "args"]
    picked, skipped = [], []
    for group_key, g in agg.groupby(by, dropna=False, sort=True):
        group_key = group_key if isinstance(group_key, tuple) else (group_key,)
        k = "/".join(str(g[c].iloc[0]) for c in key)
        spec = _per_key(metric, k, "selection metric")
        m, md = spec if isinstance(spec, (tuple, list)) else (spec, mode)
        col = _metric_column(agg, m, stat)
        vals = pd.to_numeric(g[col], errors="coerce")
        if vals.notna().sum() == 0:
            skipped.append(dict(zip(by, group_key)))
            continue
        row = g.loc[vals.idxmax() if md == "max" else vals.idxmin()].copy()
        row["selection_metric"], row["selection_value"] = f"{md} {col}", row[col]
        row["n_candidates"] = int(vals.notna().sum())
        picked.append(row)
    out = pd.DataFrame(picked).reset_index(drop=True)
    out.attrs.update({**agg.attrs, "selection_by": by, "config_columns": config_cols})
    if verbose:
        print(f"Best configuration per {' / '.join(by)} ({len(out)} groups):")
        for _, r in out.iterrows():
            group = " / ".join(str(r[c]) for c in by)
            config = " ".join(f"{c}={r[c]}" for c in config_cols)
            n = f", n_runs={r['n_runs']}" if "n_runs" in r else ""
            print(f"  {group}: {config}  ->  {r['selection_metric']} = {r['selection_value']:.4g}"
                  f" (best of {r['n_candidates']}{n})")
        for s in skipped:
            print(f"  skipped (no value): {' / '.join(str(v) for v in s.values())}")
    return out


def apply_selection(df: pd.DataFrame, selected: pd.DataFrame, on: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Rows of `df` (per-run or aggregated) whose configuration was selected
    (select_hyperparams output): inner join on the id columns (default: every
    id column of `selected` present in `df`, except run_no)."""
    on = list(on) if on is not None else [c for c in id_columns(selected) if c in df.columns and c != "run_no"]
    out = df.merge(selected[on].drop_duplicates(), on=on, how="inner")
    out.attrs.update(df.attrs)
    return out


def select_hyperparams_across(agg: pd.DataFrame, metric, by: Sequence[str] = ("model", "algo_name", "task", "dataset_name"),
                              across: str = "dataset_name", key: Sequence[str] = ("task", "dataset_name"),
                              mode: str = "max", stat: str = "mean", verbose: bool = True) -> pd.DataFrame:
    """One configuration shared by every value of `across` (e.g. the same
    hyperparameters on F3 and SEAM-AI): for each group of `by` without
    `across`, the configuration (same config columns as select_hyperparams)
    with the best average over `across` of each value's own selection metric
    (`metric`: as in select_hyperparams). Only configurations evaluated on every
    `across` value of their group are candidates.

    Returns the rows of `agg` of the chosen configurations, one per `by` group
    (same shape as select_hyperparams), with selection_metric /
    selection_value (the value's own validation metric), joint_value (the
    average used to choose) and n_candidates (complete configurations)."""
    by, key = list(by), list(key)
    joint_by = [c for c in by if c != across]
    config_cols = select_hyperparams(agg.head(0), metric, by=by, key=key, verbose=False).attrs["config_columns"]
    df = agg.copy()
    sel, sel_name, modes = [], [], set()
    for _, r in df.iterrows():
        spec = _per_key(metric, "/".join(str(r[c]) for c in key), "selection metric")
        m, md = spec if isinstance(spec, (tuple, list)) else (spec, mode)
        col = _metric_column(df, m, stat)
        sel.append(pd.to_numeric(r[col], errors="coerce"))
        sel_name.append(f"{md} {col}")
        modes.add(md)
    if len(modes) > 1:
        raise ValueError(f"Selection metrics mix 'max' and 'min' ({modes}): cannot average them")
    md = modes.pop() if modes else mode
    df["selection_metric"], df["selection_value"] = sel_name, sel
    df = df[df["selection_value"].notna()]
    cand_cols = joint_by + config_cols
    # every `across` value of the task (the key columns but `across`) is needed
    need_by = [c for c in key if c != across] or None
    n_across = (df.groupby(need_by, dropna=False)[across].transform("nunique") if need_by
                else pd.Series(df[across].nunique(), index=df.index))
    stats = (df.assign(_n_across=n_across)
               .groupby(cand_cols, dropna=False)
               .agg(joint_value=("selection_value", "mean"), _n=(across, "nunique"), _need=("_n_across", "first"))
               .reset_index())
    complete = stats[stats["_n"] == stats["_need"]]
    picked, skipped = [], []
    for group_key, g in stats.groupby(joint_by, dropna=False, sort=True):
        c = complete.loc[complete.index.intersection(g.index)]
        if c.empty:
            skipped.append(dict(zip(joint_by, group_key if isinstance(group_key, tuple) else (group_key,))))
            continue
        row = c.loc[c["joint_value"].idxmax() if md == "max" else c["joint_value"].idxmin()].copy()
        row["n_candidates"] = len(c)
        picked.append(row)
    chosen = pd.DataFrame(picked).drop(columns=["_n", "_need"])
    out = df.merge(chosen, on=cand_cols, how="inner").sort_values(by, kind="stable").reset_index(drop=True)
    out["n_candidates"] = out["n_candidates"].astype(int)
    out.attrs.update({**agg.attrs, "selection_by": by, "config_columns": config_cols, "across": across})
    if verbose:
        print(f"Best configuration per {' / '.join(joint_by)}, shared across {across} "
              f"(mean of the selection metric, {len(chosen)} groups):")
        for _, g in out.groupby(joint_by, dropna=False, sort=True):
            r = g.iloc[0]
            group = " / ".join(str(r[c]) for c in joint_by)
            config = " ".join(f"{c}={r[c]}" for c in config_cols)
            each = ", ".join(f"{a}: {v:.4g}" for a, v in zip(g[across], g["selection_value"]))
            print(f"  {group}: {config}  ->  mean = {r['joint_value']:.4g} ({each}; best of {r['n_candidates']})")
        for s in skipped:
            print(f"  skipped (no configuration on every {across}): {' / '.join(str(v) for v in s.values())}")
    return out


def pareto_front(df: pd.DataFrame, x: str, y: str, maximize: bool = True) -> pd.Series:
    """Boolean mask of the rows of `df` not dominated on (x, y): no other row is
    at least as good on both and strictly better on one (both maximized, or
    both minimized with maximize=False). Rows with a missing value are False."""
    v = df[[x, y]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    v = v if maximize else -v
    ok = ~np.isnan(v).any(axis=1)
    mask = np.zeros(len(df), dtype=bool)
    for i in np.flatnonzero(ok):
        others = v[ok]
        dominated = ((others >= v[i]).all(axis=1) & (others > v[i]).any(axis=1)).any()
        mask[i] = not dominated
    return pd.Series(mask, index=df.index)


def table_latex(df: pd.DataFrame, caption: Optional[str] = None, label: Optional[str] = None,
                align: Optional[str] = None, index: bool = False, escape_caption: bool = True) -> str:
    """Plain booktabs LaTeX table of a DataFrame of strings / numbers
    (cells escaped with latex_escape, "±" -> $\\pm$)."""
    d = df.reset_index() if index else df
    if align is None:   # text columns left, numbers / "mean ± std" centered
        numeric = lambda col: (pd.api.types.is_numeric_dtype(col) or col.astype(str).str.contains("±").any()
                               or pd.to_numeric(col, errors="coerce").notna().all())
        align = "".join("c" if numeric(d[c]) else "l" for c in d.columns)
    lines = [r"\begin{table}[ht]", r"\centering"]
    if caption:
        lines.append(rf"\caption{{{latex_escape(caption) if escape_caption else caption}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines += [rf"\begin{{tabular}}{{{align}}}", r"\toprule",
              " & ".join(latex_escape(c) for c in d.columns) + r" \\", r"\midrule"]
    lines += [" & ".join(latex_escape(v) for v in row) + r" \\" for row in d.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def best_runs(runs: pd.DataFrame, selected: Optional[pd.DataFrame], metric,
              by: Sequence[str] = ("model", "algo_name", "task", "dataset_name", "dataset_config"),
              key: Sequence[str] = ("task", "dataset_name"), mode: str = "max",
              eval_ckpt: str = "best_val", all_metrics: bool = True) -> pd.DataFrame:
    """The best run (run_no) of each `by` group on a per-run metric (e.g. the
    test IoU), among the runs of the configurations in `selected`
    (select_hyperparams output; None: every run). `metric`: a name, or a dict
    "<task>/<dataset_name>" -> name or (name, "max" | "min"), optional "default".
    Adds what is needed to find the run again: `run_id`
    (<run>/<task>/<dataset>/<run_no>, relative to log_dir), `run_dir`
    (absolute), `ckpt_dir` (<run_dir>/checkpoints), `eval_ckpt`, plus
    `best_metric` / `best_value` / `n_candidates`. all_metrics: every final
    metric of evaluate/<eval_ckpt>/metrics.csv (test_f1-*, test_miou-*, ...),
    not only the ones loaded in `runs`."""
    df = apply_selection(runs, selected) if selected is not None else runs.copy()
    key, by = list(key), list(by)
    rows = []
    for _, g in df.groupby(by, dropna=False, sort=True):
        k = "/".join(str(g.iloc[0][c]) for c in key)
        spec = _per_key(metric, k, "best-run metric")
        m, md = (spec if isinstance(spec, (tuple, list)) else (spec, mode))
        if m not in g.columns:
            raise KeyError(f"{k}: {m!r} not in the runs table (metrics: {runs.attrs.get('metrics')})")
        vals = pd.to_numeric(g[m], errors="coerce")
        if vals.notna().sum() == 0:
            continue
        r = g.loc[vals.idxmax() if md == "max" else vals.idxmin()].copy()
        r["best_metric"], r["best_value"], r["n_candidates"] = f"{md} {m}", float(vals.loc[r.name]), int(vals.notna().sum())
        rows.append(r)
    out = pd.DataFrame(rows).reset_index(drop=True)
    if out.empty:
        return out
    out["run_id"] = out["run"]                      # already <run name>/<task>/<dataset>/<run_no>
    out["run_dir"] = [str((Path(d) / i).resolve()) for d, i in zip(out["log_dir"], out["run_id"])]
    out["ckpt_dir"] = [str(Path(d) / "checkpoints") for d in out["run_dir"]]
    out["eval_ckpt"] = eval_ckpt
    if all_metrics:
        ev = pd.DataFrame([load_evaluation(d, eval_ckpt) or {} for d in out["run_dir"]], index=out.index)
        ev = ev[[c for c in ev.columns if c not in out.columns]]
        out = pd.concat([out, ev[sorted(ev.columns)]], axis=1)
    front = [*by, "run_no", "best_metric", "best_value", "n_candidates", "run_id", "run_dir", "ckpt_dir", "eval_ckpt"]
    out = out[[c for c in front if c in out.columns] + [c for c in out.columns if c not in front]]
    out.attrs.update(runs.attrs)
    return out


def results_tables(agg: pd.DataFrame, metric, index: str = "model", columns: str = "algo_name",
                   key: Sequence[str] = ("task", "dataset_name"), fmt: str = "{mean:.2f} ± {std:.2f}",
                   fmt_mean: str = "{mean:.2f}", column_label: Optional[str] = None,
                   column_order: Optional[Sequence[str]] = None, index_order: Optional[Sequence[str]] = None,
                   numeric: bool = False) -> Dict[str, pd.DataFrame]:
    """One table per task/dataset (the `key` columns joined by "/"): rows =
    `index` values, columns = `columns` values, cells = "<mean> ± <std>" of the
    metric reported for that task/dataset (`metric`: a name or a dict
    "<task>/<dataset_name>" -> name, optional "default"). Without std (one
    run) `fmt_mean` is used. Expects one row per cell (e.g. after
    select_hyperparams); numeric=True returns the means as numbers instead.
    column_label: format string building the column labels from the row's
    columns instead of `columns`, e.g. "{algo_name} ({dataset_config})";
    column_order then lists those labels."""
    key = list(key)
    out = {}
    for k_vals, g in agg.groupby(key, dropna=False, sort=True):
        k_vals = k_vals if isinstance(k_vals, tuple) else (k_vals,)
        k = "/".join(str(v) for v in k_vals)
        m = _per_key(metric, k, "table metric")
        mean_col, std_col = f"{m}_mean", f"{m}_std"
        if mean_col not in g.columns:
            raise KeyError(f"{mean_col!r} not in the table (aggregate first)")
        col_key = columns
        if column_label:
            g = g.assign(_label=g.apply(lambda r: column_label.format(**r.to_dict()), axis=1))
            col_key = "_label"
        dup = g.duplicated([index, col_key], keep=False)
        if dup.any():
            raise ValueError(f"{k}: several rows per {index}/{col_key} cell, select one configuration "
                             f"per cell first (select_hyperparams):\n{g.loc[dup, [index, col_key]].drop_duplicates()}")
        def cell(r):
            mean, std = r[mean_col], r.get(std_col, np.nan)
            if pd.isna(mean):
                return "–"
            return fmt.format(mean=mean, std=std) if pd.notna(std) else fmt_mean.format(mean=mean)
        vals = g.assign(_v=g[mean_col] if numeric else g.apply(cell, axis=1))
        t = vals.pivot(index=index, columns=col_key, values="_v")
        cols = [c for c in (column_order or []) if c in t.columns] + [c for c in t.columns if c not in (column_order or [])]
        rows = [r for r in (index_order or []) if r in t.index] + [r for r in t.index if r not in (index_order or [])]
        t = t.loc[rows, cols]
        if not numeric:
            t = t.fillna("–")
        t.columns.name, t.index.name = None, index
        t.attrs.update({"key": k, "metric": m})
        out[k] = t
    return out


# ---------------------------------------------------------------------------
# Result tables with improvement over a baseline: HTML (notebook) and LaTeX
# ---------------------------------------------------------------------------
import colorsys
from dataclasses import dataclass, field


@dataclass
class ResultCells:
    """Aligned frames of one result table: `text` ("mean ± std" cells),
    `num` (means) and `delta` (difference to the baseline column, NaN where
    none). Columns may be a 2-level MultiIndex (merge_results)."""
    text: pd.DataFrame
    num: pd.DataFrame
    delta: pd.DataFrame
    max_row: bool = False
    attrs: dict = field(default_factory=dict)

    def plain(self, delta_fmt: str = "{:+.2f}") -> pd.DataFrame:
        """Strings "mean ± std (+delta)" (print, CSV)."""
        out = self.text.copy()
        for c in out.columns:
            out[c] = [t if pd.isna(d) else f"{t} ({_fmt_delta(d, delta_fmt)})"
                      for t, d in zip(self.text[c], self.delta[c])]
        return out


def _fmt_delta(d: float, fmt: str = "{:+.2f}") -> str:
    return fmt.format(round(float(d), 2) + 0.0)   # no "-0.00"


def results_cells(text: pd.DataFrame, num: pd.DataFrame, baseline: Optional[str] = None,
                  model_names: Optional[Dict[str, str]] = None) -> ResultCells:
    """ResultCells from a results_tables() table and its numeric=True version.
    delta[c] = num[c] - num[baseline] (same row), for every column but the
    baseline; no deltas if baseline is None or not a column. model_names
    renames the rows."""
    num = num.astype(float)
    delta = pd.DataFrame(np.nan, index=num.index, columns=num.columns)
    if baseline is not None and baseline in num.columns:
        for c in num.columns:
            if c != baseline:
                delta[c] = num[c] - num[baseline]
    text = text.reindex(index=num.index, columns=num.columns).fillna("–")
    cells = ResultCells(text.copy(), num, delta, attrs=dict(text.attrs))
    if model_names:
        cells = rename_results(cells, index=model_names)
    return cells


def rename_results(cells: ResultCells, index=None, columns=None, level=None) -> ResultCells:
    """Rename rows / columns of the three frames (dict or function)."""
    f = lambda df: df.rename(index=index, columns=columns, level=level)
    return ResultCells(f(cells.text), f(cells.num), f(cells.delta), cells.max_row, dict(cells.attrs))


def merge_results(parts: Dict[str, ResultCells], rename_columns=None) -> ResultCells:
    """Side by side under a top header per part (dict key -> header label):
    2-level columns (part, column). Rows: union, in order of appearance
    ("–" where a part has no value). rename_columns renames the lower level
    (dict or function, e.g. lambda c: c.removesuffix(" (default)"))."""
    def join(attr, fill):
        frames = [getattr(c, attr) for c in parts.values()]
        out = pd.concat(frames, axis=1, keys=list(parts), sort=False)
        rows = list(dict.fromkeys(r for f in frames for r in f.index))
        out = out.reindex(rows)
        return out.fillna(fill) if fill is not None else out
    cells = ResultCells(join("text", "–"), join("num", None).astype(float), join("delta", None).astype(float))
    if rename_columns is not None:
        cells = rename_results(cells, columns=rename_columns, level=1)
    return cells


def add_max(cells: ResultCells, column: bool = True, row: bool = True, fmt: str = "{:.2f}",
            label: str = "Max") -> ResultCells:
    """Add a column with the best mean of each row and a row with the best mean
    of each column (no column for 2-level tables)."""
    text, num, delta = cells.text.copy(), cells.num.copy(), cells.delta.copy()
    show = lambda v: fmt.format(v) if pd.notna(v) else "–"
    if column and num.columns.nlevels == 1:
        num[label] = cells.num.max(axis=1)
        text[label] = num[label].map(show)
        delta[label] = np.nan
    if row:
        num.loc[label] = num.max(axis=0)
        text.loc[label] = num.loc[label].map(show)
        delta.loc[label] = np.nan
    return ResultCells(text, num, delta, max_row=row or cells.max_row, attrs=dict(cells.attrs))


def improvement_color(d: float, lo: float, hi: float, value: float = 0.7) -> tuple:
    """RGB (0-255) from red (d = lo, smallest improvement) through yellow to
    green (d = hi, largest). One value only: green if >= 0, red otherwise."""
    t = (d - lo) / (hi - lo) if hi > lo else (1.0 if d >= 0 else 0.0)
    r, g, b = colorsys.hsv_to_rgb(max(0.0, min(1.0, t)) / 3, 1.0, value)
    return round(r * 255), round(g * 255), round(b * 255)


def _delta_colors(cells: ResultCells, value: float = 0.7) -> pd.DataFrame:
    """Color of each delta, scale per top header (2-level) or per table."""
    out = pd.DataFrame(None, index=cells.delta.index, columns=cells.delta.columns, dtype=object)
    groups = (cells.delta.columns.get_level_values(0).unique() if cells.delta.columns.nlevels > 1 else [None])
    for g in groups:
        sub = cells.delta if g is None else cells.delta[[g]]
        vals = pd.to_numeric(pd.Series(np.ravel(sub.values)), errors="coerce").dropna()
        if vals.empty:
            continue
        lo, hi = vals.min(), vals.max()
        for c in sub.columns:
            out[c] = [None if pd.isna(d) else improvement_color(d, lo, hi, value) for d in sub[c]]
    return out


def results_html(cells: ResultCells, show_delta: bool = True, delta_fmt: str = "{:+.2f}"):
    """pandas Styler of the table, deltas colored (red: smallest improvement of
    the task/dataset, green: largest), Max row in bold."""
    from html import escape
    colors = _delta_colors(cells)
    html = cells.text.astype(str)
    html = html.map(escape) if hasattr(html, "map") else html.applymap(escape)
    if show_delta:
        for c in html.columns:
            html[c] = [h if pd.isna(d) else
                       f'{h} <span style="color: rgb{tuple(col)}; font-weight: 600">({_fmt_delta(d, delta_fmt)})</span>'
                       for h, d, col in zip(html[c], cells.delta[c], colors[c])]
    styler = html.style
    styler = styler.set_table_styles([{"selector": "th.col_heading", "props": "text-align: center"},
                                      {"selector": "td", "props": "text-align: center; white-space: nowrap"}])
    if cells.max_row and len(html.index):
        styler = styler.set_properties(subset=pd.IndexSlice[[html.index[-1]], :], **{"font-weight": "bold"})
    return styler


_LATEX_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                 "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latex_escape(text) -> str:
    s = "".join(_LATEX_ESCAPE.get(ch, ch) for ch in str(text))
    return s.replace("±", r"$\pm$").replace("–", "--").replace("Δ", r"$\Delta$").replace("×", r"$\times$")


def results_latex(cells: ResultCells, caption: Optional[str] = None, label: Optional[str] = None,
                  index_label: Optional[str] = None, show_delta: bool = True, delta_fmt: str = "{:+.2f}",
                  small_delta: bool = True, table_env: bool = True, bold: Optional[str] = "column",
                  underline_second: bool = True, escape_caption: bool = True) -> str:
    r"""LaTeX table (booktabs + xcolor): 2-level columns become
    \multicolumn headers with \cmidrule; deltas in \textcolor (red: smallest
    improvement of the task/dataset, green: largest); a \midrule before the
    Max row. bold: "column" = the best (max) mean of each column in bold,
    "row" = the best mean of each row (per top header), None = no bold;
    underline_second: the second best \\underline'd. escape_caption=False:
    the caption is raw LaTeX (e.g. with $\\pm$).
    Needs \usepackage{booktabs} and \usepackage[table]{xcolor} (or xcolor)."""
    colors = _delta_colors(cells)
    two = cells.text.columns.nlevels > 1
    cols = list(cells.text.columns)
    nrows = len(cells.text.index)
    num = cells.num.iloc[:-1] if cells.max_row else cells.num      # never mark the Max row itself
    best = pd.DataFrame(False, index=cells.num.index, columns=cells.num.columns)
    second = best.copy()

    def mark(values: pd.Series):
        """best / second-best (distinct values, ties share the mark)"""
        top = sorted(values.dropna().unique(), reverse=True)
        return ((values == top[0]) if top else values.isna() & False,
                (values == top[1]) if len(top) > 1 and underline_second else values.isna() & False)

    if bold == "column":
        for c in num.columns:
            b, u = mark(num[c])
            best.loc[num.index, c], second.loc[num.index, c] = b, u
    elif bold == "row":
        groups = (num.columns.get_level_values(0).unique() if two else [None])
        for g in groups:
            cols_g = list(num.columns) if g is None else [c for c in num.columns if c[0] == g]
            for r in num.index:
                b, u = mark(num.loc[r, cols_g])
                best.loc[r, cols_g], second.loc[r, cols_g] = b.values, u.values
    elif bold is not None:
        raise ValueError(f"bold must be 'column', 'row' or None, not {bold!r}")
    lines = []
    if table_env:
        lines += [r"\begin{table}[ht]", r"\centering"]
        if caption:
            lines.append(rf"\caption{{{latex_escape(caption) if escape_caption else caption}}}")
        if label:
            lines.append(rf"\label{{{label}}}")
    lines += [rf"\begin{{tabular}}{{l{'c' * len(cols)}}}", r"\toprule"]
    head = latex_escape(index_label if index_label is not None else (cells.text.index.name or "").capitalize())
    if two:
        tops, rules, start = [""], [], 2
        for g in cells.text.columns.get_level_values(0).unique():
            n = sum(1 for c in cols if c[0] == g)
            tops.append(rf"\multicolumn{{{n}}}{{c}}{{{latex_escape(g)}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + n - 1}}}")
            start += n
        lines += [" & ".join(tops) + r" \\", "".join(rules)]
        lines.append(" & ".join([head] + [latex_escape(c[1]) for c in cols]) + r" \\")
    else:
        lines.append(" & ".join([head] + [latex_escape(c) for c in cols]) + r" \\")
    lines.append(r"\midrule")
    for i, r in enumerate(cells.text.index):
        if cells.max_row and i == nrows - 1:
            lines.append(r"\midrule")
        row = [latex_escape(r)]
        for c in cols:
            s = latex_escape(cells.text.at[r, c])
            if best.at[r, c]:
                s = rf"\textbf{{{s}}}"
            elif second.at[r, c]:
                s = rf"\underline{{{s}}}"
            d = cells.delta.at[r, c]
            if show_delta and pd.notna(d):
                rgb = ",".join(str(v) for v in colors.at[r, c])
                dt = rf"\textcolor[RGB]{{{rgb}}}{{({_fmt_delta(d, delta_fmt)})}}"
                s += " " + (rf"{{\scriptsize {dt}}}" if small_delta else dt)
            row.append(s)
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if table_env:
        lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"
