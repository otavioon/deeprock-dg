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
