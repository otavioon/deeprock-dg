"""Test-set predictions of the runs listed in analysis/best_runs.csv
(analysis/leaderboard_pipeline.ipynb, "Best run of each selected configuration").

For each run (row of the CSV):

1. rebuild the model exactly as it was trained: backbone from the run's
   eval script (config.yaml: run_metadata.script / script_args, e.g.
   eval_deeplab.py) and the task / head / algorithm / normalization /
   padding of config.yaml (deeprock.main.benchmark with dry_run=True);
2. load the checkpoint `--ckpt` (default best_val: lowest val_loss) from
   <run_dir>/checkpoints (ERM++: the SMA weights, as in the evaluation);
3. predict every sample of the test set, in dataset order (no shuffle, the
   same order for every model of a dataset), with the same inference as the
   evaluation (sliding window if the task uses crops, padding removed);
4. save sample i to <run_dir>/evaluate/<out-name>/predictions/<i>.npz
   (default out-name: best_val_loss) with
       prob   (C, H, W) class probabilities (softmax; sigmoid for binary tasks,
              raw output for regression), dtype --dtype (default float16)
       pred   (H, W) predicted class (argmax; prob > 0.5 for binary)
       label  (H, W) ground truth (-1 = ignored)
       sample_no
   plus predictions/index.csv (sample_no, file, shape), predictions/info.yaml
   (run, checkpoint, task, dtype, ...) and predictions/PREDICT_DONE.

Runs whose PREDICT_DONE exists are skipped (--no-skip-done to redo them).

    python predict_best_runs.py                                  # every run of the CSV
    python predict_best_runs.py --rows 0 1 2                     # rows of the CSV (0-based)
    python predict_best_runs.py --match "deeplab__.*facies/f3/"  # run_id regex
    python predict_best_runs.py --list                           # print the rows and exit

Run from the repository root, in the training container (predict_best_runs.sh
for apptainer/singularity, locally or as a Slurm job / job array).
"""

import argparse
import contextlib
import copy
import csv
import importlib
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import eval_common  # noqa: E402
from deeprock import main as deeprock_main  # noqa: E402
from deeprock.datamodules.base import collate_fn  # noqa: E402

CKPT_NAMES = {"best_val": "best_val_loss", "best_train": "best_train_loss", "last": "last"}

# config.yaml keys passed back to benchmark(): everything that decides the
# model and the test data (the backbone comes from the eval script)
BENCHMARK_KEYS = [
    "task", "algorithm", "algorithm_kwargs", "prediction_head", "epochs", "max_steps",
    "learning_rate", "freeze_backbone", "norm", "domain_norm", "model_resolution", "crop_size",
    "channels", "enforce_interpolation", "batch_size", "eval_batch_size", "subset_type",
    "subset_size", "subset_kwargs", "drop_last_train",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(SCRIPT_DIR / "analysis" / "best_runs.csv"),
                   help="CSV of runs (needs run_id; default: analysis/best_runs.csv)")
    p.add_argument("--logs-dir", default=None,
                   help="Folder the run_id of the CSV is relative to (default: <repo>/logs; "
                        "if a run is not there, the CSV's run_dir column is tried)")
    p.add_argument("--data-dir", default=eval_common.DATA_DIR, help=f"Datasets (default: {eval_common.DATA_DIR})")
    p.add_argument("--ckpt", choices=list(CKPT_NAMES), default="best_val",
                   help="Checkpoint: best_val (lowest val_loss, default), best_train, last")
    p.add_argument("--out-name", default=None,
                   help="Output folder <run_dir>/evaluate/<out-name>/predictions "
                        "(default: best_val_loss / best_train_loss / last)")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16", help="dtype of prob (default float16)")
    p.add_argument("--no-compress", action="store_true", help="np.savez instead of np.savez_compressed")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Test batch size (default: the task's eval batch size; 1 with sliding-window inference)")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rows", type=int, nargs="+", default=None, help="Only these CSV rows (0-based)")
    p.add_argument("--match", default=None, help="Only runs whose run_id matches this regex")
    p.add_argument("--array-index", type=int, default=None,
                   help="Only CSV row N of the selected ones (Slurm job array: $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--skip-done", action=argparse.BooleanOptionalAction, default=True,
                   help="Skip runs with predictions/PREDICT_DONE (default: on)")
    p.add_argument("--list", action="store_true", help="Print the selected rows and exit")
    return p.parse_args(argv)


def read_rows(args) -> list:
    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        r["_row"] = i
    if "run_id" not in (rows[0] if rows else {}):
        raise SystemExit(f"{args.csv}: no run_id column")
    if args.rows is not None:
        rows = [r for r in rows if r["_row"] in set(args.rows)]
    if args.match:
        rx = re.compile(args.match)
        rows = [r for r in rows if rx.search(r["run_id"])]
    if args.array_index is not None:
        if not 0 <= args.array_index < len(rows):
            raise SystemExit(f"--array-index {args.array_index}: only {len(rows)} rows selected")
        rows = [rows[args.array_index]]
    return rows


def run_dir_of(row: Dict[str, str], logs_dir: Optional[str]) -> Path:
    base = Path(logs_dir) if logs_dir else SCRIPT_DIR / "logs"
    path = base / row["run_id"]
    if not path.is_dir() and not logs_dir and row.get("run_dir") and Path(row["run_dir"]).is_dir():
        path = Path(row["run_dir"])
    return path


def build(run_dir: Path, data_dir: str):
    """(deeprock task, algorithm module, config) of a run, as it was trained."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    meta = cfg.get("run_metadata") or {}
    script = meta.get("script")
    if not script:
        raise ValueError(f"{run_dir}/config.yaml: no run_metadata.script (eval script of the run)")
    spec = importlib.import_module(Path(script).stem).SPEC
    script_args = argparse.Namespace(**meta.get("script_args", {}))
    task = cfg["task"]
    backbone = spec.build_backbone(task, spec.task_images[task], script_args)

    kwargs = {k: cfg[k] for k in BENCHMARK_KEYS if k in cfg}
    # benchmark() changes the task's default kwargs in place (batch sizes): restore them
    saved = copy.deepcopy(deeprock_main.TASKS[task][1])
    try:
        out = deeprock_main.benchmark(
            backbone=backbone.module,
            backbone_adapter=backbone.adapter,
            data_dir=data_dir,
            logs_dir=run_dir.parents[len(task.split(":"))],  # <logs_dir>/<task parts>/<execution_id>
            execution_id=int(run_dir.name),
            fast_mode=False,
            dry_run=True,
            **kwargs,
        )
    finally:
        deeprock_main.TASKS[task] = (deeprock_main.TASKS[task][0], saved)
    deeprock_task, model = out
    return deeprock_task, model, cfg


def load_checkpoint(model, run_dir: Path, ckpt: str) -> Path:
    best_val, best_train, last = deeprock_main.locate_checkpoints(run_dir / "checkpoints")
    path = {"best_val": best_val, "best_train": best_train, "last": last}[ckpt]
    if path is None:
        raise FileNotFoundError(f"No {ckpt} checkpoint in {run_dir / 'checkpoints'}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state.get("state_dict", state), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{path}: checkpoint does not match the model "
                           f"(missing: {missing[:5]}..., unexpected: {unexpected[:5]}...)")
    return path


def _remove_pad(data: torch.Tensor, pad) -> torch.Tensor:
    sl = [slice(None)] * data.ndim
    for i, p in enumerate(pad):
        sl[i - 2] = slice(p[0], p[1])
    return data[tuple(sl)]


@torch.no_grad()
def predict_batch(model, x: torch.Tensor, y: torch.Tensor, meta: Dict[str, list]):
    """Yield (prob (C,H,W), label (H,W)) per sample, as DeepRockModel._single_step."""
    net = model.model  # DeepRockModel (the algorithm wraps it)
    if x.ndim == 5:  # sliding window: one sample, its patches as the batch
        x = x.squeeze(0)
        y_hat = net(x)
        if "pad" in meta:
            y_hat = _remove_pad(y_hat, meta["pad"][0])
        if "pad_label" in meta:
            y = _remove_pad(y, meta["pad_label"][0])
        full = torch.zeros(y_hat.shape[1], *y.shape[-2:], dtype=y_hat.dtype, device=y_hat.device)
        weights = torch.zeros_like(full)
        y_hat = net._activation_function(y_hat)
        for points, part in zip(meta["points"][0], y_hat):
            sl = tuple(slice(p, p + s) for p, s in zip([0, *points], part.shape))
            full[sl] += part
            weights[sl] += 1
        yield full / weights, y[0]
        return
    probs = net._activation_function(net(x))
    for j in range(x.shape[0]):
        p, t = probs[j], y[j]
        if "pad" in meta:
            p = _remove_pad(p, meta["pad"][j])
        if "pad_label" in meta:
            t = _remove_pad(t, meta["pad_label"][j])
        yield p, t


def predict_run(row: Dict[str, str], args) -> str:
    run_dir = run_dir_of(row, args.logs_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")
    out_dir = run_dir / "evaluate" / (args.out_name or CKPT_NAMES[args.ckpt]) / "predictions"
    done = out_dir / "PREDICT_DONE"
    if args.skip_done and done.exists():
        return f"skipped (done {done.read_text().strip()}): {out_dir}"

    t0 = time.time()
    deeprock_task, model, cfg = build(run_dir, args.data_dir)
    ckpt_path = load_checkpoint(model, run_dir, args.ckpt)
    model.eval().to(args.device)
    dm = deeprock_task.datamodule
    dataset = dm.test_dataset
    sliding = getattr(dataset, "crop_size", None) is not None
    batch_size = 1 if sliding else (args.batch_size or dm.eval_batch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=args.num_workers, collate_fn=collate_fn)
    task_type = deeprock_task.task_type
    dtype = np.dtype(args.dtype)
    save = np.savez if args.no_compress else np.savez_compressed

    print(f"Run {row['run_id']} (row {row['_row']})\n\tcheckpoint: {ckpt_path}\n\ttask: {cfg['task']} ({task_type}), "
          f"{len(dataset)} test samples, batch size {batch_size}{', sliding window' if sliding else ''}\n\toutput: {out_dir}")
    done.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    # ERM++: predict with the SMA weights, as its evaluation does
    use_sma = getattr(model, "sma_weights", None)
    ctx = use_sma() if callable(use_sma) else contextlib.nullcontext()
    sample_no = 0
    with ctx, torch.no_grad():
        for x, y, meta in loader:
            for prob, label in predict_batch(model, x.to(args.device), y.to(args.device), meta):
                prob = prob.float().cpu()
                if task_type == "multiclass":
                    pred = prob.argmax(0).numpy().astype(np.uint8 if prob.shape[0] < 256 else np.int64)
                elif task_type == "binary":
                    pred = (prob[0] > 0.5).numpy().astype(np.uint8)
                else:
                    pred = prob.numpy().astype(dtype)
                label = label.cpu().numpy()
                if np.issubdtype(label.dtype, np.integer):
                    label = label.astype(np.int16)
                name = f"{sample_no}.npz"
                save(out_dir / name, prob=prob.numpy().astype(dtype), pred=pred, label=label, sample_no=sample_no)
                index.append({"sample_no": sample_no, "file": name, "shape": "x".join(map(str, prob.shape))})
                sample_no += 1
    if sample_no != len(dataset):
        raise RuntimeError(f"{sample_no} predictions for {len(dataset)} test samples")

    with open(out_dir / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_no", "file", "shape"])
        w.writeheader()
        w.writerows(index)
    info = {
        "run_id": row["run_id"], "run_dir": str(run_dir), "csv": str(Path(args.csv).resolve()), "csv_row": row["_row"],
        "checkpoint": str(ckpt_path), "ckpt": args.ckpt, "task": cfg["task"], "task_type": task_type,
        "data_dir": str(args.data_dir), "num_samples": sample_no, "prob_dtype": args.dtype,
        "prob": "softmax" if task_type == "multiclass" else ("sigmoid" if task_type == "binary" else "raw output"),
        "sma_weights": callable(use_sma), "sliding_window": sliding,
        "keys": ["prob (C,H,W)", "pred (H,W)", "label (H,W), -1 = ignored", "sample_no"],
        "created": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "info.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    done.write_text(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    return f"{sample_no} predictions in {time.time() - t0:.0f}s: {out_dir}"


def main(argv=None):
    args = parse_args(argv)
    rows = read_rows(args)
    print(f"{len(rows)} run(s) from {args.csv}")
    if args.list:
        for r in rows:
            print(f"  [{r['_row']}] {r['run_id']}  ->  {run_dir_of(r, args.logs_dir)}")
        return
    failed = []
    for r in rows:
        try:
            print(f"[{r['_row']}] {predict_run(r, args)}")
        except Exception as exc:
            traceback.print_exc()
            failed.append((r, f"{type(exc).__name__}: {exc}"))
        finally:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        print("-" * 80)
    if failed:
        print(f"{len(failed)} run(s) failed:")
        for r, err in failed:
            print(f"  [{r['_row']}] {r['run_id']}: {err.splitlines()[0] if err else ''}")
        sys.exit(1)
    print("All predictions done!")


if __name__ == "__main__":
    main()
