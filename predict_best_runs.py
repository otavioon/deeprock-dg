"""Test-set predictions of the runs listed in analysis/best_runs.csv
(analysis/leaderboard_pipeline.ipynb, "Best run of each selected configuration").

For each run (row of the CSV):

1. rebuild the model exactly as it was trained: backbone from the run's
   eval script (config.yaml: run_metadata.script / script_args, e.g.
   eval_deeplab.py) and the task / head / algorithm / normalization /
   padding of config.yaml (deeprock.main.benchmark with dry_run=True);
2. run the task's own evaluation (as `evaluate`) of the checkpoint `--ckpt`
   (default best_val: lowest val_loss) from <run_dir>/checkpoints: same test
   loader, weights (ERM++: SMA), inference (sliding window, padding) and, for
   binary tasks, threshold searched on the validation set. The test metrics
   are recomputed to <run_dir>/evaluate/<out-name>/metrics.csv and compared
   with the run's evaluate/<ckpt>/metrics.csv (printed and in info.yaml);
3. while it runs, save the prediction of every test sample, in dataset order
   (no shuffle, the same order for every model of a dataset), padding removed:
   sample i to <run_dir>/evaluate/<out-name>/predictions/<i>.npz
   (default out-name: best_val_loss) with
       prob   (C, H, W) class probabilities (softmax; sigmoid for binary tasks,
              raw output for regression), dtype --dtype (default float16)
       pred   (H, W) predicted class (argmax; prob > searched threshold for binary)
       label  (H, W) ground truth (-1 = ignored)
       image  (H, W) original input of the dataset (seismic amplitudes, before any
              normalization / padding / channel repetition; float16, or float32
              when |x| > 60000); --no-image to leave it out
       sample_no
   plus predictions/index.csv (sample_no, file, shape), predictions/info.yaml
   (run, checkpoint, task, dtype, recomputed vs original metrics; also as info.json) and
   predictions/PREDICT_DONE.

Runs whose PREDICT_DONE exists are skipped (--no-skip-done to redo them).

    python predict_best_runs.py                                  # every run of the CSV
    python predict_best_runs.py --rows 0 1 2                     # rows of the CSV (0-based)
    python predict_best_runs.py --match "deeplab__.*facies/f3/"  # run_id regex
    python predict_best_runs.py --list                           # print the rows and exit
    python predict_best_runs.py --add-images                     # add `image` to existing predictions
                                                                 # (no model run; data only)

Run from the repository root, in the training container (predict_best_runs.sh
for apptainer/singularity, locally or as a Slurm job / job array).
"""

import argparse
import copy
import csv
import importlib
import json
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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import eval_common  # noqa: E402
from deeprock import main as deeprock_main  # noqa: E402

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
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--rows", type=int, nargs="+", default=None, help="Only these CSV rows (0-based)")
    p.add_argument("--match", default=None, help="Only runs whose run_id matches this regex")
    p.add_argument("--array-index", type=int, default=None,
                   help="Only CSV row N of the selected ones (Slurm job array: $SLURM_ARRAY_TASK_ID)")
    p.add_argument("--skip-done", action=argparse.BooleanOptionalAction, default=True,
                   help="Skip runs with predictions/PREDICT_DONE (default: on)")
    p.add_argument("--no-image", action="store_true", help="Do not save the original input (`image`) in the .npz files")
    p.add_argument("--add-images", action="store_true",
                   help="Only add the original input (`image`) to existing predictions (PREDICT_DONE) "
                        "that lack it; reads the test data only (no model, no GPU needed)")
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


def find_checkpoint(run_dir: Path, ckpt: str) -> Path:
    best_val, best_train, last = deeprock_main.locate_checkpoints(run_dir / "checkpoints")
    path = {"best_val": best_val, "best_train": best_train, "last": last}[ckpt]
    if path is None:
        raise FileNotFoundError(f"No {ckpt} checkpoint in {run_dir / 'checkpoints'}")
    return path


def _remove_pad(data: torch.Tensor, pad) -> torch.Tensor:
    sl = [slice(None)] * data.ndim
    for i, p in enumerate(pad):
        sl[i - 2] = slice(p[0], p[1])
    return data[tuple(sl)]


def raw_image(dataset, idx: int) -> Optional[np.ndarray]:
    """Original input of test sample `idx` (as read from disk, before the
    normalization / padding / sliding window / channel repetition of
    DeepRockDataset.__getitem__), as a 2D array; None if not available."""
    from minerva.data.datasets.base import SimpleDataset

    ds = dataset
    while not isinstance(ds, SimpleDataset) and hasattr(ds, "dataset"):
        ds = ds.dataset
    if not isinstance(ds, SimpleDataset):
        return None
    x = SimpleDataset.__getitem__(ds, idx)[0]
    x = x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    x = np.squeeze(x)
    if x.ndim == 3:  # (C, H, W) or (H, W, C): first channel
        x = x[0] if x.shape[0] <= 4 else x[..., 0]
    if x.ndim != 2:
        return None
    x = x.astype(np.float32)
    return x.astype(np.float16) if np.nanmax(np.abs(x), initial=0) <= 60000 else x


def read_final_metrics(path: Path) -> Dict[str, float]:
    """Final (epoch-level) test metrics of an evaluate/<ckpt>/metrics.csv:
    the `epoch_test_*` / `test_loss` values of the rows with `epoch` set."""
    out: Dict[str, float] = {}
    if not path.is_file():
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if not r.get("epoch"):
                continue
            for k, v in r.items():
                if v not in ("", None) and (k.startswith("epoch_test_") or k == "test_loss"):
                    out[k] = float(v)
    return out


class PredictionSaver:
    """Saves the test predictions while the task's own evaluation runs
    (deeprock_task.eval -> trainer.test): a forward hook on the prediction
    head keeps the output of each test step, and the algorithm's test_step is
    wrapped to save it per sample, in test-loader order (= dataset order, no
    shuffle). The metrics are therefore computed exactly as by `evaluate`
    (same loader, same weights - ERM++ SMA included -, binary threshold
    searched on the validation set, ...)."""

    def __init__(self, model, deeprock_task, out_dir: Path, dtype: str, compress: bool, dataset=None):
        self.dataset = dataset  # to save the original input (`image`); None: not saved
        self.net = model.model  # DeepRockModel (the algorithm wraps it)
        self.task = deeprock_task
        self.out_dir = out_dir
        self.dtype = np.dtype(dtype)
        self.save = np.savez_compressed if compress else np.savez
        self.index = []
        self.sample_no = 0
        self.sliding = False
        self._active = False
        self._y_hat = None
        self._handle = self.net.prediction_head.register_forward_hook(self._hook)
        original = model.test_step

        def test_step(batch, batch_idx, *args, **kwargs):
            self._active, self._y_hat = True, None
            try:
                out = original(batch, batch_idx, *args, **kwargs)
            finally:
                self._active = False
            self._save_batch(batch, self._y_hat)
            return out

        model.test_step = test_step  # instance attribute: Lightning calls it

    def _hook(self, module, inputs, output):
        if self._active:
            self._y_hat = output.detach()

    def close(self):
        self._handle.remove()

    @torch.no_grad()
    def _samples(self, batch, y_hat):
        """(prob (C,H,W), label (H,W)) per sample, as DeepRockModel._single_step,
        without the padding."""
        net = self.net
        x, y, meta = batch
        if x.ndim == 5:  # sliding window: one sample, its patches as the batch
            self.sliding = True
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
        probs = net._activation_function(y_hat)
        for j in range(x.shape[0]):
            p, t = probs[j], y[j]
            if "pad" in meta:
                p = _remove_pad(p, meta["pad"][j])
            if "pad_label" in meta:
                t = _remove_pad(t, meta["pad_label"][j])
            yield p, t

    def _save_batch(self, batch, y_hat):
        if y_hat is None:
            raise RuntimeError("No prediction head output captured in test_step")
        task_type = self.task.task_type
        threshold = float(getattr(self.task, "threshold", 0.5) or 0.5)
        for prob, label in self._samples(batch, y_hat):
            prob = prob.float().cpu()
            if task_type == "multiclass":
                pred = prob.argmax(0).numpy().astype(np.uint8 if prob.shape[0] < 256 else np.int64)
            elif task_type == "binary":
                pred = (prob[0] > threshold).numpy().astype(np.uint8)
            else:
                pred = prob.numpy().astype(self.dtype)
            label = label.cpu().numpy()
            if np.issubdtype(label.dtype, np.integer):
                label = label.astype(np.int16)
            name = f"{self.sample_no}.npz"
            extra = {}
            if self.dataset is not None:
                image = raw_image(self.dataset, self.sample_no)
                if image is not None:
                    extra["image"] = image
            self.save(self.out_dir / name, prob=prob.numpy().astype(self.dtype), pred=pred, label=label,
                      sample_no=self.sample_no, **extra)
            self.index.append({"sample_no": self.sample_no, "file": name, "shape": "x".join(map(str, prob.shape))})
            self.sample_no += 1


def predict_run(row: Dict[str, str], args) -> str:
    run_dir = run_dir_of(row, args.logs_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")
    out_name = args.out_name or CKPT_NAMES[args.ckpt]
    eval_dir = run_dir / "evaluate" / out_name
    out_dir = eval_dir / "predictions"
    done = out_dir / "PREDICT_DONE"
    if args.skip_done and done.exists():
        return f"skipped (done {done.read_text().strip()}): {out_dir}"

    t0 = time.time()
    deeprock_task, model, cfg = build(run_dir, args.data_dir)
    ckpt_path = find_checkpoint(run_dir, args.ckpt)
    dataset = deeprock_task.datamodule.test_dataset
    task_type = deeprock_task.task_type
    print(f"Run {row['run_id']} (row {row['_row']})\n\tcheckpoint: {ckpt_path}\n\ttask: {cfg['task']} ({task_type}), "
          f"{len(dataset)} test samples, batch size {deeprock_task.datamodule.eval_batch_size}\n\toutput: {out_dir}")
    done.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The task's evaluation (as `evaluate`): writes evaluate/<out_name>/metrics.csv
    # (th_search.json for binary tasks) and, through the saver, the predictions
    saver = PredictionSaver(model, deeprock_task, out_dir, args.dtype, compress=not args.no_compress,
                            dataset=None if args.no_image else dataset)
    try:
        deeprock_task.eval(
            model=model,
            logs_dir=run_dir.parent,
            execution_id=int(run_dir.name),
            ckpt_path=ckpt_path,
            ckpt_name=out_name,
            accelerator="gpu" if args.device.startswith("cuda") else "cpu",
            devices=1,
            precision=cfg.get("precision") or "32-true",
        )
    finally:
        saver.close()
    if saver.sample_no != len(dataset):
        raise RuntimeError(f"{saver.sample_no} predictions for {len(dataset)} test samples")

    with open(out_dir / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_no", "file", "shape"])
        w.writeheader()
        w.writerows(saver.index)

    # recomputed test metrics vs the run's own evaluation of the same checkpoint
    recomputed = read_final_metrics(eval_dir / "metrics.csv")
    original = read_final_metrics(run_dir / "evaluate" / args.ckpt / "metrics.csv")
    main_key = f"epoch_test_{deeprock_task.default_metric}" if deeprock_task.default_metric else None
    if main_key not in recomputed:
        main_key = next(iter(sorted(recomputed)), None)
    comparison = {
        k: {"recomputed": recomputed[k], "evaluate": original.get(k),
            "diff": None if original.get(k) is None else recomputed[k] - original[k]}
        for k in sorted(recomputed)
    }
    main = comparison.get(main_key, {})
    main_text = (f"{main_key}: {main.get('recomputed'):.6f}" if main else "no test metric")
    if main and main.get("evaluate") is not None:
        main_text += f" (evaluate/{args.ckpt}: {main['evaluate']:.6f}, diff {main['diff']:+.2e})"
    print(f"\t{main_text}")

    threshold = getattr(deeprock_task, "threshold", None) if task_type == "binary" else None
    info = {
        "run_id": row["run_id"], "run_dir": str(run_dir), "csv": str(Path(args.csv).resolve()), "csv_row": row["_row"],
        "checkpoint": str(ckpt_path), "ckpt": args.ckpt, "task": cfg["task"], "task_type": task_type,
        "data_dir": str(args.data_dir), "num_samples": saver.sample_no, "prob_dtype": args.dtype,
        "prob": "softmax" if task_type == "multiclass" else ("sigmoid" if task_type == "binary" else "raw output"),
        "pred": ("argmax" if task_type == "multiclass" else
                 f"prob > {threshold} (threshold searched on validation)" if task_type == "binary" else "prob"),
        "binary_threshold": None if threshold is None else float(threshold),
        "sliding_window": saver.sliding,
        "keys": ["prob (C,H,W)", "pred (H,W)", "label (H,W), -1 = ignored", "sample_no"]
                + ([] if args.no_image else ["image (H,W), original input"]),
        "metrics_file": str(eval_dir / "metrics.csv"),
        "main_metric": main_key,
        "metrics": comparison,
        "created": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "info.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    (out_dir / "info.json").write_text(json.dumps(info, indent=1))   # read by the monitor's Visualizer
    done.write_text(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    return f"{saver.sample_no} predictions in {time.time() - t0:.0f}s, {main_text}: {out_dir}"


def test_dataset(run_dir: Path, data_dir: str):
    """Test dataset of a run's task, without building the model (no backbone,
    no checkpoint, no GPU): only the original inputs are read from it."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    task = cfg["task"]
    cls, task_kwargs = deeprock_main.TASKS[task]
    kwargs = copy.deepcopy(task_kwargs)
    for k in ("norm", "domain_norm", "model_resolution", "crop_size", "channels"):
        if cfg.get(k) is not None:
            kwargs[k] = cfg[k]
    deeprock_task = cls(data_dir=data_dir, fast_mode=False, **kwargs)
    deeprock_task.setup()
    return deeprock_task.datamodule.test_dataset


def add_images(row: Dict[str, str], args) -> str:
    """Add the original input (`image`) to the .npz files of existing predictions."""
    run_dir = run_dir_of(row, args.logs_dir)
    out_dir = run_dir / "evaluate" / (args.out_name or CKPT_NAMES[args.ckpt]) / "predictions"
    if not (out_dir / "PREDICT_DONE").exists():
        return f"skipped (no PREDICT_DONE): {out_dir}"
    files = sorted(out_dir.glob("*.npz"), key=lambda f: int(f.stem) if f.stem.isdigit() else -1)
    todo = []
    for f in files:
        if f.stem.isdigit():
            with np.load(f) as z:
                if "image" not in z.files:
                    todo.append(f)
    if not todo:
        return f"all {len(files)} samples already have `image`: {out_dir}"
    dataset = test_dataset(run_dir, args.data_dir)
    if len(dataset) != len(files):
        raise RuntimeError(f"{len(files)} prediction files for {len(dataset)} test samples")
    compressed = None
    for f in todo:
        with np.load(f) as z:
            arrays = {k: z[k] for k in z.files}
            if compressed is None:
                import zipfile
                with zipfile.ZipFile(f) as zf:
                    compressed = any(i.compress_type != zipfile.ZIP_STORED for i in zf.infolist())
        image = raw_image(dataset, int(f.stem))
        if image is None:
            raise RuntimeError(f"Original input of sample {f.stem} not available")
        if "label" in arrays and image.shape != arrays["label"].shape[-2:]:
            print(f"\twarning: sample {f.stem}: image {image.shape} vs label {arrays['label'].shape}")
        tmp = f.with_name(f.stem + ".tmp.npz")
        (np.savez_compressed if compressed else np.savez)(tmp, **arrays, image=image)
        os.replace(tmp, f)
    for name in ("info.json", "info.yaml"):
        path = out_dir / name
        if path.is_file():
            info = json.loads(path.read_text()) if name.endswith("json") else yaml.safe_load(path.read_text())
            keys = info.get("keys") or []
            if not any(str(k).startswith("image") for k in keys):
                info["keys"] = keys + ["image (H,W), original input"]
            path.write_text(json.dumps(info, indent=1) if name.endswith("json") else yaml.safe_dump(info, sort_keys=False))
    return f"added `image` to {len(todo)} samples: {out_dir}"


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
            print(f"[{r['_row']}] {(add_images if args.add_images else predict_run)(r, args)}")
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
