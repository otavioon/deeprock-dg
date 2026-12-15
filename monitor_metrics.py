#!/usr/bin/env python3
"""Interactive monitor for DeepRock training metrics.

Serves a local web page that lists the runs under one or more log folders
(any `<run>/train/metrics.csv`; evaluation results in `<run>/evaluate/` and
other run subfolders are never read as metrics), and plots any logged metric
as line charts
(x = epoch, with the step in parenthesis). Several panes can show different
metrics of the same runs. Files are re-read on every refresh, so the page
follows runs that are still training. Empty cells (Lightning writes partial
rows) and non-numeric values are ignored.

Usage (from the repository root):

    python monitor_metrics.py                         # logs/, logs_fewshot/, ... (those that exist)
    python monitor_metrics.py --log-dir logs logs_teste --port 8050
    # on a cluster node, then from your machine:
    ssh -L 8050:localhost:8050 <node>                 # open http://localhost:8050

Only the Python standard library is needed. The server listens on 127.0.0.1
unless `--host` says otherwise. It only reads metrics.csv files of runs found
under the given folders (or folders added from the page). The x after a
folder name in the page stops watching it (nothing is deleted).

The Visualizer tab (monitor_visualizer.js) shows the test-set predictions
written by predict_best_runs.py (<run>/evaluate/<name>/predictions/<i>.npz):
predicted labels, probabilities, ground truth, comparisons between runs.

The leaderboard's "Delete…" button removes run folders (rm -rf). The server
only deletes folders it listed as runs, inside its log folders, and then the
parent folders left empty (up to the log folder). `--no-delete` disables it.
"""

import argparse
import ast
import csv
import gzip
import json
import math
import os
import shutil
import sys
import threading
import struct
import time
import webbrowser
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

# The page sits next to this script (resolved at run time, so the server works
# from any working directory; no absolute path is stored anywhere).
HTML_FILE = Path(__file__).parent / "monitor_metrics.html"
# Prediction visualizer (Visualizer tab), loaded by the page
VIZ_FILE = Path(__file__).parent / "monitor_visualizer.js"
DEFAULT_ROOTS = ["logs", "logs_fewshot", "logs_fewshot_sfm", "logs_teste"]
# x-axis columns: never plotted as metrics
INDEX_COLUMNS = {"epoch", "step"}


class MetricsStore:
    """Finds runs under the log roots and parses (cached) metrics.csv files."""

    def __init__(self, roots: List[Path]):
        self.lock = threading.Lock()
        self.roots: List[Path] = []
        self.runs: Dict[str, Path] = {}  # run id -> run dir
        self._cache: Dict[Path, Tuple[float, int, dict]] = {}
        for root in roots:
            self.add_root(root)

    # ------------------------------------------------------------------ #
    def add_root(self, root: Path) -> Path:
        root = Path(root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"Not a directory: {root}")
        root = root.resolve()
        with self.lock:
            if root not in self.roots:
                self.roots.append(root)
        return root

    def remove_root(self, root: str) -> str:
        """Stop watching a log folder (given as displayed by /api/runs or as a
        path). Its runs disappear from the next scan; no file is touched."""
        with self.lock:
            match = next((r for r in self.roots if self._display(r) == root), None)
            if match is None:
                try:
                    resolved = Path(root).expanduser().resolve()
                except (OSError, RuntimeError):
                    resolved = None
                match = next((r for r in self.roots if r == resolved), None)
            if match is None:
                raise KeyError(f"Not a watched folder: {root}")
            self.roots.remove(match)
        return self._display(match)

    @staticmethod
    def _display(path: Path) -> str:
        try:
            return str(path.relative_to(Path.cwd()))
        except ValueError:
            return str(path)

    EVALS = ("best_train", "best_val", "last")

    @staticmethod
    def _mtime(path: Path) -> Optional[float]:
        try:
            return path.stat().st_mtime
        except OSError:
            return None

    @staticmethod
    def _stamp(path: Path) -> Optional[str]:
        """Text of a stage marker file (benchmark() writes a timestamp)."""
        try:
            return path.read_text(encoding="utf-8").strip()[:40] or None
        except OSError:
            return None

    @staticmethod
    def _planned(run_dir: Path) -> Dict[str, Optional[int]]:
        """Planned epochs/steps from run_info.yaml ("loop" section), without a YAML dependency."""
        import re
        out: Dict[str, Optional[int]] = {"planned_epochs": None, "planned_steps": None}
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

    def _run_info(self, root: Path, run_dir: Path) -> dict:
        """Lifecycle of a run, from its files (same rules as check_status.py):
        not_started, training, trained (TRAIN_DONE), evaluating (some
        evaluate/<ckpt>/metrics.csv, no EVALUATE_DONE), evaluated (EVALUATE_DONE)."""
        metrics_file = run_dir / "train" / "metrics.csv"
        metrics_mtime = self._mtime(metrics_file)
        evaluated = [e for e in self.EVALS if (run_dir / "evaluate" / e / "metrics.csv").exists()]
        eval_mtimes = [m for m in (self._mtime(run_dir / "evaluate" / e / "metrics.csv") for e in evaluated) if m]
        if (run_dir / "EVALUATE_DONE").exists():
            status = "evaluated"
        elif (run_dir / "TRAIN_DONE").exists():
            status = "evaluating" if evaluated else "trained"
        elif metrics_mtime is not None or (run_dir / "TRAIN_START").exists():
            status = "training"
        else:
            status = "not_started"
        # last activity: metrics (per epoch) and stdout/stderr copies (progress bar)
        activity = [m for m in [metrics_mtime, self._mtime(run_dir / "TRAIN_START"),
                                *[self._mtime(p) for p in (run_dir / "outputs").glob("*.log")]] if m]
        return {
            "id": self._display(run_dir),
            "root": self._display(root),
            "name": str(run_dir.relative_to(root)),
            "status": status,
            "mtime": metrics_mtime or (max(activity) if activity else self._mtime(run_dir) or 0),
            "activity_mtime": max(activity) if activity else None,
            "train_started": self._stamp(run_dir / "TRAIN_START"),
            "train_done": self._stamp(run_dir / "TRAIN_DONE"),
            "evaluate_done": self._stamp(run_dir / "EVALUATE_DONE"),
            "evaluated": evaluated,
            # an evaluation older than the training it should evaluate (check_status.py "anomaly")
            "anomaly": bool(eval_mtimes and metrics_mtime and metrics_mtime > max(eval_mtimes)),
            # evaluate/<name>/predictions written by predict_best_runs.py (finished ones)
            "predictions": sorted(p.parent.parent.name for p in (run_dir / "evaluate").glob("*/predictions/PREDICT_DONE")),
            **self._planned(run_dir),
        }

    # Folders a run writes into: anything below them is part of that run
    # (evaluate/<ckpt>/metrics.csv, device stats, stdout copies, ...), never a run.
    RUN_SUBFOLDERS = {"train", "evaluate", "device_stats", "outputs", "checkpoints"}

    def _run_dirs(self, root: Path, candidates) -> List[Path]:
        """Keep real run folders: a run's values come only from its own
        <run>/train/metrics.csv. Drops matches inside a run's subfolders (e.g.
        a "train" folder under evaluate/ or outputs/) and folders nested in
        another run."""
        kept = []
        for run_dir in candidates:
            try:
                parts = run_dir.relative_to(root).parts
            except ValueError:
                continue
            if any(part in self.RUN_SUBFOLDERS for part in parts):
                continue
            kept.append(run_dir)
        kept_set = set(kept)
        return [d for d in kept if not any(parent in kept_set for parent in d.parents)]

    def scan(self) -> List[dict]:
        runs = []
        found: Dict[str, Path] = {}
        for root in list(self.roots):
            # runs with metrics, and runs that started but have not logged yet
            candidates = {p.parent.parent for p in root.rglob("train/metrics.csv")}
            candidates |= {p.parent for p in root.rglob("TRAIN_START")}
            for run_dir in sorted(self._run_dirs(root, candidates)):
                run_id = self._display(run_dir)
                if run_id in found:
                    continue
                found[run_id] = run_dir
                try:
                    runs.append(self._run_info(root, run_dir))
                except OSError:
                    continue
        with self.lock:
            self.runs = found
        return runs

    # ------------------------------------------------------------------ #
    @staticmethod
    def _number(value: Optional[str]) -> Optional[float]:
        if value is None or value == "":
            return None
        try:
            number = float(value)
        except ValueError:
            return None
        return number if math.isfinite(number) else None

    def _parse(self, path: Path) -> dict:
        # metric -> {(epoch, step): value}. A metric logged in several rows of
        # the same (epoch, step) (Lightning's default CSV writes train_loss on
        # both the validation-end and the train-epoch-end row) keeps one point:
        # the last value written.
        points: Dict[str, Dict[Tuple, float]] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epoch = self._number(row.get("epoch"))
                step = self._number(row.get("step"))
                if epoch is None and step is None:
                    continue
                for key, raw in row.items():
                    if key is None or key in INDEX_COLUMNS:
                        continue
                    value = self._number(raw)
                    if value is None:
                        continue  # null / empty / non-numeric cell
                    points.setdefault(key, {})[(epoch, step)] = value
        order = lambda p: (p[1] if p[1] is not None else -1, p[0] if p[0] is not None else -1)
        series = {
            key: sorted(([e, s, v] for (e, s), v in pts.items()), key=order)
            for key, pts in points.items()
        }
        return {"series": series}

    def metrics(self, run_id: str) -> dict:
        with self.lock:
            run_dir = self.runs.get(run_id)
        if run_dir is None:
            self.scan()
            with self.lock:
                run_dir = self.runs.get(run_id)
        if run_dir is None:
            raise KeyError(run_id)
        path = run_dir / "train" / "metrics.csv"
        stat = path.stat()
        cached = self._cache.get(path)
        if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
            data = cached[2]
        else:
            data = self._parse(path)
            self._cache[path] = (stat.st_mtime, stat.st_size, data)
        return {"id": run_id, "mtime": stat.st_mtime, **data}

    def _parse_evaluation(self, path: Path) -> Optional[dict]:
        """Final result of evaluate/<ckpt>/metrics.csv: the row(s) logged at
        the end of the test epoch (with `epoch` set; the other rows are per
        batch). `epoch_test_<metric>` is reported as `test_<metric>`, like
        train/metrics.csv. None while the evaluation has not finished."""
        vals: Dict[str, float] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if self._number(row.get("epoch")) is None:
                    continue
                for key, raw in row.items():
                    if key is None or key in INDEX_COLUMNS:
                        continue
                    value = self._number(raw)
                    if value is not None:
                        vals[key[len("epoch_"):] if key.startswith("epoch_test_") else key] = value
        return {"vals": vals} if vals else None

    def delete_runs(self, run_ids: List[str]) -> dict:
        """rm -rf the run folders of `run_ids` (known runs only, inside a log
        root, never a root itself), then remove the parent folders left empty,
        up to the root. Returns {"deleted": [...], "errors": {id: message}}."""
        self.scan()
        deleted, errors = [], {}
        for run_id in run_ids:
            with self.lock:
                run_dir = self.runs.get(run_id)
            if run_dir is None:
                errors[run_id] = "not a known run"
                continue
            run_dir = run_dir.resolve()
            root = next((r for r in self.roots if run_dir != r and r in run_dir.parents), None)
            if root is None or run_dir.is_symlink():
                errors[run_id] = "not inside a log folder"
                continue
            try:
                shutil.rmtree(run_dir)
            except OSError as e:
                errors[run_id] = str(e)
                continue
            deleted.append(run_id)
            parent = run_dir.parent
            while parent != root and root in parent.parents:
                try:
                    parent.rmdir()  # only if empty
                except OSError:
                    break
                parent = parent.parent
        with self.lock:
            for run_id in deleted:
                self.runs.pop(run_id, None)
        return {"deleted": deleted, "errors": errors}

    def run_dir(self, run_id: str) -> Path:
        with self.lock:
            run_dir = self.runs.get(run_id)
        if run_dir is None:
            self.scan()
            with self.lock:
                run_dir = self.runs.get(run_id)
        if run_dir is None:
            raise KeyError(run_id)
        return run_dir

    def evaluations(self, run_id: str) -> dict:
        """{ckpt_name: {"vals": {...}, "mtime"}} for every evaluate/<ckpt>/metrics.csv of the run."""
        with self.lock:
            run_dir = self.runs.get(run_id)
        if run_dir is None:
            self.scan()
            with self.lock:
                run_dir = self.runs.get(run_id)
        if run_dir is None:
            raise KeyError(run_id)
        out = {}
        for path in sorted((run_dir / "evaluate").glob("*/metrics.csv")):
            try:
                stat = path.stat()
                cached = self._cache.get(path)
                if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
                    data = cached[2]
                else:
                    data = self._parse_evaluation(path)
                    self._cache[path] = (stat.st_mtime, stat.st_size, data)
            except (OSError, csv.Error):
                continue
            if data is not None:
                out[path.parent.name] = {**data, "mtime": stat.st_mtime}
        return {"id": run_id, "evaluations": out}


# ---------------------------------------------------------------------- #
# Predictions (predict_best_runs.py): <run>/evaluate/<name>/predictions/<i>.npz
# ---------------------------------------------------------------------- #
def _read_npy(data: bytes) -> Tuple[dict, bytes]:
    """(header {descr, fortran_order, shape}, raw array bytes) of a .npy file."""
    if data[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy file")
    major = data[6]
    if major == 1:
        (hlen,), start = struct.unpack("<H", data[8:10]), 10
    else:
        (hlen,), start = struct.unpack("<I", data[8:12]), 12
    header = ast.literal_eval(data[start:start + hlen].decode("latin1"))
    return header, data[start + hlen:]


def _pred_dir(run_dir: Path, pred: str) -> Path:
    if not pred or "/" in pred or "\\" in pred or pred.startswith("."):
        raise ValueError(f"invalid predictions name: {pred!r}")
    path = run_dir / "evaluate" / pred / "predictions"
    if not path.is_dir():
        raise FileNotFoundError(f"No predictions in {path}")
    return path


def _simple_yaml(text: str) -> dict:
    """Top-level `key: scalar` pairs of a YAML file (info.yaml), no dependency."""
    out = {}
    for line in text.splitlines():
        if not line or line[0] in " -#" or ":" not in line:
            continue
        key, _, value = line.partition(":")
        value = value.strip().strip("'\"")
        if not value:
            continue
        try:
            out[key.strip()] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key.strip()] = {"true": True, "false": False, "null": None}.get(value, value)
    return out


def prediction_info(run_dir: Path, pred: str) -> dict:
    """Summary of a predictions folder: info.yaml (scalars), number of
    samples, arrays and their dtype/shape (from sample 0)."""
    path = _pred_dir(run_dir, pred)
    info = {}
    if (path / "info.json").is_file():
        info = json.loads((path / "info.json").read_text(encoding="utf-8"))
    elif (path / "info.yaml").is_file():
        info = _simple_yaml((path / "info.yaml").read_text(encoding="utf-8"))
    samples = []
    if (path / "index.csv").is_file():
        with open(path / "index.csv", newline="", encoding="utf-8") as f:
            samples = [r for r in csv.DictReader(f)]
    if not samples:
        files = sorted(path.glob("*.npz"), key=lambda p: int(p.stem) if p.stem.isdigit() else -1)
        samples = [{"sample_no": p.stem, "file": p.name} for p in files if p.stem.isdigit()]
    arrays = {}
    if samples:
        with zipfile.ZipFile(path / samples[0]["file"]) as z:
            for name in z.namelist():
                with z.open(name) as f:
                    head = f.read(512)
                try:
                    header, _ = _read_npy(head)
                except (ValueError, SyntaxError):
                    continue
                arrays[name[:-4] if name.endswith(".npy") else name] = {
                    "dtype": header["descr"], "shape": list(header["shape"])}
    prob = arrays.get("prob", {}).get("shape") or []
    # test metrics of the whole test set (recomputed while predicting; else the run's evaluate)
    metrics = {}
    for name, v in (info.get("metrics") or {}).items():
        val = v.get("recomputed", v.get("evaluate")) if isinstance(v, dict) else v
        if isinstance(val, (int, float)):
            metrics[name.replace("epoch_test_", "test_")] = val
    return {
        "pred": pred,
        "num_samples": len(samples),
        "task": info.get("task"),
        "task_type": info.get("task_type"),
        "num_classes": prob[0] if len(prob) == 3 else None,
        "binary_threshold": info.get("binary_threshold"),
        "main_metric": (info.get("main_metric") or "").replace("epoch_test_", "test_") or None,
        "metrics": metrics,
        "has_image": "image" in arrays,
        "checkpoint": info.get("checkpoint"),
        "ckpt": info.get("ckpt"),
        "arrays": arrays,
        "shapes": sorted({s.get("shape") for s in samples if s.get("shape")}),
    }


def prediction_sample(run_dir: Path, pred: str, sample: int, names: List[str]) -> bytes:
    """Arrays of one sample as one binary blob: uint32 (little endian) JSON
    header length, the JSON header {"arrays": {name: {dtype, shape, offset,
    nbytes, fortran}}} padded to 8 bytes, then the raw arrays (8-byte aligned)."""
    path = _pred_dir(run_dir, pred) / f"{int(sample)}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"No sample {sample} in {path.parent}")
    chunks, meta, offset = [], {}, 0
    with zipfile.ZipFile(path) as z:
        available = {n[:-4] if n.endswith(".npy") else n: n for n in z.namelist()}
        for name in names:
            if name not in available:
                continue
            header, raw = _read_npy(z.read(available[name]))
            pad = (-offset) % 8
            if pad:
                chunks.append(b"\0" * pad)
                offset += pad
            meta[name] = {"dtype": header["descr"], "shape": list(header["shape"]),
                          "fortran": bool(header.get("fortran_order")), "offset": offset, "nbytes": len(raw)}
            chunks.append(raw)
            offset += len(raw)
    head = json.dumps({"arrays": meta, "sample": int(sample)}).encode("utf-8")
    head += b" " * ((-(4 + len(head))) % 8)
    return struct.pack("<I", len(head)) + head + b"".join(chunks)


class ViewsStore:
    """Named views (log folders, runs, panes, ...) and default display
    settings saved by the page, kept in one JSON file ({"views": {...},
    "settings": {...}}) so they are shared by every browser/PC that opens the
    monitor."""

    MAX_NAME = 80

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def _read_all(self) -> dict:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _read(self) -> Dict[str, dict]:
        views = self._read_all().get("views", {})
        return views if isinstance(views, dict) else {}

    def _write_all(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: never a half-written file

    def _write(self, views: Dict[str, dict]) -> None:
        data = self._read_all()   # keep the settings
        data["views"] = views
        self._write_all(data)

    def get_settings(self) -> dict:
        with self.lock:
            settings = self._read_all().get("settings", {})
        return settings if isinstance(settings, dict) else {}

    def save_settings(self, settings: dict) -> None:
        if not isinstance(settings, dict):
            raise ValueError("Settings must be an object")
        with self.lock:
            data = self._read_all()
            data["settings"] = settings
            self._write_all(data)

    def list(self) -> List[dict]:
        with self.lock:
            views = self._read()
        return [{"name": name, **view} for name, view in sorted(views.items(), key=lambda kv: kv[0].lower())]

    def save(self, name: str, view: dict) -> None:
        name = (name or "").strip()
        if not name or len(name) > self.MAX_NAME:
            raise ValueError(f"View name must have 1-{self.MAX_NAME} characters")
        if not isinstance(view, dict):
            raise ValueError("View must be an object")
        view = {k: v for k, v in view.items() if k != "name"}
        view["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.lock:
            views = self._read()
            views[name] = view
            self._write(views)

    def delete(self, name: str) -> None:
        with self.lock:
            views = self._read()
            if views.pop(name, None) is not None:
                self._write(views)


def make_handler(store: MetricsStore, views: ViewsStore, allow_delete: bool = True):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, status=HTTPStatus.OK):
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def _send_binary(self, body: bytes):
            """Binary body, gzip-compressed when the browser accepts it
            (predictions compress well; helps through an ssh tunnel)."""
            gz = "gzip" in (self.headers.get("Accept-Encoding") or "")
            if gz:
                body = gzip.compress(body, compresslevel=1)
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        MAX_BODY = 1 << 20  # 1 MiB

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if length > self.MAX_BODY:
                    self._json({"error": "request too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
                if path.endswith("/api/views"):
                    views.save(body.get("name", ""), body.get("view"))
                elif path.endswith("/api/delete_view"):
                    views.delete(str(body.get("name", "")))
                elif path.endswith("/api/settings"):
                    views.save_settings(body.get("settings"))
                    self._json({"settings": views.get_settings()})
                    return
                elif path.endswith("/api/delete_runs"):
                    if not allow_delete:
                        self._json({"error": "deleting is disabled (monitor started with --no-delete)"}, HTTPStatus.FORBIDDEN)
                        return
                    ids = body.get("runs")
                    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
                        raise ValueError("'runs' must be a list of run ids")
                    result = store.delete_runs(ids)
                    print(f"Deleted {len(result['deleted'])} run folder(s)"
                          + (f", {len(result['errors'])} error(s)" if result["errors"] else ""), flush=True)
                    self._json(result)
                    return
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._json({"file": str(views.path), "views": views.list()})
            except ValueError as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            except Exception as e:  # keep serving
                self._json({"error": repr(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            # Routes match by suffix, so the monitor also works behind a proxy
            # that keeps a path prefix (e.g. /proxy/8050/api/runs).
            path = url.path
            try:
                if path.endswith("/api/runs"):
                    url_path = "/api/runs"
                elif path.endswith("/api/add_root"):
                    url_path = "/api/add_root"
                elif path.endswith("/api/remove_root"):
                    url_path = "/api/remove_root"
                elif path.endswith("/api/metrics"):
                    url_path = "/api/metrics"
                elif path.endswith("/api/evaluations"):
                    url_path = "/api/evaluations"
                elif path.endswith("/api/views"):
                    url_path = "/api/views"
                elif path.endswith("/api/settings"):
                    url_path = "/api/settings"
                elif path.endswith("/api/pred_info"):
                    url_path = "/api/pred_info"
                elif path.endswith("/api/pred_sample"):
                    url_path = "/api/pred_sample"
                elif path.endswith("/monitor_visualizer.js"):
                    url_path = "/monitor_visualizer.js"
                elif path.endswith("/") or path.endswith("/index.html"):
                    url_path = "/"
                else:
                    url_path = path
                if url_path == "/":
                    if not HTML_FILE.is_file():
                        msg = (
                            f"Page not found: {HTML_FILE.name} must be next to monitor_metrics.py "
                            f"({HTML_FILE.parent}). Commit it and pull on this machine, or copy it there."
                        )
                        self._send(HTTPStatus.INTERNAL_SERVER_ERROR, msg.encode("utf-8"), "text/plain; charset=utf-8")
                        return
                    self._send(HTTPStatus.OK, HTML_FILE.read_bytes(), "text/html; charset=utf-8")
                elif url_path == "/api/runs":
                    runs = store.scan()
                    self._json(
                        {
                            "roots": [store._display(r) for r in store.roots],
                            "runs": runs,
                            "time": time.time(),
                            "can_delete": allow_delete,
                        }
                    )
                elif url_path == "/api/add_root":
                    root = store.add_root(Path(query.get("path", [""])[0]))
                    self._json({"root": store._display(root)})
                elif url_path == "/api/remove_root":
                    try:
                        self._json({"removed": store.remove_root(query.get("path", [""])[0])})
                    except KeyError as e:
                        self._json({"error": str(e.args[0])}, HTTPStatus.BAD_REQUEST)
                elif url_path == "/api/settings":
                    self._json({"settings": views.get_settings()})
                elif url_path == "/monitor_visualizer.js":
                    if not VIZ_FILE.is_file():
                        self._send(HTTPStatus.NOT_FOUND, b"// monitor_visualizer.js not found", "text/javascript")
                    else:
                        self._send(HTTPStatus.OK, VIZ_FILE.read_bytes(), "text/javascript; charset=utf-8")
                elif url_path == "/api/pred_info":
                    out = {}
                    for item in query.get("item", []):   # "<run id>|<predictions name>"
                        run_id, _, pred = item.rpartition("|")
                        try:
                            out[item] = prediction_info(store.run_dir(run_id), pred)
                        except (KeyError, OSError, ValueError, zipfile.BadZipFile) as e:
                            out[item] = {"error": str(e)}
                    self._json({"items": out})
                elif url_path == "/api/pred_sample":
                    run_dir = store.run_dir(query.get("run", [""])[0])
                    names = [n for n in query.get("arrays", ["pred,label"])[0].split(",") if n]
                    self._send_binary(prediction_sample(run_dir, query.get("pred", [""])[0],
                                                        int(query.get("sample", ["0"])[0]), names))
                elif url_path == "/api/views":
                    self._json({"file": str(views.path), "views": views.list()})
                elif url_path == "/api/metrics":
                    ids = query.get("run", [])
                    out = {}
                    for run_id in ids:
                        try:
                            out[run_id] = store.metrics(run_id)
                        except (KeyError, OSError) as e:
                            out[run_id] = {"id": run_id, "error": str(e), "series": {}}
                    self._json({"runs": out, "time": time.time()})
                elif url_path == "/api/evaluations":
                    out = {}
                    for run_id in query.get("run", []):
                        try:
                            out[run_id] = store.evaluations(run_id)
                        except (KeyError, OSError) as e:
                            out[run_id] = {"id": run_id, "error": str(e), "evaluations": {}}
                    self._json({"runs": out, "time": time.time()})
                else:
                    self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (FileNotFoundError, KeyError, ValueError, zipfile.BadZipFile) as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            except Exception as e:  # keep serving
                self._json({"error": repr(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--log-dir", "-l", nargs="+", default=None,
        help=f"Log folders to scan (default: those of {DEFAULT_ROOTS} that exist)",
    )
    parser.add_argument("--port", "-p", type=int, default=8050)
    parser.add_argument("--host", default="127.0.0.1", help="Use 0.0.0.0 to listen on all interfaces")
    parser.add_argument("--open", action="store_true", help="Open the page in a browser")
    parser.add_argument(
        "--no-delete", action="store_true",
        help="Disable the page's Delete button (the server refuses to delete run folders)",
    )
    parser.add_argument(
        "--views-file", default="monitor_views.json",
        help="JSON file where the page's saved views are kept (default: ./monitor_views.json)",
    )
    args = parser.parse_args(argv)

    roots = args.log_dir or [d for d in DEFAULT_ROOTS if os.path.isdir(d)]
    store = MetricsStore([])
    for root in roots:
        try:
            store.add_root(Path(root))
        except FileNotFoundError as e:
            print(f"WARNING: {e}", file=sys.stderr)
    if not store.roots:
        print("No log folder found yet; add one from the page.", file=sys.stderr)

    views = ViewsStore(Path(args.views_file).expanduser().resolve())
    server = ThreadingHTTPServer((args.host, args.port), make_handler(store, views, allow_delete=not args.no_delete))
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"DeepRock metrics monitor on {url}")
    print(f"Watching: {', '.join(store._display(r) for r in store.roots) or '(none)'}")
    print(f"Views file: {views.path}")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
