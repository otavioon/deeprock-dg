"""Smoke test of the MLflow registry models (models_registry.csv): train each
model for a few short epochs on a few tasks and summarize the ones that crash.

    python test_registry_models.py                                  # all models, default tasks
    python test_registry_models.py --models sfm-vitmae-vitb-224 --tasks salt:tgs
    python test_registry_models.py --pretrain dinov3 --head linear

Training uses the regular eval scripts (eval_<pretrain>.py, eval_common.run)
with `fast_mode` (10 train / 10 val batches per epoch) for --epochs epochs
(default 3); only the train stage is run. Logs go to --logs-dir (default
logs_test_registry/), which is deleted first unless --keep. The summary
(model x task: OK / CRASH + error) is printed and written to
<logs-dir>/summary.txt. Exit code 1 if anything crashed.

Needs spfm and the MLflow registry (spfm+mlflow container), see test_registry_models.sh.
"""

import argparse
import importlib
import os
import shutil
import sys
import time
import traceback

import eval_common
from deeprock.backbones.registry import read_registry

DEFAULT_TASKS = ["facies:f3", "facies:aicrowd_seamai", "salt:tgs"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None, help="Registry names (default: all)")
    parser.add_argument("--pretrain", nargs="+", default=None, help="Only these families (sfm, ncs, dinov2, dinov3)")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--head", default="pup")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--algorithm-config", default="erm_fixed")
    parser.add_argument("--batch-size-finder", action=argparse.BooleanOptionalAction, default=False,
                        help="Run the batch size finder before training (default: off)")
    parser.add_argument("--logs-dir", default="logs_test_registry")
    parser.add_argument("--keep", action="store_true", help="Do not delete --logs-dir first")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = read_registry()
    if args.models:
        unknown = set(args.models) - {r["registry"] for r in rows}
        if unknown:
            sys.exit(f"Not in models_registry.csv: {sorted(unknown)}")
        rows = [r for r in rows if r["registry"] in args.models]
    if args.pretrain:
        rows = [r for r in rows if r["pretrain"] in args.pretrain]
    if not rows:
        sys.exit("No model selected")
    if os.path.isdir(args.logs_dir) and not args.keep:
        shutil.rmtree(args.logs_dir)

    eval_common.REGULAR_EPOCHS = args.epochs  # read by eval_common.experiments()
    results = []  # (model, task, status, seconds, error)
    for row in rows:
        model, pretrain = row["registry"], row["pretrain"]
        spec = importlib.import_module(f"eval_{pretrain}").SPEC
        spec.logs_root["regular"] = args.logs_dir
        spec.eval_defaults["regular"] = {
            **spec.eval_defaults.get("regular", {}),
            "fast_mode": True,           # 10 train / val / test batches per epoch
            "skip_completed": False,
            "progress_bar_refresh_rate": 5,
        }
        for task in args.tasks:
            print("#" * 100, f"\n# {model} ({pretrain}, {row['backbone']}) - {task}\n" + "#" * 100, flush=True)
            argv = [
                "--eval", "regular", "--model", model, "--tasks", task,
                "--prediction-head", args.head, "--lr", str(args.lr),
                "--algorithm_config", args.algorithm_config, "--stages", "train",
                "--no-lr-plateau",
                "--batch-size-finder" if args.batch_size_finder else "--no-batch-size-finder",
            ]
            start = time.time()
            try:
                failed = eval_common.run(spec, script=f"eval_{pretrain}.py", argv=argv)
                error = failed[0]["error"] if failed else ""
            except BaseException as exc:  # e.g. argparse errors (SystemExit)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                traceback.print_exc()
                error = f"{type(exc).__name__}: {exc}"
            results.append((model, task, "CRASH" if error else "OK", time.time() - start, error))

    width = max(len(r[0]) for r in results)
    twidth = max(len(r[1]) for r in results)
    lines = [f"Registry models smoke test: {args.epochs} epochs x 10 train/val batches, head {args.head}, "
             f"{args.algorithm_config}, lr {args.lr}", ""]
    lines += [f"{'model':<{width}}  {'task':<{twidth}}  status  time(s)  error", "-" * (width + twidth + 40)]
    for model, task, status, secs, error in results:
        err = error.strip().splitlines()[-1][:200] if error else ""
        lines.append(f"{model:<{width}}  {task:<{twidth}}  {status:<6}  {secs:7.0f}  {err}")
    crashed = [r for r in results if r[2] != "OK"]
    lines += ["", f"{len(results) - len(crashed)} / {len(results)} OK"]
    if crashed:
        lines.append("Crashed: " + ", ".join(sorted({f'{m} ({t})' for m, t, *_ in crashed})))
    summary = "\n".join(lines)
    print("\n" + "=" * 100 + "\n" + summary)
    os.makedirs(args.logs_dir, exist_ok=True)
    with open(os.path.join(args.logs_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    sys.exit(1 if crashed else 0)


if __name__ == "__main__":
    main()
