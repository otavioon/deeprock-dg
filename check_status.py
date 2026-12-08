from pathlib import Path
import pandas as pd
import argparse
from datetime import datetime

def get_time(path: Path):
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    formatted = mtime.strftime("%d-%m-%y %H:%M")
    return formatted, mtime

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "t", "yes", "y", "1"):
        return True
    if v.lower() in ("false", "f", "no", "n", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")

parser = argparse.ArgumentParser()

parser.add_argument(
    "--log-dir",
    "-l",
    type=str,
    required=True,
    nargs="+",
)

parser.add_argument(
    "--query",
    "-q",
    type=str,
    required=False,
)

parser.add_argument(
    "--sort",
    "-s",
    type=str,
    required=False,
    nargs="+",
    default=None
)

parser.add_argument(
    "--sort-asc",
    "-a",
    type=str2bool,
    required=False,
    nargs="+",
    default=None   ,
)

parser.add_argument(
    "--exclude-cols",
    "-e",
    type=str,
    required=False,
    nargs="+",
    default=None
)

parser.add_argument(
    "--columns",
    "-c",
    type=str,
    required=False,
    nargs="+",
    default=None,
    help="Columns to show, in this order (default: all)",
)

parser.add_argument(
    "--table-only",
    "-t",
    action="store_true",
    help="Print only the table (no args header, reversed header or row count)",
)

args = parser.parse_args()
if not args.table_only:
    print("-" * 80)
    print(f"Received args {vars(args)}")
    print("-" * 80)
    print()

if args.sort_asc is not None:
    if args.sort is None:
        raise ValueError("--sort must be defined in ascending to use --sort-asc")
    if len(args.sort) != len(args.sort_asc):
        raise ValueError("If --sort-asc is passed len of --sort and --sort-asc must match")

tasks = [
    "binary_channel_identification/cigchannel",
    "binary_channel_identification/cigchannel_augmented",
    "facies/aicrowd_seamai",
    "facies/aicrowd_seamai_augmented",
    "facies/f3",
    "facies/f3_augmented",
    "faults/thebe",
    "salt/tgs",
    "salt/tgs_augmented",
    "seismic_attribute_computation/f3/envelope",
    "seismic_attribute_computation/f3/semblance",
    "super_resolution/seismic_super_resolution"
]

stats = []

for current_log_dir in args.log_dir:
    log_dir = Path(current_log_dir)

    if not log_dir.exists():
        raise FileNotFoundError(log_dir)

    if not log_dir.is_dir():
        raise NotADirectoryError(log_dir)


    for model_dir in log_dir.iterdir():
        if not model_dir.is_dir():
            continue

        for task in tasks:
            model_task_dir = model_dir / task

            # if not model_task_dir.exists():
            #     stats.append({
            #         "model": model_dir.name,
            #         "task": task,
            #         "train_status": "not_started",
            #         "train_completed": False,
            #         "run": -1,
            #         'last_epoch': -1,
            #         "eval_status": "not_evaluated",
            #         "evalateds": ""
            #     })
            #     continue
        
            runs = [0, 1, 2]
            # for run_dir in model_task_dir.iterdir():
            for run in runs:
                run_dir =  model_task_dir / str(run)
                if not run_dir.exists():
                    stats.append({
                        "model": model_dir.name,
                        "task": task,
                        "run": run,
                        "train_status": "not_started",
                        "train_completed": False,
                        'last_epoch': -1,
                        "eval_status": "not_evaluated",
                        "evalateds": "",
                        "train_date": "",
                        "eval_date": "",
                        "anomaly": False
                    })
                    continue
                    
                anomaly = False
                train_completed = False
                train_status = ""
                train_last_updated = ""
                train_last_updated_timestamp = None
                last_epoch = 0
                if (run_dir / "TRAIN_DONE").exists():
                    train_completed = True
                
                metrics_file = run_dir / "train" / "metrics.csv"

                if not (metrics_file).exists():
                    train_status = "train_not_started"
                else:
                    (train_last_updated, train_last_updated_timestamp) = get_time(metrics_file)
                    if not train_completed:
                        train_status = "training" 
                    else:
                        train_status = "train_completed"
                    with open(metrics_file, "r", encoding="utf-8") as f:
                        lines = f.read().splitlines()

                    if len(lines) > 1: #header only
                        last_epoch = int(lines[-1].split(',')[0])
                
                eval_status = "not_evaluated"
                evals = ["best_train", "best_val", "last"]
                # evals = ["best_val"]
                evaluateds = []
                evaluate_str = ""
                eval_dir = run_dir / "evaluate"
                eval_last_updated = ""
                eval_last_updated_timestamp = None
                # Now let's check evals 
                max_eval_timestamp = None
                if (eval_dir).exists():
                    for e in evals:
                        e_metrics_file = eval_dir / e / "metrics.csv"
                        if e_metrics_file.exists():
                            evaluateds.append(e)
                            (_eval_last_updated, _eval_last_updated_timestamp) = get_time(e_metrics_file)

                            if max_eval_timestamp is None:
                                max_eval_timestamp = _eval_last_updated_timestamp
                                eval_last_updated = _eval_last_updated
                            elif max_eval_timestamp < _eval_last_updated_timestamp:
                                max_eval_timestamp = _eval_last_updated_timestamp
                                eval_last_updated = _eval_last_updated

                if max_eval_timestamp is not None:
                    eval_last_updated_timestamp = max_eval_timestamp

                    if train_last_updated_timestamp is None:
                        anomaly = True
                    elif train_last_updated_timestamp > eval_last_updated_timestamp:
                        anomaly = True

                if len(evaluateds) == 3:
                    eval_status = "all_evaluated"
                elif len(evaluateds) > 0:
                    eval_status = "some_evaluated"
                
                if evaluateds:
                    evaluate_str = ", ".join(evaluateds)

                stats.append({
                    "model": model_dir.name,
                    "task": task,
                    "run": int(run_dir.name),
                    "train_status": train_status,
                    "train_completed": train_completed,
                    'last_epoch': last_epoch,
                    "eval_status": eval_status,
                    "evalateds": evaluate_str,
                    "train_date": train_last_updated,
                    "eval_date": eval_last_updated,
                    "anomaly": anomaly  # If eval dir has time < train dir
                })


df = pd.DataFrame(stats)
original_df_size = len(df)
if args.query:
    # Use like sql: model.str.contains('deeplab') and run==0
    df = df.query(args.query).sort_values(by=["model", "task", "run"] )
else:
    df = df.sort_values(by=["train_status", "model", "task", "run"], ascending=[False, True, True, True])

if args.sort:
    if args.sort_asc:
        df = df.sort_values(by=args.sort, ascending=args.sort_asc)
    else:
        df = df.sort_values(by=args.sort)

if args.columns:
    unknown = [c for c in args.columns if c not in df.columns]
    if unknown:
        raise ValueError(f"Unknown columns {unknown}. Available: {list(df.columns)}")
    df = df[args.columns]

if args.exclude_cols:
    cols = [c for c in df.columns if c not in args.exclude_cols]
    df = df[cols]

md_str = df.to_markdown(index=False)
print(md_str)
if args.table_only:
    raise SystemExit(0)

# Print reversed header (just to help with column names at end)
header = md_str.splitlines()[0:2]
for s in reversed(header):
    print(s)

print(f"Query returned {len(df)} rows ({(len(df) / original_df_size)*100:.1f}% of total)")