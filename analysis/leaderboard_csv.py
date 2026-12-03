#!/usr/bin/env python3
"""Generate leaderboard CSVs from training logs (one row per run, or per
experiment when aggregating), with the same rules as the monitor's
Leaderboard tab. Only each run's train/metrics.csv is read.

Examples (from the repository root):

    # every run of logs/, epoch with the lowest val_loss, default metric columns
    python analysis/leaderboard_csv.py -l logs -o leaderboard.csv

    # DeepLab RSC runs that finished, mean ± std over run_no, two metrics
    python analysis/leaderboard_csv.py -l logs logs_fewshot -p "deeplab*rsc*" \\
        -s evaluated trained -m val_loss test_miou-macro --aggregate -o deeplab_rsc.csv

    # last epoch of each run, post-filter and sort, print instead of writing
    python analysis/leaderboard_csv.py -l logs -c last_epoch -q "task == 'facies'" --sort val_loss --print

    # one CSV per criterion
    for c in min_val_loss last_epoch max_val_miou-macro; do
        python analysis/leaderboard_csv.py -l logs -c $c --aggregate -o "lb_$c.csv"; done
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import AGG_STATS, leaderboard  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-l", "--log-dir", nargs="+", required=True, help="Log folder(s) to read")
    p.add_argument("-o", "--output", default="-", help="CSV file to write ('-' = standard output, the default)")
    p.add_argument("-p", "--pattern", default=None,
                   help="Run filter on the run path: wildcards (sfm*pretrain*) or regex (rsc|erm_default)")
    p.add_argument("-s", "--status", nargs="+", default=None,
                   choices=["training", "stalled", "trained", "evaluating", "evaluated", "not_started"],
                   help="Keep only runs with these statuses")
    p.add_argument("-c", "--criterion", default="min_val_loss",
                   help="Epoch kept per run: min_val_loss (default), last_epoch, min_train_loss, "
                        "min_<metric>, max_<metric>, min:<metric>, max:<metric>")
    p.add_argument("-m", "--metrics", nargs="+", default=None,
                   help="Metric columns (default: val_loss, train_loss, test_* and the criterion's metric)")
    p.add_argument("--aggregate", action="store_true",
                   help="One row per experiment (runs differing only in run_no) with statistics")
    p.add_argument("--stats", nargs="+", default=["mean", "std", "n"], choices=list(AGG_STATS),
                   help="Statistics when aggregating (default: mean std n)")
    p.add_argument("--no-split", action="store_true",
                   help="Do not split the run name into model, head, pretrain, scenario, algo, args, task, dataset, run_no")
    p.add_argument("-q", "--query", default=None, help="Post-filter (pandas DataFrame.query), e.g. \"val_loss < 0.5\"")
    p.add_argument("--sort", nargs="+", default=None, help="Sort by these columns (default: the criterion's metric, best first)")
    p.add_argument("--desc", action="store_true", help="Sort descending (with --sort)")
    p.add_argument("--columns", nargs="+", default=None, help="Keep only these columns, in this order")
    p.add_argument("--stall-minutes", type=float, default=30,
                   help="A training run with no output for longer is 'stalled' (default: 30)")
    p.add_argument("--no-regex", action="store_true", help="Pattern is wildcards/plain text only")
    p.add_argument("--print", dest="show", action="store_true", help="Also print the table")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        table = build(args)
    except (ValueError, FileNotFoundError, KeyError, NameError, SyntaxError) as e:
        # bad criterion/folder/columns, or a --query with an unknown column or bad syntax
        sys.exit(f"error: {type(e).__name__}: {e}")
    write(table, args)


def build(args):
    table = leaderboard(
        args.log_dir,
        pattern=args.pattern,
        status=args.status,
        criterion=args.criterion,
        metrics=args.metrics,
        split_name=not args.no_split,
        aggregate=args.aggregate,
        stats=args.stats,
        query=args.query,
        sort_by=args.sort,
        ascending=(not args.desc) if args.sort else None,
        stall_minutes=args.stall_minutes,
        regex=not args.no_regex,
    )
    if args.columns:
        missing = [c for c in args.columns if c not in table.columns]
        if missing:
            raise ValueError(f"Unknown columns {missing}. Available: {list(table.columns)}")
        table = table[args.columns]
    return table


def write(table, args):
    if args.output == "-":
        table.to_csv(sys.stdout, index=False)
    else:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        print(f"Wrote {len(table)} rows x {len(table.columns)} columns to {out} "
              f"(criterion: {table.attrs.get('criterion')}{', aggregated' if args.aggregate else ''})", file=sys.stderr)
    if args.show and args.output != "-":
        import pandas as pd
        with pd.option_context("display.max_columns", 50, "display.width", 250):
            print(table.to_string(index=False), file=sys.stderr)


if __name__ == "__main__":
    main()
