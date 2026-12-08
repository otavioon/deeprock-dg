"""Rename experiment folders from the old naming to the current one.

Old:  <model>_<head>_<pretrain>_<scenario>[_lr=<lr>]_algo=<config>[_subset=<type>__<size>]
New:  <model>__<head>__<pretrain>__<scenario>__lr=<lr>__algo=<config>[__subset=<type>__<size>]

Old folders without `_lr=` used the default learning rate (1e-4 -> lr=0.0001).
The model may contain "_" (registry names): the last three "_" parts before
the first key=value are head, pretrain and scenario.

Only the experiment folders (direct children of each log root) are renamed;
inside them, the old name is also replaced in config.yaml and run_info.yaml
(logs_dir and similar fields). Dry run by default:

    python rename_log_folders.py                       # show what would change (logs*, logs_fewshot*)
    python rename_log_folders.py --apply               # rename
    python rename_log_folders.py logs logs_fewshot_sfm --apply

A folder is skipped (and reported) when the new name already exists, or when
its name cannot be parsed. Do not run it while jobs write to these folders.
"""

import argparse
import glob
import os
import re
import sys
from typing import List, Optional, Tuple

DEFAULT_LR = 1e-4
TEXT_FILES = ("config.yaml", "run_info.yaml")
_KEY = r"[A-Za-z][A-Za-z0-9-]*="


def new_name(old: str) -> Optional[str]:
    """New folder name for an old-format name; None if `old` is already in
    the new format or is not an experiment folder name."""
    if len(old.split("__")) >= 5 or "_algo=" not in old:
        return None
    m = re.search(rf"_{_KEY}", old)
    prefix, arg_str = old[: m.start()], old[m.start() + 1:]
    parts = prefix.rsplit("_", 3)  # model (may contain "_"), head, pretrain, scenario
    if len(parts) != 4 or parts[2] not in ("pretrain", "random") or parts[3] not in ("fullft", "freeze"):
        return None
    kv: List[Tuple[str, str]] = []
    for part in re.split(rf"_(?={_KEY})", arg_str):
        k, _, v = part.partition("=")
        kv.append((k, v))
    # fewshot: "subset=random__perc=10" -> ("subset", "random_"), ("perc", "10")
    kv = [(k, v.rstrip("_")) for k, v in kv]
    keys = [k for k, _ in kv]
    if "algo" not in keys:
        return None
    if "lr" not in keys:
        kv.insert(0, ("lr", str(DEFAULT_LR)))
    # order: lr, algo, then the rest (subset, ...), as eval_common builds them
    order = {"lr": 0, "algo": 1}
    kv.sort(key=lambda item: order.get(item[0], 2))
    return "__".join([*parts, *(f"{k}={v}" for k, v in kv)])


def default_roots() -> List[str]:
    return sorted(d for d in glob.glob("logs*") if os.path.isdir(d))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="*", help="Log roots (default: every logs* folder here)")
    parser.add_argument("--apply", action="store_true", help="Rename (default: dry run)")
    args = parser.parse_args()
    roots = args.roots or default_roots()
    if not roots:
        print("No log root found")
        return 1

    renamed = skipped = 0
    for root in roots:
        for old in sorted(os.listdir(root)):
            old_path = os.path.join(root, old)
            if not os.path.isdir(old_path):
                continue
            new = new_name(old)
            if new is None:
                continue
            new_path = os.path.join(root, new)
            if os.path.exists(new_path):
                print(f"SKIP (exists)  {old_path}\n           ->  {new_path}")
                skipped += 1
                continue
            print(f"{'RENAME' if args.apply else 'WOULD RENAME'}  {old_path}\n           ->  {new_path}")
            renamed += 1
            if not args.apply:
                continue
            os.rename(old_path, new_path)
            for name in TEXT_FILES:
                for path in glob.glob(os.path.join(glob.escape(new_path), "**", name), recursive=True):
                    with open(path, encoding="utf-8") as f:
                        text = f.read()
                    # the whole folder name only (not a longer name that starts with it)
                    updated = re.sub(rf"(?<![^/\s'\"]){re.escape(old)}(?![^/\s'\"])", new, text)
                    if updated != text:
                        with open(path, "w", encoding="utf-8") as f:
                            f.write(updated)

    action = "renamed" if args.apply else "to rename (dry run; --apply to rename)"
    print(f"\n{renamed} folder(s) {action}, {skipped} skipped (target exists)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
