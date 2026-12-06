"""Create the processed facies segmentation task with the F3 Dataset.

Same data and partition as ``tasks/seismic_attribute_calculation/F3``, but the
labels are the original facies annotations instead of computed seismic
attributes.

Tutorial
--------
1. Put original files in the input folder F3/data folder, which should contain:
   - train/train_seismic.npy
   - train/train_labels.npy
   - test_once/test1_seismic.npy
   - test_once/test1_labels.npy
2. Run this script to create train/val/test splits in .npy format. The
   train/train_seismic.npy (and train_labels.npy) file will be split into
   train and val, while test_once/test1_seismic.npy (and test1_labels.npy)
   will be used as the test set. The output will be organized in a folder
   structure like:
    processed/
    ├── partition_method_test_predefined_val_last_stats.json
    └── partition_method_test_predefined_val_last/
        ├── train/
        │   ├── data/
        │   └── label/
        ├── val/
        │   ├── data/
        │   └── label/
        └── test/
            ├── data/
            └── label/
3. Use plot_dataset.py to visualize generated samples.

Example
-------
python create_dataset.py \
    --data_dir ../../../data/original/F3/data \
    --output_dir processed \
    --partition_method test_predefined_val_last \
    --n_val_samples 50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_STORED_FORMAT = ["Z", "X", "Y"]
NUM_CLASSES = 6


def split_test_predefined_val_last(
    train_data: np.ndarray,
    train_labels: np.ndarray,
    num_val_samples: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Split train data into train and val sets, keeping test data separate.

    The last `num_val_samples` slices (first stored dimension) of the train
    cube are used for validation; the remaining slices are used for training.

    Parameters
    ----------
    train_data : np.ndarray
        The full training seismic data array.
    train_labels : np.ndarray
        Facies labels aligned with ``train_data``.
    num_val_samples : int
        Number of slices to reserve for validation.

    Returns
    -------
    dict[str, tuple[np.ndarray, np.ndarray]]
        ``{"train": (data, labels), "val": (data, labels)}``.
    """
    total_slices = train_data.shape[0]
    if num_val_samples >= total_slices:
        raise ValueError(
            f"Number of validation samples ({num_val_samples}) must be less than total slices ({total_slices})."
        )
    return {
        "train": (train_data[:-num_val_samples], train_labels[:-num_val_samples]),
        "val": (train_data[-num_val_samples:], train_labels[-num_val_samples:]),
    }


def _default_stats(data: np.ndarray) -> dict[str, float | str | list[int]]:
    """Compute basic descriptive statistics for one array."""
    return {
        "min": float(np.min(data)),
        "max": float(np.max(data)),
        "mean": float(np.mean(data)),
        "std": float(np.std(data)),
        "median": float(np.median(data)),
        "dtype": str(data.dtype),
        "shape": list(data.shape),
    }


def get_statistics(data: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    """Compute split statistics for seismic samples and facies labels.

    Parameters
    ----------
    data : np.ndarray
        Seismic sample tensor.
    labels : np.ndarray
        Facies labels aligned with ``data``.

    Returns
    -------
    dict[str, object]
        Data statistics plus a ``label`` entry with the shape, dtype and the
        count / frequency of every class.
    """
    print("Calculating statistics...", end=" ", flush=True)
    stats: dict[str, object] = dict(_default_stats(data))
    classes, counts = np.unique(labels, return_counts=True)
    total = int(counts.sum())
    stats["label"] = {
        "dtype": str(labels.dtype),
        "shape": list(labels.shape),
        "num_classes": NUM_CLASSES,
        "class_counts": {int(c): int(n) for c, n in zip(classes, counts)},
        "class_frequency": {int(c): float(n) / total for c, n in zip(classes, counts)},
    }
    print("Done.")
    return stats


def load_array(file_path: Path) -> np.ndarray:
    """Load one NumPy array from disk."""
    print(f"Loading {file_path}...", end=" ", flush=True)
    data = np.load(file_path)
    print("Done.")
    return data


def save_split_data(
    output_partition_dir: Path,
    split_name: str,
    data: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Persist one split into ``data`` and ``label`` subdirectories.

    Each slice is saved as ``<index:03d>.npy`` (same names in both folders).
    """

    def _save(arr: np.ndarray, subfolder: Path) -> None:
        subfolder.mkdir(parents=True, exist_ok=True)
        for idx in range(arr.shape[0]):
            np.save(subfolder / f"{idx:03d}.npy", arr[idx])
        print(f"Saved {arr.shape[0]} samples to {subfolder}.")

    split_dir = output_partition_dir / split_name
    print(f"Saving {split_name} data and labels to {split_dir}...")
    _save(data, split_dir / "data")
    _save(labels, split_dir / "label")
    print("Done.")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset generation."""
    parser = argparse.ArgumentParser(
        description="Create processed F3 dataset for the facies segmentation task."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        required=True,
        help="Directory containing train and test_once subfolders with raw .npy files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where the processed dataset will be written.",
    )
    parser.add_argument(
        "--partition_method",
        type=str,
        choices=["test_predefined_val_last"],
        default="test_predefined_val_last",
        help="Partitioning strategy.",
    )
    parser.add_argument(
        "--n_val_samples",
        type=int,
        default=50,
        help="Number of validation slices.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full F3 facies dataset creation workflow."""
    args = parse_args()
    print(f"Using arguments: {args}")

    partition_name = f"partition_method_{args.partition_method}"
    output_partition_dir = Path(args.output_dir) / partition_name
    try:
        output_partition_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Output directory {output_partition_dir} already exists. "
            "Remove it or choose another output path."
        ) from exc

    print("Step 1/5 - Load raw arrays")
    raw_dir = Path(args.data_dir)
    train_data = load_array(raw_dir / "train" / "train_seismic.npy")
    train_labels = load_array(raw_dir / "train" / "train_labels.npy")
    test_data = load_array(raw_dir / "test_once" / "test1_seismic.npy")
    test_labels = load_array(raw_dir / "test_once" / "test1_labels.npy")
    print(
        f"Loaded raw shapes: train_data={train_data.shape}, train_labels={train_labels.shape}, "
        f"test_data={test_data.shape}, test_labels={test_labels.shape}"
    )
    for name, data, labels in (("train", train_data, train_labels), ("test", test_data, test_labels)):
        if data.shape != labels.shape:
            raise ValueError(f"{name}: data shape {data.shape} != label shape {labels.shape}")
        classes = np.unique(labels)
        if classes.min() < 0 or classes.max() >= NUM_CLASSES:
            raise ValueError(f"{name}: labels must be in 0..{NUM_CLASSES - 1}, got {classes.tolist()}")

    print("Step 2/5 - Reorder dimensions for storage")
    # Same as tasks/seismic_attribute_calculation/F3: each saved slice is
    # indexed along the first dimension and has shape (255, 701).
    permute = (0, 2, 1)  # Z, X, Y -> X, Z, Y
    train_data = np.transpose(train_data, permute)
    train_labels = np.transpose(train_labels, permute)
    test_data = np.transpose(test_data, permute)
    test_labels = np.transpose(test_labels, permute)
    stored_format = [DEFAULT_STORED_FORMAT[i] for i in permute]
    print(
        f"Stored shapes: train_data={train_data.shape}, test_data={test_data.shape}, format={stored_format}"
    )

    print("Step 3/5 - Splitting data and labels into train/val/test sets...")
    split_data = split_test_predefined_val_last(train_data, train_labels, args.n_val_samples)
    split_data["test"] = (test_data, test_labels)

    print("Step 4/5 - Calculate statistics")
    stats: dict[str, object] = {
        "partition_method": args.partition_method,
        "stored_format": stored_format,
        **{f"split_{name}": get_statistics(d, l) for name, (d, l) in split_data.items()},
    }

    print("Step 5/5 - Save train/val/test samples")
    for split_name, (data, labels) in split_data.items():
        save_split_data(output_partition_dir, split_name, data, labels)

    stats_output = Path(args.output_dir) / f"{partition_name}_stats.json"
    with open(stats_output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(stats, indent=4))
    print(f"Saved statistics to {stats_output}")
    print(f"Done. Processed dataset available at {output_partition_dir}")


if __name__ == "__main__":
    main()
