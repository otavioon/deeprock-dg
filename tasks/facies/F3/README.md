# Facies Segmentation on F3 (Multi-class Segmentation)

This task is multi-class semantic segmentation of seismic images: each pixel is assigned one of six seismic facies. It uses the F3 Netherlands dataset with the facies annotations of Alaudah et al. [6]. These are the same seismic sections and the same partition as the seismic attribute calculation task (`tasks/seismic_attribute_calculation/F3`). The only difference is the target: the original facies labels instead of computed seismic attributes.

The files `train/train_seismic.npy` and `train/train_labels.npy` are used for training and validation. The files `test_once/test1_seismic.npy` and `test_once/test1_labels.npy` are the test set. The files `test_once/test2_seismic.npy` and `test_once/test2_labels.npy` are not used, because their shape differs from that of the training data.

The training volume is split with a predefined scheme: the last 50 sections (about 12%) are reserved for validation. The test volume is used as is. The volumes are sliced along the first spatial dimension into two-dimensional sections of 255 × 701 pixels. Each section and its labels are stored as individual NumPy arrays, without any other preprocessing. The labels are already in 0..5, so they are not remapped.

| Split | Sections | Source |
|-------|----------|--------|
| train | 351 | `train/train_*.npy`, sections 0–350 |
| val | 50 | `train/train_*.npy`, sections 351–400 |
| test | 200 | `test_once/test1_*.npy` |

The seismic sections (`data/`) are identical to the ones of `tasks/seismic_attribute_calculation/F3`.

## 1) Download Original Data

Download the files from Zenodo:

https://zenodo.org/record/3755060/files/data.zip

Unzip the `data.zip` file inside your `data/original/F3` directory. The expected structure is as follows:

```text
data/original/F3/data/
├── test_once
│   ├── test1_labels.npy
│   └── test1_seismic.npy
└── train
    ├── train_labels.npy
    └── train_seismic.npy
```

## 2) Create Processed Dataset

Main script: `create_dataset.py`

```bash
python create_dataset.py \
    --data_dir ../../../data/original/F3/data/ \
    --output_dir processed \
    --partition_method test_predefined_val_last \
    --n_val_samples 50
```

Or run the convenience script:

```bash
bash create_partition_test_predefined_val_last.sh
```

What this script does:

- Loads the train (`train/train_seismic.npy`, `train/train_labels.npy`) and test (`test_once/test1_seismic.npy`, `test_once/test1_labels.npy`) cubes
- Checks that data and labels have the same shape and that labels are in 0..5
- Reorders dimensions from Z, X, Y to X, Z, Y for storage (same as the seismic attribute task)
- Splits the train cube into training and validation sets with the chosen partition method. The test cube is not modified.
- Saves dataset statistics in JSON, including the count and frequency of each class per split

Output structure:

```text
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
```

Notes:

- The `data` folders contain the seismic 2D sections (float64) as .npy files: `000.npy`, `001.npy`, ...
- The `label` folders contain the facies labels (uint8, 0..5) of the section with the same file name.
- The validation split only contains classes 0, 1 and 2.

To use the dataset with `deeprock` (tasks `facies:f3` and `facies:f3_augmented`), place or symlink the partition folder at `<data_dir>/processed/facies/F3/partition_method_test_predefined_val_last`.

## 3) Plot Processed Samples

Plot script: `plot_dataset.py`

You can select exact files:

```bash
python plot_dataset.py \
    --processed_dir processed/partition_method_test_predefined_val_last \
    --split train \
    --filenames 000 100 300 \
    --output_dir figures/selected_samples
```

Or plot the first N files automatically:

```bash
python plot_dataset.py \
    --processed_dir processed/partition_method_test_predefined_val_last \
    --split train \
    --max_samples 4 \
    --output_dir figures/selected_samples
```

Convenience script:

```bash
bash plot_some_samples.sh
```

Labels use a fixed color per class (0..5), so the same facies has the same color in every figure.

## Supported Partition Methods

The create_dataset.py script supports partitioning strategies through `--partition_method`. For this dataset, we currently support:

- `test_predefined_val_last`: use all provided test data for the test split, and reserve the last `n_val_samples` sections of the train data for validation. The test set is a separate cube provided in the original data and is not modified.
