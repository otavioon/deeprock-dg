from minerva.transforms.transform import CastTo, TransformPipeline

from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader
from deeprock.utils.transforms import seismic_augmentation


def _seamai_readers():
    reader = (
        NumpyFolderReader,
        dict(sort_method=["text", "numeric"], delimiter="_", key_index=[0, 1]),
    )
    return {stage: (reader, reader) for stage in ("train", "val", "test")}


_SEAMAI = {
    # Both variants read processed/facies/aicrowd_seamai/<partition>/...
    "folder": "aicrowd_seamai",
    "partition": "partition_method_test_first",
    "readers": _seamai_readers(),
    "data_transforms": TransformPipeline([CastTo("float32")]),
    "label_transforms": TransformPipeline([CastTo("int64")]),
    "target_size": (1006, 590),
    "out_channels": 6,
}


def _f3_readers():
    reader = (NumpyFolderReader, dict(sort_method=["text"]))
    return {stage: (reader, reader) for stage in ("train", "val", "test")}


_F3 = {
    # Both variants read processed/facies/F3/<partition>/... (created by
    # tasks/facies/F3/create_dataset.py). Same sections and partition as
    # seismic_attribute_calculation:F3, with the facies labels (0..5).
    # All sections are 255 x 701, so no target_size is needed.
    "folder": "F3",
    "partition": "partition_method_test_predefined_val_last",
    "readers": _f3_readers(),
    "data_transforms": TransformPipeline([CastTo("float32")]),
    "label_transforms": TransformPipeline([CastTo("int64")]),
    "out_channels": 6,
}


class FaciesDataModule(DeepRockDataModule):
    task = "facies"
    AVAILABLE_DATASETS = {
        # No augmentation (the dataset as used before augmentation existed).
        "aicrowd_seamai_original": dict(_SEAMAI),
        # Same data; the training split is augmented. Each step is applied
        # independently with probability 0.5 (after normalization/padding):
        # amplitude scaling by a factor in [0.8, 1.25], then a Gaussian blur
        # with sigma in [0.5, 1.5] px. Validation and test are not augmented.
        "aicrowd_seamai": {
            **_SEAMAI,
            "train_data_transforms": TransformPipeline([*seismic_augmentation(), CastTo("float32")]),
        },
        # F3 (no augmentation).
        "f3": dict(_F3),
        # Same data; the training split is augmented as aicrowd_seamai.
        "f3_augmented": {
            **_F3,
            "train_data_transforms": TransformPipeline([*seismic_augmentation(), CastTo("float32")]),
        },
    }
