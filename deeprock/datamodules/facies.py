from minerva.transforms.transform import CastTo, TransformPipeline

from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader
from deeprock.utils.transforms import AmplitudeScaling, GaussianBlur, RandomApply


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
            "train_data_transforms": TransformPipeline(
                [
                    RandomApply(AmplitudeScaling(scale_range=(0.8, 1.25)), p=0.5),
                    RandomApply(GaussianBlur(sigma_range=(0.5, 1.5)), p=0.5),
                    CastTo("float32"),
                ]
            ),
        },
    }
