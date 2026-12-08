import numpy as np
from minerva.transforms.transform import CastTo, TransformPipeline


from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader
from deeprock.utils.transforms import seismic_augmentation


def to_binary_mask(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.float32)


class ChannelIdentificationDataModule(DeepRockDataModule):
    task = "channel_identification"
    AVAILABLE_DATASETS = {
        "cigChannel": {
            "partition": "partition_method_random",
            "readers": {
                "train": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "test": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
                "val": (
                    (NumpyFolderReader, dict(sort_method=["text"])),
                    (NumpyFolderReader, dict(sort_method=["text"])),
                ),
            },
            "data_transforms": TransformPipeline([CastTo("float32")]),
            "label_transforms": TransformPipeline([CastTo("int64")]),
            "out_channels": 1,
        }
    }


def _cig_readers():
    reader = (NumpyFolderReader, dict(sort_method=["text"]))
    return {stage: (reader, reader) for stage in ("train", "val", "test")}


_BINARY_CIG = {
    # Both variants read processed/channel_identification/cigChannel/<partition>/...
    "folder": "cigChannel",
    "partition": "partition_method_random",
    "readers": _cig_readers(),
    "data_transforms": TransformPipeline([CastTo("float32")]),
    "label_transforms": TransformPipeline([to_binary_mask, CastTo("int64")]),
    "out_channels": 1,
}


class BinaryChannelIdentificationDataModule(DeepRockDataModule):
    task = "channel_identification"
    AVAILABLE_DATASETS = {
        # No augmentation.
        "cigChannel": dict(_BINARY_CIG),
        # Same data; the training split is augmented as facies:aicrowd_seamai_augmented
        # (deeprock.utils.transforms.seismic_augmentation: amplitude scaling in
        # [0.8, 1.25], then Gaussian blur with sigma in [0.5, 1.5] px, each with
        # probability 0.5). Validation and test are not augmented.
        "cigChannel_augmented": {
            **_BINARY_CIG,
            "train_data_transforms": TransformPipeline([*seismic_augmentation(), CastTo("float32")]),
        },
    }
