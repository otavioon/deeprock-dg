import numpy as np
from minerva.transforms.transform import CastTo, TransformPipeline


from deeprock.datamodules.base import DeepRockDataModule
from deeprock.utils.data import NumpyFolderReader
from deeprock.utils.transforms import seismic_augmentation


def to_binary_mask(mask: np.ndarray) -> np.ndarray:
    return (mask > 0).astype(np.float32)


def _tgs_readers():
    reader = (NumpyFolderReader, dict(sort_method=["text"]))
    return {stage: (reader, reader) for stage in ("train", "val", "test")}


_TGS = {
    # Both variants read processed/salt/tgs/<partition>/...
    "folder": "tgs",
    "partition": "partition_method_random",
    "readers": _tgs_readers(),
    "data_transforms": TransformPipeline([CastTo("float32")]),
    "label_transforms": TransformPipeline([to_binary_mask, CastTo("int64")]),
    "out_channels": 1,
}


class SaltDataModule(DeepRockDataModule):
    task = "salt"
    AVAILABLE_DATASETS = {
        # No augmentation.
        "tgs": dict(_TGS),
        # Same data; the training split is augmented as facies:aicrowd_seamai_augmented
        # (deeprock.utils.transforms.seismic_augmentation: amplitude scaling in
        # [0.8, 1.25], then Gaussian blur with sigma in [0.5, 1.5] px, each with
        # probability 0.5). Validation and test are not augmented.
        "tgs_augmented": {
            **_TGS,
            "train_data_transforms": TransformPipeline([*seismic_augmentation(), CastTo("float32")]),
        },
    }
