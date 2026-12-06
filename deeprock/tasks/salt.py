from deeprock.tasks.base import BinaryTask
from deeprock.datamodules.salt import SaltDataModule


class SaltTask(BinaryTask):
    # Test set evaluated at every validation during training: test_loss and
    # test_tgs-iou (prediction threshold 0.5) in train/metrics.csv.
    test_during_validation = True
    test_during_validation_metrics = ["tgs-iou"]

    def __init__(self, **datamodule_kwargs):
        super().__init__(SaltDataModule, **datamodule_kwargs)
        self.default_metric = "tgs-iou"
