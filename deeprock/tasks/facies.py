from deeprock.tasks.base import SegmentationTask
from deeprock.datamodules.facies import FaciesDataModule


class FaciesTask(SegmentationTask):
    test_during_validation = True

    def __init__(self, **datamodule_kwargs):
        super().__init__(FaciesDataModule, **datamodule_kwargs)
        self.default_metric = "miou-macro"
