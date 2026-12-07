"""SFM (Seismic Foundation Model, ViT-MAE) evaluation on DeepRock tasks, with models of the MLflow registry.

    python eval_sfm.py --model sfm-vitmae-vitb-224 --eval regular  [--algorithm_config rsc_default] ...
    python eval_sfm.py --model sfm-vitmae-vitb-224 --eval fewshot  [--subset_type random binary_tree] ...

Models (rows of models_registry.csv with pretrain=sfm):
    sfm-vitmae-vitb-224 (vitb, seismic)
    sfm-vitmae-vitl-224 (vitl, seismic)
The registry name is the <model> part of the log folder. See eval_registry.py
(shared spec) and eval_common.py (log folder layout). Run with --help for all
options. Needs the spfm package (spfm+mlflow container).
"""

import os

from eval_common import main
from eval_registry import registry_spec

SPEC = registry_spec("sfm")


if __name__ == "__main__":
    main(SPEC, script=os.path.basename(__file__))
