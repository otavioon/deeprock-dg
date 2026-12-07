"""DINOv3 evaluation on DeepRock tasks, with models of the MLflow registry.

    python eval_dinov3.py --model meta-dinov3-vitb-lvd1689m --eval regular  [--algorithm_config rsc_default] ...
    python eval_dinov3.py --model meta-dinov3-vitb-lvd1689m --eval fewshot  [--subset_type random binary_tree] ...

Models (rows of models_registry.csv with pretrain=dinov3):
    meta-dinov3-vitb-lvd1689m (vitb, image)
    meta-dinov3-vitl-lvd1689m (vitl, image)
    spfm-dinov3-vitl-unamss-lvd_init-1node (vitl, seismic)
The registry name is the <model> part of the log folder. See eval_registry.py
(shared spec) and eval_common.py (log folder layout). Run with --help for all
options. Needs the spfm package (spfm+mlflow container).
"""

import os

from eval_common import main
from eval_registry import registry_spec

SPEC = registry_spec("dinov3")


if __name__ == "__main__":
    main(SPEC, script=os.path.basename(__file__))
