"""DINOv2 (4 registers) evaluation on DeepRock tasks, with models of the MLflow registry.

    python eval_dinov2.py --model meta-dinov2-vitb4reg-lvd142M --eval regular  [--algorithm_config rsc_default] ...
    python eval_dinov2.py --model meta-dinov2-vitb4reg-lvd142M --eval fewshot  [--subset_type random binary_tree] ...

Models (rows of models_registry.csv with pretrain=dinov2):
    meta-dinov2-vitb4reg-lvd142M (vitb, image)
    meta-dinov2-vitl4reg-lvd142M (vitl, image)
The registry name is the <model> part of the log folder. See eval_registry.py
(shared spec) and eval_common.py (log folder layout). Run with --help for all
options. Needs the spfm package (spfm+mlflow container).
"""

import os

from eval_common import main
from eval_registry import registry_spec

SPEC = registry_spec("dinov2")


if __name__ == "__main__":
    main(SPEC, script=os.path.basename(__file__))
