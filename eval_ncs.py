"""NCS (ViT-MAE) evaluation on DeepRock tasks, with models of the MLflow registry.

    python eval_ncs.py --model ncs-vitmae-vitb-2D --eval regular  [--algorithm_config rsc_default] ...
    python eval_ncs.py --model ncs-vitmae-vitb-2D --eval fewshot  [--subset_type random binary_tree] ...

Models (rows of models_registry.csv with pretrain=ncs):
    ncs-vitmae-vitb-2D (vitb, seismic)
The registry name is the <model> part of the log folder. See eval_registry.py
(shared spec) and eval_common.py (log folder layout). Run with --help for all
options. Needs the spfm package (spfm+mlflow container).
"""

import os

from eval_common import main
from eval_registry import registry_spec

SPEC = registry_spec("ncs")


if __name__ == "__main__":
    main(SPEC, script=os.path.basename(__file__))
