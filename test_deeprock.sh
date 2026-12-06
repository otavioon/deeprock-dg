#!/bin/bash
# Usage: ./test_deeprock.sh [test_deeprock.py args]
# Examples:
#   ./test_deeprock.sh --task salt:tgs --algorithm erm --epochs 5
#   ./test_deeprock.sh --task salt:tgs --algorithm rsc --algorithm-kwargs '{"rsc_f_drop_factor": 0.33, "rsc_b_drop_factor": 0.33}' --debug
#   ./test_deeprock.sh --help

SIF=/home/shared/singularity/amd64/deeprock/slim/MINERVA_v0_3_9-beta-SPINN_v0_0_1.sif

apptainer exec --nv -B /home/shared/deeprock_datasets/ --env PYTHONPATH=$(pwd) "$SIF" python -u test_deeprock.py "$@"
