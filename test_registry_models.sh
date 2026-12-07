#!/bin/bash
#SBATCH --job-name=DeepRock_registry_test
#SBATCH --gpus-per-node=1
#SBATCH --time=12:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/registry_test_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/registry_test_%j.err

# Smoke test of every MLflow registry model (models_registry.csv) on facies:f3,
# facies:aicrowd_seamai and salt:tgs: 3 epochs x 10 train/val batches each, then a
# summary of the (model, task) pairs that crashed (also in logs_test_registry/summary.txt).
# Arguments go to test_registry_models.py, e.g.
#   sbatch ./test_registry_models.sh
#   sbatch ./test_registry_models.sh --pretrain dinov3 --tasks salt:tgs
#   bash ./test_registry_models.sh --models sfm-vitmae-vitb-224     # interactive node
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1

SIF=/tatu/unicamp_spfm/singularity/spfm+mlflow_2.sif
REPO=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg

singularity exec --nv -B /tatu/unicamp_spfm -B /tatu/tgml/output_FM --env PYTHONPATH=$REPO "$SIF" \
    python -u test_registry_models.py "$@"
