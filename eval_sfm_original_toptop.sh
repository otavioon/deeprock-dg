#!/bin/bash
#SBATCH --job-name=DeepRock_SFM_original
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/sfm_original_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/sfm_original_%j.err

# SFM ViT-B/16 or ViT-L/16 job with the original implementation (eval_sfm_original.py,
# weights loaded directly, not from the MLflow registry): same options as eval_toptop.sh
# (without --backbone), e.g.
#   sbatch ./eval_sfm_original_toptop.sh --vit b --seed 0 --exp 0 --eval regular --head pup --algorithm_config erm_plusplus_fixed
#   sbatch ./eval_sfm_original_toptop.sh --vit l --seed 0 --exp 2 --head pup     # random init
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
exec bash ./eval_toptop.sh --backbone sfm_original "$@"
