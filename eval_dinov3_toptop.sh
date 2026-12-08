#!/bin/bash
#SBATCH --job-name=DeepRock_DINOv3
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/dinov3_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/dinov3_%j.err

# DINOv3 job (MLflow registry model, see models_registry.csv): same options as eval_toptop.sh
# (without --backbone), e.g.
#   sbatch ./eval_dinov3_toptop.sh --model meta-dinov3-vitb-lvd1689m --seed 0 --exp 0 --eval regular --head pup --algorithm_config erm_plusplus_fixed
#   sbatch ./eval_dinov3_toptop.sh --seed 0 --exp 1 --head linear      # --model defaults to meta-dinov3-vitb-lvd1689m
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
exec bash ./eval_toptop.sh --backbone dinov3 "$@"
