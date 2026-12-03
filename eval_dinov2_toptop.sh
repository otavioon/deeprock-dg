#!/bin/bash
#SBATCH --job-name=DeepRock_DINOv2
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/dinov2_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/dinov2_%j.err

# DINOv2 ViT-B/14 or ViT-L/14 (4 registers) job: same options as eval_toptop.sh (without --backbone), e.g.
#   sbatch ./eval_dinov2_toptop.sh --vit b --seed 0 --exp 0 --eval regular --head pup --algorithm_config erm_default
#   sbatch ./eval_dinov2_toptop.sh --vit l --seed 0 --exp 1 --head linear
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
exec bash ./eval_toptop.sh --backbone dinov2 "$@"
