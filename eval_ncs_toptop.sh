#!/bin/bash
#SBATCH --job-name=DeepRock_NCS
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/ncs_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/ncs_%j.err

# NCS ViT-B job (NCS-v1-2d-base): same options as eval_toptop.sh (without --backbone), e.g.
#   sbatch ./eval_ncs_toptop.sh --seed 0 --exp 0 --eval regular --head pup --algorithm_config erm_default
#   sbatch ./eval_ncs_toptop.sh --seed 0 --exp 1 --head linear --ckpt /path/to/other/model.safetensors
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
exec bash ./eval_toptop.sh --backbone ncs "$@"
