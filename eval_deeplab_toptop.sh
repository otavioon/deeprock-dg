#!/bin/bash
#SBATCH --job-name=DeepRock_DeepLab
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/f3_fs_100_deeplab_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/f3_fs_100_deeplab_%j.err

# DeepLabV3 job: same options as eval_toptop.sh (without --backbone), e.g.
#   sbatch ./eval_deeplab_toptop.sh --seed 0 --exp 0 --eval regular --head aspp --lr 1e-3 --algorithm_config rsc_default
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
exec bash ./eval_toptop.sh --backbone deeplab "$@"
