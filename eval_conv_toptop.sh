#!/bin/bash
#SBATCH --job-name=DeepRock_conv
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/conv_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/conv_%j.err

# Pretrained CNN segmentation model job (UPerNet ConvNeXt, DeepLabV3 ResNet; eval_conv.py):
# same options as eval_toptop.sh (without --backbone), e.g.
#   sbatch ./eval_conv_toptop.sh --model upernet-convnext-large --seed 0 --exp 0 --eval regular --head linear --algorithm_config erm_plusplus_fixed
#   sbatch ./eval_conv_toptop.sh --model deeplabv3-resnet101 --seed 0 --exp 2      # random init
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
exec bash ./eval_toptop.sh --backbone conv "$@"
