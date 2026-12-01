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

#!/usr/bin/env bash

SEED=""
EXP=""
EVAL="regular"
HEAD="aspp"
SCRIPT=""
LR="1e-4"
# TASKS=("facies:aicrowd_seamai" "salt:tgs" "seismic_attribute_computation:F3:envelope" "seismic_attribute_computation:F3:semblance" "super_resolution:seismic_super_resolution" "faults:thebe" "binary_channel_identification:cigChannel")
TASKS=("facies:aicrowd_seamai")
# TASKS=("seismic_attribute_computation:F3:envelope" "seismic_attribute_computation:F3:semblance")

usage() {
    cat <<EOF
Usage: $0 --seed <int> --exp <0-3> [--eval regular|fewshot] [--head aspp|linear] [--lr <float>]

Options:
  --seed INT                Positive integer (required)
  --exp  0|1|2|3            Experiment number (required)
                    0: Pretrained   + FT
                    1: Pretrained   + Freeze
                    2: Random       + FT
                    3: Random       + Freeze
  --eval regular|fewshot    Evaluation type (default: regular)
  --head aspp|linear|mlp-regression|linear-regression        Head used (default: aspp)
  --lr   FLOAT              Learning rate (default: 1e-4)
  -h, --help                Show this help
EOF
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --seed)
            SEED="$2"
            shift 2
            ;;
        --exp)
            EXP="$2"
            shift 2
            ;;
        --eval)
            EVAL="$2"
            shift 2
            ;;
        --head)
            HEAD="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

# Check if is set
if [[ -z "$SEED" || -z "$EXP" ]]; then
    usage
fi

# Validate seed
if ! [[ "$SEED" =~ ^[0-9][0-9]*$ ]]; then
    echo "Error: --seed must be an integer > 0"
    exit 1
fi

EXP_NO=$EXP
# Validate exp
case "$EXP" in
    0)
        EXP=""
        ;;
    1)
        EXP="--freeze"
        ;;
    2)
        EXP="--random"
        ;;
    3)
        EXP="--random --freeze"
        ;;
    *)
        echo "Error: --exp must be [0-3]"
        exit 1
        ;;
esac

# Validate eval
case "$EVAL" in
    regular)
        SCRIPT="eval_deeplab.py"
        ;;
    fewshot)
        SCRIPT="eval_deeplab_fewshot.py"
        ;;
    *)
        echo "Error: --eval must be 'regular' or 'fewshot'"
        exit 1
        ;;
esac

# Validate head
case "$HEAD" in
    aspp|linear|mlp-regression|linear-regression)
        ;;
    *)
        echo "Error: --head must be 'aspp' or 'linear'"
        exit 1
        ;;
esac

echo "SEED=$SEED"
echo "EXP=$EXP"
echo "EXP_NO=$EXP_NO"
echo "EVAL=$EVAL"
echo "HEAD=$HEAD"
echo "LR=$LR"
echo "SCRIPT=$SCRIPT"

CMD="singularity exec --nv -B /tatu/unicamp_spfm -B /tatu/tgml/output_FM --env PYTHONPATH=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg /tatu/unicamp_spfm/singularity/spfm.sif python -u $SCRIPT $EXP --seed $SEED  --prediction-head $HEAD --lr $LR --tasks ${TASKS[@]} --stages train+evaluate"

echo "Running command: $CMD"

JOB_NAME="DeepRock_dlv3_${EVAL}_${HEAD}_${EXP_NO}_${SEED}_${LR}"
echo "${JOB_NAME}"

scontrol update JobId="$SLURM_JOB_ID" JobName="${JOB_NAME}"
echo "New job_name is ${JOB_NAME}"
eval "$CMD"
