#!/bin/bash
#SBATCH --job-name=DeepRock_eval
#SBATCH --gpus-per-node=1
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/eval_%j.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/eval_%j.err

# Generic Slurm job for eval_<backbone>.py. Usually submitted through
# eval_deeplab_toptop.sh / eval_sfm_toptop.sh / eval_ncs_toptop.sh / eval_dinov2_toptop.sh / eval_dinov3_toptop.sh
# (which set --backbone and their own #SBATCH headers). Must run from the repository root.
# sfm/ncs/dinov2/dinov3 models are loaded from the MLflow registry (--model <registry name>, see models_registry.csv).

cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1

BACKBONE=""
SEED=""
EXP=""
EVAL="regular"
HEAD=""
LR="1e-4"
VIT="b"             # sfm_original: ViT size (b|l)
MODEL=""            # sfm/ncs/dinov2/dinov3: registry name (default: first model of the family in models_registry.csv)
ALGORITHM_CONFIG="erm_plusplus_fixed"
STAGES="train+evaluate"
BSF="config"        # batch size finder: config (from algorithm_configs.yaml) | on | off
PLATEAU="config"    # ReduceLROnPlateau:  config | on | off
TASKS_OVERRIDE=""
SKIP_RUNNING="off"  # on: skip runs that are training (TRAIN_START, no TRAIN_DONE)
RESUME="on"         # on: resume an interrupted training from checkpoints/last.ckpt; off: start over

# Tasks to run, for every backbone (empty = script default: task_images in eval_<backbone>.py).
# Overridden by --tasks.
# TASKS=("facies:aicrowd_seamai" "salt:tgs" "seismic_attribute_computation:F3:envelope" "seismic_attribute_computation:F3:semblance" "super_resolution:seismic_super_resolution" "faults:thebe" "binary_channel_identification:cigChannel")
# Each task has a plain and an "_augmented" version (training split augmented)
# cigChannel (binary): binary_channel_identification:cigChannel / binary_channel_identification:cigChannel_augmented
# TASKS=("salt:tgs" "salt:tgs_augmented" "facies:aicrowd_seamai" "facies:aicrowd_seamai_augmented" "facies:f3" "facies:f3_augmented")
TASKS=("facies:aicrowd_seamai" "facies:f3")
# with the augmented versions:
# TASKS=("facies:aicrowd_seamai" "facies:f3" "facies:aicrowd_seamai_augmented" "facies:f3_augmented")

SIF=/tatu/unicamp_spfm/singularity/spfm+mlflow_2.sif
REPO=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg

usage() {
    cat <<USAGE
Usage: $0 --backbone deeplab|conv|sfm|sfm_original|ncs|dinov2|dinov3 --seed <int> --exp <0-3> [--eval regular|fewshot] [--head <head>] [--lr <float>] [--model <registry>] [--algorithm_config <name>] [--stages <stages>]

Options:
  --backbone deeplab|conv|sfm|sfm_original|ncs|dinov2|dinov3  Backbone / script (eval_<backbone>.py) (required)
  --seed INT                Non-negative integer (required)
  --exp  0|1|2|3            Experiment number (required)
                    0: Pretrained   + FT
                    1: Pretrained   + Freeze
                    2: Random       + FT       (deeplab, conv and sfm_original only)
                    3: Random       + Freeze   (deeplab, conv and sfm_original only)
  --eval regular|fewshot    Evaluation type (default: regular)
  --head HEAD               deeplab: aspp|linear|mlp|mlp-regression|linear-regression (default: aspp)
                            conv: aspp|linear|mlp (default: aspp)
                            sfm/sfm_original/ncs/dinov2/dinov3: pup|linear|mlp|mlp-regression|linear-regression (default: linear-regression)
  --lr   FLOAT              Learning rate (default: 1e-4)
  --model NAME              (sfm/ncs/dinov2/dinov3) MLflow registry name, a row of models_registry.csv with
                            pretrain=<backbone> (default: the first one). Also the <model> part of the log folder
                            (conv) upernet-convnext-large (default), upernet-convnext-base, deeplabv3-resnet101, ...
  --vit  b|l                (sfm_original) SFM ViT size (default: b)
  --algorithm_config NAME   Algorithm config from algorithm_configs.yaml (default: erm_plusplus_fixed)
  --stages STAGES           train|evaluate|train+evaluate (default: train+evaluate)
  --batch-size-finder config|on|off  Batch size finder (default: config = as set in algorithm_configs.yaml)
  --lr-plateau config|on|off         ReduceLROnPlateau on val_loss (default: config)
  --skip-running [on|off]   Skip runs (task, seed) that are training: TRAIN_START and no TRAIN_DONE
                            (runs that crashed during training look the same and are skipped too) (default: off)
  --resume on|off           Resume an interrupted training (TRAIN_START, no TRAIN_DONE) from
                            checkpoints/last.ckpt (default: on; off: train from scratch)
  --tasks "T1 T2"           Tasks to run (default: TASKS at the top of this file)
  -h, --help                Show this help
USAGE
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --backbone) BACKBONE="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --exp) EXP="$2"; shift 2 ;;
        --eval) EVAL="$2"; shift 2 ;;
        --head) HEAD="$2"; shift 2 ;;
        --lr) LR="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --vit) VIT="$2"; shift 2 ;;
        --algorithm_config|--algorithm-config) ALGORITHM_CONFIG="$2"; shift 2 ;;
        --stages) STAGES="$2"; shift 2 ;;
        --batch-size-finder) BSF="$2"; shift 2 ;;
        --lr-plateau) PLATEAU="$2"; shift 2 ;;
        --tasks) TASKS_OVERRIDE="$2"; shift 2 ;;
        --resume) RESUME="$2"; shift 2 ;;
        --skip-running)
            if [[ "$2" == "on" || "$2" == "off" ]]; then SKIP_RUNNING="$2"; shift 2; else SKIP_RUNNING="on"; shift; fi ;;
        -h|--help) usage 0 ;;
        *) echo "Unknown option: $1"; usage 1 ;;
    esac
done

if [[ -z "$BACKBONE" || -z "$SEED" || -z "$EXP" ]]; then
    echo "Error: --backbone, --seed and --exp are required"
    usage 1
fi

if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
    echo "Error: --seed must be a non-negative integer"
    exit 1
fi

EXP_NO=$EXP
case "$EXP" in
    0) EXP="" ;;
    1) EXP="--freeze" ;;
    2) EXP="--random" ;;
    3) EXP="--random --freeze" ;;
    *) echo "Error: --exp must be [0-3]"; exit 1 ;;
esac

case "$EVAL" in
    regular|fewshot) ;;
    *) echo "Error: --eval must be 'regular' or 'fewshot'"; exit 1 ;;
esac

case "$STAGES" in
    train|evaluate|train+evaluate) ;;
    *) echo "Error: --stages must be train, evaluate or train+evaluate"; exit 1 ;;
esac

case "$BSF" in config|on|off) ;; *) echo "Error: --batch-size-finder must be config, on or off"; exit 1 ;; esac
case "$PLATEAU" in config|on|off) ;; *) echo "Error: --lr-plateau must be config, on or off"; exit 1 ;; esac

EXTRA_ARGS=""
case "$BACKBONE" in
    deeplab)
        SCRIPT="eval_deeplab.py"
        HEAD="${HEAD:-aspp}"
        VALID_HEADS="aspp linear mlp mlp-regression linear-regression"
        NAME="dlv3"
        ;;
    sfm_original)
        # SFM with the original implementation (weights loaded directly, not from the registry)
        SCRIPT="eval_sfm_original.py"
        HEAD="${HEAD:-linear-regression}"
        VALID_HEADS="pup linear mlp mlp-regression linear-regression"
        case "$VIT" in
            b|l) ;;
            *) echo "Error: --vit for sfm_original must be 'b' or 'l'"; exit 1 ;;
        esac
        EXTRA_ARGS="--vit $VIT"
        NAME="sfm_original-$VIT"
        ;;
    conv)
        # Pretrained CNN segmentation models (deeprock/backbones/conv_seg.py)
        SCRIPT="eval_conv.py"
        HEAD="${HEAD:-aspp}"
        VALID_HEADS="aspp linear mlp"
        MODELS="upernet-convnext-large upernet-convnext-base deeplabv3-resnet101 upernet-convnext-small upernet-convnext-tiny deeplabv3-resnet50"
        MODEL="${MODEL:-upernet-convnext-large}"
        if ! [[ " $MODELS " == *" $MODEL "* ]]; then
            echo "Error: --model for conv must be one of: $MODELS"; exit 1
        fi
        EXTRA_ARGS="--model $MODEL"
        NAME="$MODEL"
        ;;
    sfm|ncs|dinov2|dinov3)
        SCRIPT="eval_${BACKBONE}.py"
        HEAD="${HEAD:-linear-regression}"
        VALID_HEADS="pup linear mlp mlp-regression linear-regression"
        # registry names of this family (models_registry.csv: pretrain,backbone,registry,...)
        MODELS=$(awk -F, -v p="$BACKBONE" 'NR > 1 && $1 == p {print $3}' models_registry.csv)
        if [[ -z "$MODELS" ]]; then
            echo "Error: no $BACKBONE model in models_registry.csv"; exit 1
        fi
        MODEL="${MODEL:-$(head -n 1 <<< "$MODELS")}"
        if ! grep -qxF -- "$MODEL" <<< "$MODELS"; then
            echo "Error: --model for $BACKBONE must be one of: $(echo $MODELS)"; exit 1
        fi
        EXTRA_ARGS="--model $MODEL"
        NAME="$MODEL"
        ;;
    *)
        echo "Error: --backbone must be 'deeplab', 'conv', 'sfm', 'sfm_original', 'ncs', 'dinov2' or 'dinov3'"
        exit 1
        ;;
esac

if ! [[ " $VALID_HEADS " == *" $HEAD "* ]]; then
    echo "Error: --head for $BACKBONE must be one of: $VALID_HEADS"
    exit 1
fi

# Validate algorithm config (top-level keys of algorithm_configs.yaml)
if ! grep -qE "^${ALGORITHM_CONFIG}:" algorithm_configs.yaml; then
    echo "Error: --algorithm_config '${ALGORITHM_CONFIG}' not found in algorithm_configs.yaml"
    exit 1
fi

if [[ -n "$TASKS_OVERRIDE" ]]; then
    read -r -a TASKS <<< "$TASKS_OVERRIDE"
fi
[[ "$BSF" == "on" ]] && EXTRA_ARGS="$EXTRA_ARGS --batch-size-finder"
[[ "$BSF" == "off" ]] && EXTRA_ARGS="$EXTRA_ARGS --no-batch-size-finder"
[[ "$PLATEAU" == "on" ]] && EXTRA_ARGS="$EXTRA_ARGS --lr-plateau"
[[ "$PLATEAU" == "off" ]] && EXTRA_ARGS="$EXTRA_ARGS --no-lr-plateau"
[[ "$SKIP_RUNNING" == "on" ]] && EXTRA_ARGS="$EXTRA_ARGS --skip-running"
case "$RESUME" in on) ;; off) EXTRA_ARGS="$EXTRA_ARGS --no-resume" ;; *) echo "Error: --resume must be on or off"; exit 1 ;; esac

TASKS_ARG=""
if [[ ${#TASKS[@]} -gt 0 ]]; then
    TASKS_ARG="--tasks ${TASKS[*]}"
fi

echo "BACKBONE=$BACKBONE"
echo "SEED=$SEED"
echo "EXP=$EXP"
echo "EXP_NO=$EXP_NO"
echo "EVAL=$EVAL"
echo "HEAD=$HEAD"
echo "LR=$LR"
echo "ALGORITHM_CONFIG=$ALGORITHM_CONFIG"
echo "STAGES=$STAGES"
echo "BATCH_SIZE_FINDER=$BSF"
echo "LR_PLATEAU=$PLATEAU"
echo "SKIP_RUNNING=$SKIP_RUNNING"
echo "RESUME=$RESUME"
echo "TASKS=${TASKS[*]:-(script default)}"
echo "SCRIPT=$SCRIPT $EXTRA_ARGS"

CMD="singularity exec --nv -B /tatu/unicamp_spfm -B /tatu/tgml/output_FM --env PYTHONPATH=$REPO $SIF python -u $SCRIPT --eval $EVAL $EXTRA_ARGS $EXP --seed $SEED --prediction-head $HEAD --lr $LR --algorithm_config $ALGORITHM_CONFIG $TASKS_ARG --stages $STAGES"

echo "Running command: $CMD"

JOB_NAME="DeepRock_${NAME}_${EVAL}_${HEAD}_${EXP_NO}_${SEED}_${LR}_${ALGORITHM_CONFIG}"
echo "${JOB_NAME}"

if [[ -n "$SLURM_JOB_ID" ]]; then
    scontrol update JobId="$SLURM_JOB_ID" JobName="${JOB_NAME}"
    echo "New job_name is ${JOB_NAME}"
fi
eval "$CMD"
