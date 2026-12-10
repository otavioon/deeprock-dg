#!/bin/bash
# Submit DINOv3 jobs, one set per MLflow registry model of models_registry.csv with
# pretrain=dinov3 (see eval_dinov3_toptop.sh / eval_toptop.sh). Run from the repository root.

# LRS="1e-4 1e-3"
# ETYPES="regular fewshot"
# EXPS="0 1"
# HEADS="pup linear mlp-regression linear-regression"
# SEEDS="0 1 2"
# Registry names (default: every dinov3 model of models_registry.csv), e.g. MODELS="name1 name2"
MODELS=$(awk -F, 'NR > 1 && $1 == "dinov3" {print $3}' models_registry.csv)
LRS="1e-3 1e-4"
ETYPES="regular"
EXPS="0"        # 0=Pretrained+FT, 1=Pretrained+Freeze (random init is not available for registry models)
HEADS="pup"
ALGORITHMS_CONFIGS="erm_fixed rsc_fixed rsc_warmup1_fixed rsc_drop13_fixed rsc_drop60_fixed erm_plusplus_fixed"
# ALGORITHMS_CONFIGS="erm_plusplus_fixed"
# Training options: "config" = as set per config in algorithm_configs.yaml; on|off overrides
BSF="config"        # batch size finder
PLATEAU="config"    # ReduceLROnPlateau
SKIP_RUNNING="on"   # on: skip runs that are training (TRAIN_START, no TRAIN_DONE)
SEEDS="0 1 2"

if [[ -z "$MODELS" ]]; then
    echo "No dinov3 model in models_registry.csv"; exit 1
fi
echo "Models: $(echo $MODELS)"

COUNTER=0
for algorithm_config in $ALGORITHMS_CONFIGS; do
    for model in $MODELS; do
        for etype in $ETYPES; do
            for lr in $LRS; do
                for head in $HEADS; do
                    for seed in $SEEDS; do
                        for exp in $EXPS; do
                            sbatch ./eval_dinov3_toptop.sh --model "$model" --seed $seed --exp $exp --eval $etype --head $head --lr $lr \
                                --algorithm_config $algorithm_config --batch-size-finder $BSF --lr-plateau $PLATEAU --skip-running $SKIP_RUNNING
                            COUNTER=$((COUNTER + 1))
                        done
                    done
                done
            done
        done
    done
done

echo "$COUNTER jobs submitted!"
