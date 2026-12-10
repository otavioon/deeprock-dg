#!/bin/bash
# Submit SFM ViT-B/16 and ViT-L/16 jobs with the original implementation (weights
# loaded directly, not from the MLflow registry; see eval_sfm_original_toptop.sh /
# eval_toptop.sh). Run from the repository root.

# LRS="1e-4 1e-3"
# ETYPES="regular fewshot"
# EXPS="0 1 2 3"
# HEADS="pup linear mlp-regression linear-regression"
# SEEDS="0 1 2"
VITS="b l"
LRS="1e-3 1e-4"
ETYPES="regular"
EXPS="0"        # 0=Pretrained+FT, 1=Pretrained+Freeze, 2=Random+FT, 3=Random+Freeze
HEADS="pup"
ALGORITHMS_CONFIGS="erm_fixed rsc_fixed rsc_warmup1_fixed rsc_drop13_fixed rsc_drop60_fixed erm_plusplus_fixed"
# ALGORITHMS_CONFIGS="erm_plusplus_fixed"
# Training options: "config" = as set per config in algorithm_configs.yaml; on|off overrides
BSF="config"        # batch size finder
PLATEAU="config"    # ReduceLROnPlateau
SKIP_RUNNING="on"   # on: skip runs that are training (TRAIN_START, no TRAIN_DONE)
SEEDS="0 1 2"

COUNTER=0
for algorithm_config in $ALGORITHMS_CONFIGS; do
    for vit in $VITS; do
        for etype in $ETYPES; do
            for lr in $LRS; do
                for head in $HEADS; do
                    for seed in $SEEDS; do
                        for exp in $EXPS; do
                            sbatch ./eval_sfm_original_toptop.sh --vit $vit --seed $seed --exp $exp --eval $etype --head $head --lr $lr \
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
