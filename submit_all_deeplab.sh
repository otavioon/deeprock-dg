#!/bin/bash

# LRS="1e-4 1e-3"
# ETYPES="regular fewshot"
# EXPS="0 1 2"
# HEADS="aspp linear mlp-regression linear-regression"
# SEEDS="0 1 2"
LRS="1e-3"
ETYPES="regular"
EXPS="0"        # Only 0=FT+Pretrain
HEADS="aspp"
ALGORITHMS_CONFIGS="erm_default rsc_default"
# Training options: "config" = as set per config in algorithm_configs.yaml; on|off overrides
BSF="config"        # batch size finder
PLATEAU="config"    # ReduceLROnPlateau
SEEDS="3"

COUNTER=0
for algorithm_config in $ALGORITHMS_CONFIGS; do
    for etype in $ETYPES; do
        for lr in $LRS; do
            for head in $HEADS; do 
                for seed in $SEEDS; do 
                    for exp in $EXPS; do   
                        sbatch ./eval_deeplab_toptop.sh --seed $seed --exp $exp --eval $etype --head $head --lr $lr --algorithm_config $algorithm_config --batch-size-finder $BSF --lr-plateau $PLATEAU
                        COUNTER=$((COUNTER + 1))
                    done
                done
            done
        done
    done
done

echo "$COUNTER jobs submitted!"