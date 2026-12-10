#!/bin/bash

# LRS="1e-4 1e-3"
# ETYPES="regular fewshot"
# EXPS="0 1 2"
# HEADS="aspp linear mlp-regression linear-regression"
# SEEDS="0 1 2"
LRS="1e-3 1e-4"
ETYPES="regular"
EXPS="0"        # Only 0=FT+Pretrain
HEADS="aspp"
# ALGORITHMS_CONFIGS="erm_default rsc_default erm_fixed rsc_fixed"
ALGORITHMS_CONFIGS="erm_fixed rsc_fixed rsc_warmup1_fixed rsc_drop13_fixed rsc_drop60_fixed erm_plusplus_fixed"
# ALGORITHMS_CONFIGS="erm_plusplus_fixed"
# Training options: "config" = as set per config in algorithm_configs.yaml; on|off overrides
BSF="config"        # batch size finder
PLATEAU="config"    # ReduceLROnPlateau
SKIP_RUNNING="on"   # on: skip runs that are training (TRAIN_START, no TRAIN_DONE)
SEEDS="0 1 2"

COUNTER=0
for algorithm_config in $ALGORITHMS_CONFIGS; do
    for etype in $ETYPES; do
        for lr in $LRS; do
            for head in $HEADS; do 
                for seed in $SEEDS; do 
                    for exp in $EXPS; do   
                        sbatch ./eval_deeplab_toptop.sh --seed $seed --exp $exp --eval $etype --head $head --lr $lr --algorithm_config $algorithm_config --batch-size-finder $BSF --lr-plateau $PLATEAU --skip-running $SKIP_RUNNING
                        COUNTER=$((COUNTER + 1))
                    done
                done
            done
        done
    done
done

echo "$COUNTER jobs submitted!"