#!/bin/bash
# Submit DINOv2 (4 registers) jobs (see eval_dinov2_toptop.sh / eval_toptop.sh). Run from the repository root.

# LRS="1e-4 1e-3"
# ETYPES="regular fewshot"
# EXPS="0 1 2 3"
# HEADS="pup linear mlp-regression linear-regression"
# SEEDS="0 1 2"
VITS="b"           # b and/or l, e.g. "b l"
LRS="1e-3 1e-4"
ETYPES="regular"
EXPS="0"        # 0=Pretrained+FT, 1=Pretrained+Freeze, 2=Random+FT, 3=Random+Freeze
HEADS="pup"
ALGORITHMS_CONFIGS="erm_default rsc_default erm_fixed rsc_fixed erm_lr_reducer rsc_lr_reducer"
# Training options: "config" = as set per config in algorithm_configs.yaml; on|off overrides
BSF="config"        # batch size finder
PLATEAU="config"    # ReduceLROnPlateau
SKIP_RUNNING="on"   # on: skip runs that are training (TRAIN_START, no TRAIN_DONE)
SEEDS="0 1 2"
CKPT=""             # empty = the pretrained weights of each ViT (deeprock/backbones/dinov2.py)

COUNTER=0
for algorithm_config in $ALGORITHMS_CONFIGS; do
    for vit in $VITS; do
        for etype in $ETYPES; do
            for lr in $LRS; do
                for head in $HEADS; do
                    for seed in $SEEDS; do
                        for exp in $EXPS; do
                            sbatch ./eval_dinov2_toptop.sh --vit $vit --seed $seed --exp $exp --eval $etype --head $head --lr $lr \
                                --algorithm_config $algorithm_config --batch-size-finder $BSF --lr-plateau $PLATEAU --skip-running $SKIP_RUNNING \
                                ${CKPT:+--ckpt "$CKPT"}
                            COUNTER=$((COUNTER + 1))
                        done
                    done
                done
            done
        done
    done
done

echo "$COUNTER jobs submitted!"
