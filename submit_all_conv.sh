#!/bin/bash
# Submit jobs of the pretrained CNN segmentation models (eval_conv.py, see
# eval_conv_toptop.sh / eval_toptop.sh). Run from the repository root.

# LRS="1e-4 1e-3"
# ETYPES="regular fewshot"
# EXPS="0 1"
# HEADS="pup linear mlp-regression linear-regression"
# SEEDS="0 1 2"
# Models (deeprock/backbones/conv_seg.py); also: upernet-convnext-small upernet-convnext-tiny deeplabv3-resnet50
MODELS="upernet-convnext-large upernet-convnext-base deeplabv3-resnet101"
LRS="1e-3 1e-4"
ETYPES="regular"
EXPS="0"        # 0=Pretrained+FT, 1=Pretrained+Freeze, 2=Random+FT, 3=Random+Freeze
HEADS="aspp"    # aspp (DeepLabV3 ASPP head, as eval_deeplab.py) linear mlp; linear: already evaluated
# ALGORITHMS_CONFIGS="erm_fixed rsc_fixed rsc_warmup1_fixed rsc_drop13_fixed rsc_drop60_fixed erm_plusplus_fixed"
ALGORITHMS_CONFIGS="erm_fixed rsc_fixed"
# ALGORITHMS_CONFIGS="erm_plusplus_fixed"
# Training options: "config" = as set per config in algorithm_configs.yaml; on|off overrides
BSF="config"        # batch size finder
PLATEAU="config"    # ReduceLROnPlateau
SKIP_RUNNING="off"   # on: skip runs that are training (TRAIN_START, no TRAIN_DONE)
SEEDS="3 4"

echo "Models: $(echo $MODELS)"

COUNTER=0
for algorithm_config in $ALGORITHMS_CONFIGS; do
    for model in $MODELS; do
        for etype in $ETYPES; do
            for lr in $LRS; do
                for head in $HEADS; do
                    for seed in $SEEDS; do
                        for exp in $EXPS; do
                            sbatch ./eval_conv_toptop.sh --model "$model" --seed $seed --exp $exp --eval $etype --head $head --lr $lr \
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
