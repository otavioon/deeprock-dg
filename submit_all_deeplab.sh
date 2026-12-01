#!/bin/bash

COUNTER=0
for etype in "fewshot"; do
    for lr in "1e-4" "1e-3"; do
        for head in "mlp-regression" "linear-regression"; do 
            for seed in {0..2}; do 
                # I removed experiment 3 due to random+freeze exp (means nothing)
                for exp in {0..3}; do   
                    sbatch ./eval_deeplab_toptop.sh --seed $seed --exp $exp --eval $etype --head $head --lr $lr
                    let COUNTER++
                done
            done
        done
    done
done

echo "$COUNTER jobs submitted!"