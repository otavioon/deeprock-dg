#!/bin/bash
# RSC (Representation Self-Challenging) on facies:aicrowd_seamai_augmented, with the paper/DomainBed
# default drop factors (1/3 of feature channels, 1/3 of the batch).
# warmup_epochs: number of initial epochs trained as plain ERM before RSC starts.
# Extra args are forwarded (and override the ones below), e.g.:
#   ./test_deeprock_rsc.sh --task faults:thebe --debug

cd "$(dirname "$0")"

./test_deeprock.sh \
    --task facies:aicrowd_seamai_augmented \
    --algorithm rsc \
    --algorithm-kwargs '{"rsc_f_drop_factor": 0.3333, "rsc_b_drop_factor": 0.3333, "warmup_epochs": 5}' \
    --prediction-head aspp \
    --epochs 100 \
    --learning-rate 1e-4 \
    --model-resolution 16 \
    --channels 3 \
    --norm znorm \
    --freeze-backbone \
    --devices 1 \
    --execution-id 0 \
    --logs-dir ./logs_teste/rsc \
    "$@"
