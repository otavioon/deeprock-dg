#!/bin/bash
# ERM baseline on facies:aicrowd_seamai_augmented. Extra args are forwarded (and override the ones below), e.g.:
#   ./test_deeprock_erm.sh --task faults:thebe --debug

cd "$(dirname "$0")"

./test_deeprock.sh \
    --task facies:aicrowd_seamai_augmented \
    --algorithm erm \
    --prediction-head aspp \
    --epochs 100 \
    --learning-rate 1e-4 \
    --model-resolution 16 \
    --channels 3 \
    --norm znorm \
    --freeze-backbone \
    --devices 1 \
    --execution-id 0 \
    --logs-dir ./logs_teste/erm \
    "$@"
