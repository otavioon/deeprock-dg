#!/bin/bash
# Status of fewshot runs. Without arguments, prints the same table as the
# former check_status_fewshot.py (logs_fewshot_sfm). Any arguments are passed
# to check_status.py instead, e.g.:
#   ./check_status_fewshot.sh --log-dir logs_fewshot logs_fewshot_sfm --query "run == 0"

if [[ $# -eq 0 ]]; then
    set -- --log-dir logs_fewshot_sfm --table-only \
        --columns model task train_status train_completed run last_epoch eval_status evalateds
fi

CMD="singularity exec --nv -B /tatu/unicamp_spfm -B /tatu/tgml/output_FM --env PYTHONPATH='/tatu/unicamp_spfm/otavio.napoli/deeprock-dg' /tatu/unicamp_spfm/singularity/spfm.sif python -u check_status.py "
CMD+=$(printf '%q ' "$@")
eval "$CMD"
