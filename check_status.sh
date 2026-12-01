#!/bin/bash

LOG_DIR=""
QUERY=""

CMD="singularity exec --nv -B /tatu/unicamp_spfm -B /tatu/tgml/output_FM --env PYTHONPATH='/tatu/unicamp_spfm/otavio.napoli/deeprock-dg' /tatu/unicamp_spfm/singularity/spfm.sif python -u check_status.py "
CMD+=$(printf '%q ' "$@")
# echo "$CMD"
eval "$CMD"


# usage() {
#     cat <<EOF
# Usage: $0 --log-dir <str> [--query <str>]

# Options:
#   --log-dir STR             Path to logs directory (required)
#   --query   STR             QUery to filter results (optional)
#   -h, --help                Show this help
# EOF
#     exit 0
# }

# require_value() {
#     local option="$1"
#     local value="${2-}"

#     if [[ -z "$value" || "$value" == -* ]]; then
#         echo "Error: $option requires a value" >&2
#         usage >&2
#         exit 1
#     fi
# }

# while [[ $# -gt 0 ]]; do
#     case "$1" in
#         --log-dir)
#             require_value "$1" "${2-}"
#             LOG_DIR="$2"
#             shift 2
#             ;;

#         --query|-q)
#             require_value "$1" "${2-}"
#             QUERY="$2"
#             shift 2
#             ;;

#         -h|--help)
#             usage
#             exit 0
#             ;;

#         --)
#             shift
#             break
#             ;;

#         -*)
#             echo "Error: unknown option: $1" >&2
#             usage >&2
#             exit 1
#             ;;

#         *)
#             echo "Error: unexpected argument: $1" >&2
#             usage >&2
#             exit 1
#             ;;
#     esac
# done


# # Check if is set
# if [[ -z "$LOG_DIR" ]]; then
#     usage
# fi

# CMD="singularity exec --nv -B /tatu/unicamp_spfm -B /tatu/tgml/output_FM --env PYTHONPATH='/tatu/unicamp_spfm/otavio.napoli/deeprock-dg' /tatu/unicamp_spfm/singularity/spfm.sif python -u check_status.py --log-dir $LOG_DIR"

# if [[ -n "$QUERY" ]]; then
#     CMD+=" --query \"$QUERY\""
# fi

# eval "$CMD"
