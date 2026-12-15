#!/bin/bash
# Launch the training-metrics monitor (monitor_metrics.py) inside the container.
#
# Usage (from anywhere; runs from the repository root):
#   ./monitor_metrics.sh                                  # watches logs/, logs_fewshot/, ... ; port 8050
#   ./monitor_metrics.sh --log-dir logs logs_fewshot --port 8060
#   ./monitor_metrics.sh --help                           # all monitor options
#
# The Visualizer's "Save figures" writes to ./monitor_images/<group>/ (--images-dir DIR);
# put CMU Serif font files in ./fonts/ (or --figure-font FILE|DIR) to use it in the PDFs.
#
# Then open http://localhost:<port>. From your own machine, forward the port first:
#   ssh -L <port>:localhost:<port> <this host>
#
# Container settings (override with environment variables):
#   SIF=/path/to/image.sif    container image
#   BINDS="-B /a -B /b"       extra bind mounts (folders the logs live in)
#   CONTAINER=apptainer       or singularity (default: whichever is installed)

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO" || exit 1

# Defaults per cluster
if [[ -d /tatu/unicamp_spfm ]]; then
    DEFAULT_SIF=/tatu/unicamp_spfm/singularity/spfm.sif
    DEFAULT_BINDS="-B /tatu/unicamp_spfm -B /tatu/tgml/output_FM"
else
    DEFAULT_SIF=/home/shared/singularity/amd64/deeprock/slim/MINERVA_v0_3_9-beta-SPINN_v0_0_1.sif
    DEFAULT_BINDS="-B /home/shared/deeprock_datasets/"
fi
SIF="${SIF:-$DEFAULT_SIF}"
BINDS="${BINDS:-$DEFAULT_BINDS}"

if [[ -z "$CONTAINER" ]]; then
    if command -v apptainer >/dev/null 2>&1; then
        CONTAINER=apptainer
    elif command -v singularity >/dev/null 2>&1; then
        CONTAINER=singularity
    else
        echo "Error: neither apptainer nor singularity found (set CONTAINER=...)." >&2
        exit 1
    fi
fi

if [[ ! -f "$SIF" ]]; then
    echo "Error: container image not found: $SIF (set SIF=...)." >&2
    exit 1
fi

# Port shown in the ssh hint (the monitor's default is 8050)
PORT=8050
ARGS=("$@")
for ((i = 0; i < ${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --port|-p) PORT="${ARGS[$((i + 1))]}" ;;
        --port=*) PORT="${ARGS[$i]#--port=}" ;;
    esac
done

echo "Container: $CONTAINER $SIF"
echo "From your machine: ssh -L ${PORT}:localhost:${PORT} $(whoami)@$(hostname -f 2>/dev/null || hostname)"
echo "Then open: http://localhost:${PORT}"
echo

# shellcheck disable=SC2086  # BINDS holds several "-B path" options
exec "$CONTAINER" exec $BINDS --env PYTHONPATH="$REPO" "$SIF" \
    python -u "$REPO/monitor_metrics.py" "$@"
