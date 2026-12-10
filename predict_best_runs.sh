#!/bin/bash
#SBATCH --job-name=DeepRock_predict
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00
#SBATCH --partition=gpu_batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --output=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/predict_%A_%a.out
#SBATCH --error=/tatu/unicamp_spfm/otavio.napoli/deeprock-dg/slurm_logs/predict_%A_%a.err

# Test-set predictions of the runs of analysis/best_runs.csv (predict_best_runs.py),
# inside the apptainer/singularity container. Run from the repository root.
#
#   ./predict_best_runs.sh                         # locally: every run of the CSV, one after the other
#   ./predict_best_runs.sh --rows 0 1 --dtype float32
#   sbatch ./predict_best_runs.sh                  # one Slurm job, every run
#   ./predict_best_runs.sh --submit-array          # one Slurm array task per CSV row (in parallel)
#   ./predict_best_runs.sh --submit-array --match "facies/f3/"   # array over the matching rows only
#   SBATCH_ARGS="--gpus-per-node=0 --time=01:00:00" ./predict_best_runs.sh --submit-array --add-images
#                                                  # add `image` to existing predictions (data only, no GPU)
#
# Every other option goes to predict_best_runs.py (python predict_best_runs.py --help):
#   --csv, --logs-dir, --data-dir, --ckpt best_val|best_train|last, --out-name, --dtype,
#   --rows, --match, --no-skip-done, --list
# Output: <run_dir>/evaluate/best_val_loss/predictions/<sample_no>.npz (+ index.csv, info.yaml, PREDICT_DONE)
#
# Environment overrides: SIF (container image), REPO (repository), BINDS (bind paths),
# CONTAINER (apptainer|singularity; default: the one installed), SBATCH_ARGS (extra
# sbatch options for --submit-array, e.g. "--partition=cpu --gpus-per-node=0").

REPO="${REPO:-/tatu/unicamp_spfm/otavio.napoli/deeprock-dg}"
SIF="${SIF:-/tatu/unicamp_spfm/singularity/spfm+mlflow_2.sif}"
BINDS="${BINDS:--B /tatu/unicamp_spfm -B /tatu/tgml/output_FM}"
if [[ -z "$CONTAINER" ]]; then
    if command -v apptainer >/dev/null 2>&1; then CONTAINER=apptainer; else CONTAINER=singularity; fi
fi

cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
if [[ ! -f predict_best_runs.py ]]; then
    echo "Error: run from the repository root (predict_best_runs.py not found in $(pwd))"; exit 1
fi

# --submit-array: count the selected rows (inside the container: same CSV parsing) and
# submit this script as a job array, one task per row (--array-index $SLURM_ARRAY_TASK_ID)
if [[ "$1" == "--submit-array" ]]; then
    shift
    N=$($CONTAINER exec $BINDS --env PYTHONPATH="$REPO" "$SIF" python predict_best_runs.py --list "$@" 2>/dev/null \
        | awk '/run\(s\) from/ {print $1}')
    if ! [[ "$N" =~ ^[0-9]+$ ]] || [[ "$N" -eq 0 ]]; then
        echo "Error: no run selected (python predict_best_runs.py --list $*)"; exit 1
    fi
    echo "Submitting an array of $N task(s): predict_best_runs.py $*"
    # shellcheck disable=SC2086
    sbatch --array=0-$((N - 1)) $SBATCH_ARGS "$0" "$@"
    exit $?
fi

EXTRA=()
if [[ -n "$SLURM_ARRAY_TASK_ID" ]]; then
    EXTRA+=(--array-index "$SLURM_ARRAY_TASK_ID")
fi
NV=""
command -v nvidia-smi >/dev/null 2>&1 && NV="--nv"

CMD=($CONTAINER exec $NV $BINDS --env PYTHONPATH="$REPO" "$SIF"
     python -u predict_best_runs.py "$@" "${EXTRA[@]}")
echo "Running command: ${CMD[*]}"
"${CMD[@]}"
