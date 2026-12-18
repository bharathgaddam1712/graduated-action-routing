#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
stage=${1:?Choose check, pilot, full, resume, status or report}
export SCRATCH="${SCRATCH:-/scratch/$USER}"
[[ "$SCRATCH" == /* && "$SCRATCH" != / ]] || exit 2
export EMC2_HOME="$SCRATCH/emc2"
py="$EMC2_HOME/env/bin/python"
[[ -x "$py" ]] || { echo "Missing original emc2 environment at $py"; exit 1; }
export HF_HOME="$EMC2_HOME/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$EMC2_HOME/tmp" XDG_CACHE_HOME="$EMC2_HOME/cache"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
mkdir -p "$TMPDIR" "$EMC2_HOME/logs"
if [[ "$stage" != status && "$stage" != report ]]; then
    [[ "${CUDA_VISIBLE_DEVICES-0,1}" == 0,1 ]] || { echo 'Reserve physical GPUs 0,1 as in v1'; exit 2; }
    df -h "$EMC2_HOME"
    nvidia-smi
    awk '/MemAvailable:/ { if ($2 < 24*1024*1024) {print "Need 24 GiB free host RAM";exit 1} }' /proc/meminfo
    "$py" -m pip check
fi
"$py" -u experiment.py "$stage" 2>&1 | tee -a "$EMC2_HOME/logs/first-action-v2-$stage.log"
