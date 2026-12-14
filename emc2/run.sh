#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
stage=${1:?Use setup, login, check, pilot, full, report, status or resume}
export SCRATCH="${SCRATCH:-/scratch/$USER}"
[[ "$SCRATCH" == /* && "$SCRATCH" != / ]] || { echo "Set SCRATCH to an absolute scratch path"; exit 1; }
export EMC2_HOME="$SCRATCH/emc2"
id=${RUN_ID:-emc2-v1}
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
dst="$EMC2_HOME/results/$id"
backup="$EMC2_HOME/mirror/$id"
envdir="$EMC2_HOME/env"
export TMPDIR="$EMC2_HOME/tmp" XDG_CACHE_HOME="$EMC2_HOME/cache" HF_HOME="$EMC2_HOME/hf"
export HF_HUB_CACHE="$HF_HOME/hub" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" TORCH_HOME="$XDG_CACHE_HOME/torch"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" HF_HUB_DOWNLOAD_TIMEOUT=180
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_XET_CACHE="$HF_HOME/xet" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_TOKEN_PATH="$HF_HOME/token"
unset PYTHONPATH PYTHONHOME TRANSFORMERS_CACHE PIP_TARGET PIP_USER
mkdir -p "$TMPDIR" "$HF_HOME" "$XDG_CACHE_HOME" "$dst" "$backup" "$EMC2_HOME/logs"
df -h "$EMC2_HOME"
free_gib=$(df -Pk "$EMC2_HOME" | awk 'END {print int($4/1048576)}')
need=10
if [[ "$stage" == setup && ! -f "$envdir/.installed" ]]; then need=60; fi
if [[ "$stage" =~ ^(pilot|check|full)$ && ! -e "$dst/manifest.json" ]]; then need=35; fi
if [[ "$stage" != status && "$free_gib" -lt "$need" ]]; then echo "Need $need GiB free on scratch"; exit 1; fi
py="$envdir/bin/python"
if [[ "$stage" == setup ]]; then
    python3.11 -m venv "$envdir"
    "$py" -m pip install --disable-pip-version-check torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
    "$py" -m pip install -r requirements.txt
    "$py" -m pip check
    "$py" -m unittest discover -s tests -v
    touch "$envdir/.installed"
    exit 0
fi
[[ -f "$envdir/.installed" ]] || { echo 'Run bash run.sh setup first'; exit 1; }
case "$stage" in
    login) exec "$envdir/bin/huggingface-cli" login ;;
    status) exec "$py" status.py "$dst" ;;
    resume) [[ ! -f "$dst/STOP" ]] || unlink "$dst/STOP"; stage=${2:?Specify pilot or full} ;;
esac
if [[ "$stage" != report ]]; then
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != "${GPUS:-0,1}" ]]; then
        echo "GPU selection conflicts with CUDA_VISIBLE_DEVICES. Use a matching two-GPU allocation."; exit 2
    fi
    nvidia-smi --query-gpu=index,name,uuid,memory.free,memory.total,utilization.gpu,driver_version --format=csv
    awk '/MemAvailable:/ { if ($2 < 24*1024*1024) {print "Need 24 GiB free host RAM";exit 1} }' /proc/meminfo
    "$py" -m pip check
fi
"$py" -u run.py "$stage" --out "$dst" --mirror "$backup" --gpus "${GPUS:-0,1}" 2>&1 | tee -a "$EMC2_HOME/logs/$id-$stage.log"
