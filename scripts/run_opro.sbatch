#!/bin/bash
#SBATCH --job-name=open-argo-opro
#SBATCH --gres=gpu:2
#SBATCH --time=08:00:00
#SBATCH --output=runs/slurm-%j.out
#
# Full run on SLURM: serve gpt-oss-120b with vLLM, then run the loop against it.
# Per cluster policy: no --partition, no custom CPU/mem (GPU defaults are correct).
#
#   sbatch scripts/run_opro.sbatch configs/skywork_opro.yaml         # OPRO loop
#   sbatch scripts/run_opro.sbatch configs/arena_boost.yaml boost    # residual boosting
#
# Assumes the offline RM precompute jsonl already exists (run `open-argo ... precompute`
# once on a GPU first); the loop itself does not need the RM.
set -euo pipefail

CONFIG="${1:-configs/skywork_opro.yaml}"
SUBCOMMAND="${2:-run}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

# Two isolated envs: .venv-serve (vLLM) and .venv (open-argo client).
SERVE_PY="$REPO/.venv-serve/bin"
CLIENT="$REPO/.venv/bin/open-argo"

# HF caches: read big models from the shared /data cache (offline, no locks);
# our own writable cache for anything else.
export HF_HOME=/data/artifacts/hf_cache          # gpt-oss-120b lives here
unset HF_HUB_CACHE HF_DATASETS_CACHE HF_CACHE_DIR 2>/dev/null || true

echo "[sbatch] launching vLLM (gpt-oss-120b) on $CUDA_VISIBLE_DEVICES"
HF_HUB_OFFLINE=1 "$SERVE_PY/vllm" serve openai/gpt-oss-120b \
    --tensor-parallel-size 2 --port 8000 --max-model-len 8192 \
    --served-model-name openai/gpt-oss-120b > runs/vllm-$SLURM_JOB_ID.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "[sbatch] waiting for vLLM health endpoint..."
until curl -sf http://localhost:8000/v1/models >/dev/null 2>&1; do
    kill -0 $VLLM_PID 2>/dev/null || { echo "[sbatch] vLLM died; see runs/vllm-$SLURM_JOB_ID.log"; exit 1; }
    sleep 10
done
echo "[sbatch] vLLM is up. Starting: open-argo -c $CONFIG $SUBCOMMAND"

# Client HF cache = our owned /data cache (has the RM if precompute is re-run).
HF_HOME=/data/artifacts/mlippi/hf_cache "$CLIENT" -c "$CONFIG" "$SUBCOMMAND"

echo "[sbatch] done."
