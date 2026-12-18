#!/usr/bin/env bash
# Layer 7 - start the separated vLLM GPU server (OpenAI-compatible API on :VLLM_PORT).
#
# Usage:  bash scripts/start_vllm_server.sh [path/to/.env]
# Reads VLLM_* variables from the .env file (real environment variables win).
# The model is loaded into VRAM once; GET /health returns 200 only when it is ready.
set -euo pipefail

ENV_FILE="${1:-.env}"
if [[ -f "$ENV_FILE" ]]; then
  # export every KEY=VALUE line that is not already set in the environment
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%%#*}"                       # strip comments
    line="$(echo "$line" | sed -e 's/[[:space:]]*$//')"
    [[ -z "$line" || "$line" != *=* ]] && continue
    key="${line%%=*}"; key="$(echo "$key" | tr -d '[:space:]')"
    value="${line#*=}"; value="$(echo "$value" | sed -e 's/^[[:space:]]*//')"
    [[ -z "${!key:-}" ]] && export "$key=$value"
  done < "$ENV_FILE"
fi

VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
VLLM_HOST="${VLLM_HOST:-0.0.0.0}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_DTYPE="${VLLM_DTYPE:-bfloat16}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.90}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"
VLLM_MAX_IMAGES="${VLLM_MAX_IMAGES:-32}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-4}"
VLLM_TENSOR_PARALLEL="${VLLM_TENSOR_PARALLEL:-1}"

ARGS=(
  serve "$VLLM_MODEL"
  --host "$VLLM_HOST"
  --port "$VLLM_PORT"
  --dtype "$VLLM_DTYPE"
  --gpu-memory-utilization "$VLLM_GPU_MEM_UTIL"
  --max-model-len "$VLLM_MAX_MODEL_LEN"
  --limit-mm-per-prompt "{\"image\": ${VLLM_MAX_IMAGES}}"
  --max-num-seqs "$VLLM_MAX_NUM_SEQS"
  --tensor-parallel-size "$VLLM_TENSOR_PARALLEL"
  --enable-prefix-caching
  --enable-chunked-prefill
)
if [[ -n "${VLLM_API_KEY:-}" && "${VLLM_API_KEY^^}" != "EMPTY" ]]; then
  ARGS+=(--api-key "$VLLM_API_KEY")
else
  # Unset so vLLM does not read VLLM_API_KEY=EMPTY from the environment as a literal password.
  unset VLLM_API_KEY
fi
if [[ -n "${VLLM_SERVED_MODEL_NAME:-}" ]]; then
  ARGS+=(--served-model-name "$VLLM_SERVED_MODEL_NAME")
fi
if [[ -n "${VLLM_REASONING_PARSER:-}" ]]; then
  ARGS+=(--reasoning-parser "$VLLM_REASONING_PARSER")
fi
if [[ -n "${VLLM_DOWNLOAD_DIR:-}" ]]; then
  ARGS+=(--download-dir "$VLLM_DOWNLOAD_DIR")
fi
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  ARGS+=(${VLLM_EXTRA_ARGS})
fi

echo "[start_vllm_server] vllm ${ARGS[*]//${VLLM_API_KEY:-__none__}/***}"
exec vllm "${ARGS[@]}"
