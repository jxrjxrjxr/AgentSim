#!/usr/bin/env bash
# Start in the run directory containing ucm.yaml. Arguments: model path, port.
set -eu
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export ENABLE_UCM_PATCH=1
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=60
export UCM_LOG_TO_FILE=1
export UCM_LOG_LEVEL=info
export UCM_LOG_PATH="$PWD/log"

exec vllm serve "$1" \
    --served-model-name kvready-14b \
    --host 127.0.0.1 \
    --port "$2" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --block-size 128 \
    --gpu-memory-utilization 0.95 \
    --max-model-len 32768 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 8192 \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"UCM_CONFIG_FILE": "ucm.yaml"}
    }'
