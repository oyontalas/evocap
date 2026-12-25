#!/bin/bash
# Quick launch script for a single CaP-X experiment using Volcengine Ark.
#
# Default: glm-5.2 on Volcengine Ark (火山引擎方舟, OpenAI-compatible API)
#
# Usage:
#   bash run-llm-server.sh                    # cube_stack with glm-5.2
#   bash run-llm-server.sh <config>           # custom config
#   bash run-llm-server.sh <config> <model>   # custom config + model

set -e
cd "$(git rev-parse --show-toplevel)"

CONFIG=${1:-env_configs/cube_stack/franka_robosuite_cube_stack.yaml}
MODEL=${2:-glm-5.2}

# Volcengine Ark — OpenAI-compatible endpoint
ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/coding/v3"

export MUJOCO_GL=egl

echo "=== CaP-X Single Experiment ==="
echo "  Config: $CONFIG"
echo "  Model:  $MODEL"
echo "  Server: $ARK_BASE_URL"
echo ""

source .venv/bin/activate

python -m secap.envs.launch \
    --config-path "$CONFIG" \
    --model "$MODEL" \
    --server-url "$ARK_BASE_URL/chat/completions" \
    --total-trials 3 \
    --num-workers 1
