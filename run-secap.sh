#!/bin/bash
# Quick launch script for SeCAP self-improving multi-agent mode.
#
# Usage:
#   bash run-secap.sh                                # cube_stack with glm-5.2
#   bash run-secap.sh <config>                       # custom config
#   bash run-secap.sh <config> <model>               # custom config + model
#   bash run-secap.sh <config> <model> <trials>      # custom config + model + trials

set -e
cd "$(git rev-parse --show-toplevel)"

CONFIG=${1:-benchmarks/cube_stack/franka_robosuite_cube_stack.yaml}
MODEL=${2:-glm-5.2}
TRIALS=${3:-10}

# Volcengine Ark - OpenAI-compatible endpoint
ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/coding/v3"

export MUJOCO_GL=egl

echo "=== SeCAP Self-Improving Multi-Agent ==="
echo "  Config: $CONFIG"
echo "  Model:  $MODEL"
echo "  Trials: $TRIALS"
echo "  Server: $ARK_BASE_URL"
echo ""

source .venv/bin/activate

python secap/agents/launch_secap.py \
    --config-path "$CONFIG" \
    --server-url "${ARK_BASE_URL}/chat/completions" \
    --model "$MODEL" \
    --trials "$TRIALS" \
    --max-turns 10 \
    --output-dir "./outputs/secap_$(basename "$CONFIG" .yaml)_${MODEL}"
