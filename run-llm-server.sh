#!/bin/bash
# Quick launch script for a SelfCAP basic experiment using a real LLM,
# mirroring cap-x's own `run-llm-server.sh` (same Volcengine Ark endpoint
# and default model), instead of the offline mock.
#
# Usage:
#   bash run-llm-server.sh                          # cube_lift+cube_stack+cube_restack, glm-5.2, 20 iters
#   bash run-llm-server.sh <model>                   # custom model
#   bash run-llm-server.sh <model> <iterations>      # custom model + iteration count
#   bash run-llm-server.sh <model> <iterations> <extra run_basic_experiment.py args...>

set -e
cd "$(dirname "$0")"

MODEL=${1:-glm-5.2}
ITERATIONS=${2:-20}
shift 2 2>/dev/null || shift $# # consume $1/$2 if present, leave the rest as passthrough args

# Volcengine Ark (火山引擎方舟) — OpenAI-compatible endpoint, same as cap-x's
# run-llm-server.sh.
ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/coding/v3"
: "${ARK_API_KEY:?Set ARK_API_KEY in the environment before launching}"

export SELFCAP_MODEL="$MODEL"
export SELFCAP_SERVER_URL="$ARK_BASE_URL/chat/completions"
export SELFCAP_API_KEY="$ARK_API_KEY"
export MUJOCO_GL=egl

echo "=== SelfCAP Basic Experiment (real LLM) ==="
echo "  Model:      $SELFCAP_MODEL"
echo "  Server:     $SELFCAP_SERVER_URL"
echo "  Iterations: $ITERATIONS"
echo ""

.venv/bin/python scripts/run_basic_experiment.py \
    --model "$SELFCAP_MODEL" \
    --iterations "$ITERATIONS" \
    --output-dir "runs/basic_experiment_${SELFCAP_MODEL}" \
    "$@"
