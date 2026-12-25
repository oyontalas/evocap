#!/bin/bash
# ============================================================================
# run_robosuite.sh
# Run the three core Robosuite benchmarks (cube_lifting, cube_stack, cube_restack)
# with glm-5.2 on Volcengine Ark.
#
# Perception servers (SAM3, ContactGraspNet, PyRoKi) are managed automatically
# by secap.envs.launch — it reads the api_servers section from each YAML config,
# starts them as daemon subprocesses, and terminates them on exit (including
# Ctrl+C). No manual server management is needed in this script.
#
# Usage:
#   bash scripts/run_robosuite.sh [OPTIONS]
#
# Options:
#   --trials N         Number of trials per task (default: 10)
#   --workers N        Parallel workers (default: 4)
#   --model MODEL      Model name (default: glm-5.2)
#   --only TASK        Run only one task: lifting|stack|restack
#   -h, --help         Show this help
#
# Example:
#   bash scripts/run_robosuite.sh
#   bash scripts/run_robosuite.sh --trials 10 --workers 4
#   bash scripts/run_robosuite.sh --only stack
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ---- Defaults ----
TRIALS=10
WORKERS=4
MODEL="glm-5.2"
ONLY=""

# Volcengine Ark API (OpenAI-compatible)
ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/coding/v3/chat/completions"

# ---- Parse args ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --trials)        TRIALS="$2"; shift 2 ;;
        --workers)       WORKERS="$2"; shift 2 ;;
        --model)         MODEL="$2"; shift 2 ;;
        --only)          ONLY="$2"; shift 2 ;;
        -h|--help)
            head -28 "$0" | tail -26
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

mkdir -p logs

# ---- Helper: run a single task ----
# launch.py automatically:
#   1. Reads api_servers from the YAML config
#   2. Starts SAM3/GraspNet/PyRoKi as daemon subprocesses (skips if port in use)
#   3. Waits for ports to be ready
#   4. Runs all trials
#   5. Terminates all servers in a finally block (even on Ctrl+C / error)
run_task() {
    local task_name="$1"
    local config_path="$2"

    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  TASK: $task_name"
    echo "╚══════════════════════════════════════════════════════════════╝"

    python -m secap.envs.launch \
        --config-path "$config_path" \
        --model "$MODEL" \
        --server-url "$ARK_BASE_URL" \
        --num-workers "$WORKERS" \
        --total-trials "$TRIALS" \
        2>&1 | tee "logs/robosuite_${task_name}.log"
}

# ---- Main ----
source .venv/bin/activate
export MUJOCO_GL=egl

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  Robosuite Benchmark  |  Model: $MODEL  |  Trials: $TRIALS  |  Workers: $WORKERS"
echo "  Servers (SAM3/GraspNet/PyRoKi) managed automatically by launch.py"
echo "═══════════════════════════════════════════════════════════════"

case "$ONLY" in
    lifting|"")
        run_task "cube_lifting" "env_configs/cube_lifting/franka_robosuite_cube_lifting.yaml"
        ;;
esac

case "$ONLY" in
    stack|"")
        run_task "cube_stack" "env_configs/cube_stack/franka_robosuite_cube_stack.yaml"
        ;;
esac

case "$ONLY" in
    restack|"")
        run_task "cube_restack" "env_configs/cube_restack/franka_robosuite_cube_restack.yaml"
        ;;
esac

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo "  All tasks complete!"
echo "  Results: outputs/$MODEL/  (auto-organized by model name)"
echo "  Logs:    logs/"
echo "═══════════════════════════════════════════════════════════════"
