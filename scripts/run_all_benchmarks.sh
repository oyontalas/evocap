#!/bin/bash
# ============================================================================
# run_all_benchmarks.sh
# Run all three CaP-X benchmarks (Robosuite, LIBERO-PRO, BEHAVIOR) sequentially
# and aggregate final results into a single report.
#
# Usage:
#   bash scripts/run_all_benchmarks.sh [OPTIONS]
#
# Options:
#   --robosuite-only          Skip LIBERO and BEHAVIOR
#   --libero-only             Skip Robosuite and BEHAVIOR
#   --behavior-only           Skip Robosuite and LIBERO
#   --skip-robosuite          Skip Robosuite benchmark
#   --skip-libero             Skip LIBERO-PRO benchmark
#   --skip-behavior           Skip BEHAVIOR benchmark
#   --workers N               Parallel workers per task (default: 4)
#   --model MODEL             Model name override (default: glm-5.2)
#   --trials N                Override trials count for all benchmarks
#   --behavior-tasks T1,T2    Comma-separated BEHAVIOR activity names (default: subset)
#   --output-dir DIR          Root output directory (default: ./outputs)
#   --no-servers              Don't auto-start perception servers
#   --aggregate-only          Skip running, just aggregate existing results
#   -h, --help                Show this help
#
# Notes:
#   - Robosuite uses  .venv          (Python 3.10)
#   - LIBERO-PRO uses .venv-libero   (Python 3.12, separate due to robosuite conflict)
#   - BEHAVIOR uses  secap/third_party/b1k/.venv  (Isaac Sim + OmniGibson)
#   - Each benchmark runs in its own venv; the script switches automatically.
# ============================================================================

set -euo pipefail

# Resolve repo root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ---- Defaults ----
RUN_ROBOSUITE=true
RUN_LIBERO=true
RUN_BEHAVIOR=true
WORKERS=4
MODEL="glm-5.2"
TRIALS_OVERRIDE=""
OUTPUT_DIR="./outputs"
START_SERVERS=true
AGGREGATE_ONLY=false

# Volcengine Ark API (OpenAI-compatible) — default LLM provider
ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/coding/v3"

# Default BEHAVIOR tasks — a representative subset of the 50-task benchmark.
# To run ALL 50, set BEHAVIOR_TASKS="all" (very slow).
BEHAVIOR_TASKS="turning_on_radio,picking_up_trash,clean_a_trumpet,make_pizza,setting_mousetraps"

# Default Robosuite tasks — base (non-multiturn, non-privileged) configs
ROBOSUITE_CONFIGS=(
    "env_configs/cube_lifting/franka_robosuite_cube_lifting.yaml"
    "env_configs/cube_stack/franka_robosuite_cube_stack.yaml"
    "env_configs/cube_restack/franka_robosuite_cube_restack.yaml"
    "env_configs/spill_wipe/franka_robosuite_spill_wipe.yaml"
    "env_configs/nut_assembly/franka_robosuite_nut_assembly.yaml"
    "env_configs/two_arm_lift/franka_robosuite_two_arm_lift.yaml"
    "env_configs/two_arm_handover/two_arm_handover.yaml"
)

# ---- Parse args ----
while [[ $# -gt 0 ]]; do
    case "$1" in
        --robosuite-only)   RUN_LIBERO=false; RUN_BEHAVIOR=false; shift ;;
        --libero-only)      RUN_ROBOSUITE=false; RUN_BEHAVIOR=false; shift ;;
        --behavior-only)    RUN_ROBOSUITE=false; RUN_LIBERO=false; shift ;;
        --skip-robosuite)   RUN_ROBOSUITE=false; shift ;;
        --skip-libero)      RUN_LIBERO=false; shift ;;
        --skip-behavior)    RUN_BEHAVIOR=false; shift ;;
        --workers)          WORKERS="$2"; shift 2 ;;
        --model)            MODEL="$2"; shift 2 ;;
        --trials)           TRIALS_OVERRIDE="$2"; shift 2 ;;
        --behavior-tasks)   BEHAVIOR_TASKS="$2"; shift 2 ;;
        --output-dir)       OUTPUT_DIR="$2"; shift 2 ;;
        --no-servers)       START_SERVERS=false; shift ;;
        --aggregate-only)   AGGREGATE_ONLY=true; shift ;;
        -h|--help)
            head -40 "$0" | tail -38
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

mkdir -p logs

# ---- Helper: start perception servers ----
start_servers() {
    if [ "$START_SERVERS" = false ]; then
        echo "[run_all] Skipping server startup (--no-servers)"
        return
    fi

    echo "=== Checking perception servers ==="
    source .venv/bin/activate

    # SAM3 (segmentation)
    if ! curl -sf -o /dev/null --connect-timeout 2 http://127.0.0.1:8114/ 2>/dev/null; then
        echo "  Starting SAM3 on :8114..."
        nohup python -m secap.serving.launch_sam3_server --device cuda --port 8114 --host 127.0.0.1 > logs/sam3.log 2>&1 &
    else
        echo "  SAM3 :8114 already running"
    fi

    # ContactGraspNet (grasp planning)
    if ! curl -sf -o /dev/null --connect-timeout 2 http://127.0.0.1:8115/ 2>/dev/null; then
        echo "  Starting GraspNet on :8115..."
        nohup python -m secap.serving.launch_contact_graspnet_server --port 8115 --host 127.0.0.1 > logs/graspnet.log 2>&1 &
    else
        echo "  GraspNet :8115 already running"
    fi

    # PyRoKi (IK) — only needed for Franka (Robosuite + LIBERO)
    if ! curl -sf -o /dev/null --connect-timeout 2 http://127.0.0.1:8116/ 2>/dev/null; then
        echo "  Starting PyRoKi on :8116..."
        nohup python -m secap.serving.launch_pyroki_server --port 8116 --host 127.0.0.1 --robot panda_description --target-link panda_hand > logs/pyroki.log 2>&1 &
    else
        echo "  PyRoKi :8116 already running"
    fi

    # Optional local OpenRouter proxy
    # if ! curl -sf -o /dev/null --connect-timeout 2 http://127.0.0.1:8110/health 2>/dev/null; then
    #     echo "  Starting NV LLM proxy on :8110..."
    #     if [ -f .openrouterkey ]; then
    #         nohup python -m secap.serving.openrouter_server --key-file .openrouterkey --port 8110 > logs/nv_server.log 2>&1 &
    #     else
    #         echo "  WARNING: .openrouterkey not found — LLM proxy not started"
    #     fi
    # else
    #     echo "  NV LLM :8110 already running"
    # fi

    echo "  Waiting 30s for servers to warm up..."
    sleep 30
}

# ---- Helper: run Robosuite benchmark ----
run_robosuite() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  BENCHMARK 1/3: ROBOSUITE  (Franka, 7 task families)       ║"
    echo "╚══════════════════════════════════════════════════════════════╝"
    source .venv/bin/activate
    export MUJOCO_GL=egl

    local trial_flag=""
    if [ -n "$TRIALS_OVERRIDE" ]; then
        trial_flag="--total-trials $TRIALS_OVERRIDE"
    fi

    for config in "${ROBOSUITE_CONFIGS[@]}"; do
        echo ""
        echo "--- Robosuite: $config ---"
        python -m secap.envs.launch \
            --config-path "$config" \
            --model "$MODEL" \
            --server-url "$ARK_BASE_URL/chat/completions" \
            --num-workers "$WORKERS" \
            $trial_flag \
            2>&1 | tee "logs/robosuite_$(basename "$config" .yaml).log"
    done
}

# ---- Helper: run LIBERO-PRO benchmark ----
run_libero() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  BENCHMARK 2/3: LIBERO-PRO  (6 suites × 10 tasks = 60)      ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    # LIBERO requires its own venv (robosuite version conflict)
    if [ ! -f .venv-libero/bin/activate ]; then
        echo "ERROR: .venv-libero not found. Please set up LIBERO first:"
        echo "  uv venv .venv-libero --python 3.12"
        echo "  source .venv-libero/bin/activate"
        echo "  uv sync --active --extra libero --extra contactgraspnet"
        return 1
    fi

    source .venv-libero/bin/activate
    export MUJOCO_GL=egl
    export CUDA_VISIBLE_DEVICES=""
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

    local trial_flag=""
    if [ -n "$TRIALS_OVERRIDE" ]; then
        trial_flag="--args.total-trials $TRIALS_OVERRIDE"
    fi

    python -m secap.envs.scripts.run_libero_batch \
        --args.base-config-path env_configs/libero/franka_libero_cap_agent0.yaml \
        --args.models "$MODEL" \
        --args.server-url "$ARK_BASE_URL/chat/completions" \
        --args.output-dir "$OUTPUT_DIR/libero_batch_run" \
        --args.num-workers "$WORKERS" \
        $trial_flag \
        2>&1 | tee logs/libero_batch.log
}

# ---- Helper: run BEHAVIOR benchmark ----
run_behavior() {
    echo ""
    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  BENCHMARK 3/3: BEHAVIOR-1K  (R1Pro, Isaac Sim)             ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    local B1K_VENV="secap/third_party/b1k/.venv"
    if [ ! -f "$B1K_VENV/bin/activate" ]; then
        echo "ERROR: b1k venv not found at $B1K_VENV"
        echo "  Please install BEHAVIOR first:"
        echo "  cd secap/third_party/b1k && ./uv_install.sh --dataset"
        return 1
    fi

    source "$B1K_VENV/bin/activate"
    export OMNI_KIT_ACCEPT_EULA=YES
    export OMNIGIBSON_HEADLESS=1

    local trial_flag=""
    if [ -n "$TRIALS_OVERRIDE" ]; then
        trial_flag="--total-trials $TRIALS_OVERRIDE"
    fi

    # Map activity names to config files
    IFS=',' read -ra TASK_ARRAY <<< "$BEHAVIOR_TASKS"
    for activity in "${TASK_ARRAY[@]}"; do
        activity=$(echo "$activity" | xargs)  # trim whitespace

        # Determine config file
        local config=""
        case "$activity" in
            turning_on_radio)    config="env_configs/r1pro/r1pro_pick_up_radio.yaml" ;;
            picking_up_trash)    config="env_configs/r1pro/r1pro_pick_up_trash.yaml" ;;
            *)                   config="env_configs/r1pro/b1k_${activity}.yaml" ;;
        esac

        if [ ! -f "$config" ]; then
            echo "WARNING: Config not found for '$activity': $config — skipping"
            continue
        fi

        echo ""
        echo "--- BEHAVIOR: $activity ($config) ---"
        python -m secap.envs.launch \
            --config-path "$config" \
            --model "$MODEL" \
            --server-url "$ARK_BASE_URL/chat/completions" \
            $trial_flag \
            2>&1 | tee "logs/behavior_${activity}.log"
    done
}

# ---- Main ----
echo "╔═════════════════════════════════════════════════════════════════════╗"
echo "║  CaP-X Full Benchmark Runner                                        ║"
echo "║  Model: $MODEL"
echo "║  Workers: $WORKERS"
echo "║  Output: $OUTPUT_DIR"
if [ -n "$TRIALS_OVERRIDE" ]; then
    echo "║  Trials override: $TRIALS_OVERRIDE"
fi
echo "╠═════════════════════════════════════════════════════════════════════╣"
echo "║  Robosuite:  $RUN_ROBOSUITE"
echo "║  LIBERO-PRO: $RUN_LIBERO"
echo "║  BEHAVIOR:   $RUN_BEHAVIOR"
echo "╚═════════════════════════════════════════════════════════════════════╝"

if [ "$AGGREGATE_ONLY" = true ]; then
    echo "Skipping benchmark execution (--aggregate-only)"
else
    start_servers

    FAILED_BENCHMARKS=()

    if [ "$RUN_ROBOSUITE" = true ]; then
        run_robosuite || FAILED_BENCHMARKS+=("Robosuite")
    fi

    if [ "$RUN_LIBERO" = true ]; then
        run_libero || FAILED_BENCHMARKS+=("LIBERO-PRO")
    fi

    if [ "$RUN_BEHAVIOR" = true ]; then
        run_behavior || FAILED_BENCHMARKS+=("BEHAVIOR")
    fi

    if [ ${#FAILED_BENCHMARKS[@]} -gt 0 ]; then
        echo ""
        echo "WARNING: Some benchmarks failed: ${FAILED_BENCHMARKS[*]}"
    fi
fi

# ---- Aggregate results ----
echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  Aggregating Final Results                                   ║"
echo "╚══════════════════════════════════════════════════════════════╝"

source .venv/bin/activate
python scripts/aggregate_results.py --args.output-dir "$OUTPUT_DIR"

echo ""
echo "Done! Full report saved to: $OUTPUT_DIR/benchmark_report.txt"
echo "CSV summary saved to:      $OUTPUT_DIR/benchmark_summary.csv"
