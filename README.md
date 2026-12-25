# SeCAP

### Self-Evolving Code-as-Policy: A Multi-Agent Framework for Self-Improving Robot Manipulation

SeCAP extends the [CaP-X](https://github.com/capgym/cap-x) framework with a multi-agent self-improvement system. It inherits CaP-X's gym environments, vision/control APIs, and benchmark tasks, and adds a self-evolving skill library driven by two cooperating agents:

| Agent | Role |
|-------|------|
| **ExecutorAgent** | Generates Python code to solve manipulation tasks. Has access to environment APIs, visual feedback, and the shared skill library. |
| **SummarizerAgent** | Improves failed code (debugging) and extracts reusable skills from successful code (abstraction). Skills are promoted to the library for future use. |
| **SeCAPOrchestrator** | Coordinates the multi-agent loop: generate → execute → improve/extract → repeat. |

The **self-improvement loop**: better skills → better code generation → more successful trials → more skills extracted.

---

## Architecture

```
secap/
├── secap/                    # Main package (renamed from capx)
│   ├── agents/               # NEW: Multi-agent self-improvement framework
│   │   ├── base_agent.py     #   Base agent class with LLM + skill library access
│   │   ├── executor.py       #   ExecutorAgent: code generation
│   │   ├── summarizer.py     #   SummarizerAgent: code debugging + skill extraction
│   │   ├── orchestrator.py   #   SeCAPOrchestrator: multi-agent coordination
│   │   └── launch_secap.py   #   CLI entry point for self-improving mode
│   ├── envs/                 # Gym environments (from CaP-X)
│   ├── integrations/         # Vision + control APIs (from CaP-X)
│   ├── skills/               # Evolving skill library (from CaP-X, extended)
│   ├── llm/                  # LLM client (from CaP-X)
│   ├── serving/              # Perception server launchers (from CaP-X)
│   └── utils/                # Utilities (from CaP-X)
├── benchmarks/               # Benchmark task presets
├── env_configs/              # Additional environment configurations
├── scripts/                  # Run scripts (from CaP-X)
├── tests/                    # Tests (from CaP-X)
└── docs/                     # Documentation (from CaP-X)
```

## Quick Start

First complete [installation](#installation) and select a simulator. Run commands from the checkout root.
The default model is `glm-5.2` on Volcengine Ark. Export `ARK_API_KEY` in your shell for Ark.
Local servers and offline result aggregation do not require an Ark key.
For another endpoint, pass `--server-url` and `--model` as described in [Configuration](docs/configuration.md).

### Standard evaluation (CaP-X compatible)

```bash
uv run --no-sync --active secap/envs/launch.py --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml
```

### Self-improving multi-agent mode

```bash
uv run --no-sync --active secap/agents/launch_secap.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml \
    --trials 10 \
    --max-turns 10 \
    --output-dir ./outputs/secap_cube_stack
```

---
**SeCAP** is an open-access framework for systematically studying Code-as-Policy agents in robot manipulation. It consists of four components:


| Component      | What it does                                                                                                                                                                                   |
| -------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **SeCAP-Gym**    | Interactive Gymnasium environments where agents control robots by generating Python code that composes perception and control primitives. 39 tasks across Robosuite, LIBERO-PRO, and BEHAVIOR. |
| **SeCAP-Bench**  | Systematic benchmark evaluating coding agents across abstraction levels, interaction modes, and visual grounding modalities. 8 tiers (S1-S4 single-turn, M1-M4 multi-turn).                    |
| **SeCAP-Agent0** | Training-free agentic framework with multi-turn visual differencing, auto-synthesized skill libraries, and parallel ensembled reasoning.                                                       |
| **SeCAP-RL**     | Reinforcement learning on the coding agent via GRPO, using environment rewards to post-train language models. Transfers from sim to real with minimal gap.                                     |


---

## Installation

SeCAP uses [uv](https://docs.astral.sh/uv/) for dependency management. Requires **Python 3.10** and a **CUDA-capable GPU**.

Use the `secap` branch of EvoCAP. If you already have its worktree, skip the clone and run the remaining commands there.
See [Third-party dependencies and local resources](THIRD_PARTY.md) for sources, licenses and asset mappings.

```bash
git clone --branch secap https://github.com/oyontalas/evocap.git secap
cd secap

# Initialize the eight pinned dependencies before installing Python packages.
git submodule update --init

# Install uv (if not present)
curl -LsSf https://astral.sh/uv/install.sh | sh

uv python install 3.10
# Create the environment only on a fresh checkout.
test -d .venv || uv venv -p 3.10

# Base install
uv sync
```

### Simulator-specific setup

Pick **one** simulator family to install, as Robosuite (1.5.1) and LIBERO (`robosuite==1.4.0`) would be in conflict.

#### Robosuite

```bash
uv sync --extra robosuite
```

#### LIBERO-PRO

LIBERO requires a **separate virtual environment**.

```bash
uv venv .venv-libero --python 3.12
source .venv-libero/bin/activate
uv sync --active --extra libero --extra contactgraspnet
```

See [docs/libero-tasks.md](docs/libero-tasks.md) for running any of 130+ LIBERO tasks.

#### BEHAVIOR (Isaac Sim)

BEHAVIOR tasks run on NVIDIA Isaac Sim via OmniGibson. Requires Python 3.10 and CUDA 12.x.

```bash
cd secap/third_party/b1k
./uv_install.sh --dataset          # installs OmniGibson, Isaac Sim, BDDL, cuRobo, and downloads assets
cd ../../..                        # back to repo root

# Post-install fix — copy cuRobo JIT headers (run with b1k venv active)
source secap/third_party/b1k/.venv/bin/activate
cp secap/third_party/curobo/src/curobo/curobolib/cpp/*.h \
   $(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")/curobo/curobolib/cpp/
```

> The `--dataset` flag downloads robot assets, BEHAVIOR-1K scene/object assets, and 2025 challenge task instances. You will be prompted to accept the NVIDIA Isaac Sim EULA and BEHAVIOR dataset license. To auto-accept, add `--accept-dataset-tos`.

For headless servers:
```bash
sudo apt-get update && sudo apt-get install -y libegl1 libgl1
```

See [docs/behavior-tasks.md](docs/behavior-tasks.md) for task details and expected baselines.

### Optional extras

```bash
uv sync --extra verl             # RL training with VeRL/GRPO
uv sync --extra contactgraspnet  # Contact-GraspNet grasp planning
uv sync --extra curobo           # cuRobo GPU-accelerated IK & motion planning (requires CUDA)
```

## Running evaluations

### 1. Perception servers (auto-launched)

Perception servers (SAM3, ContactGraspNet, PyRoKi) are **auto-launched** by the YAML config when you run an evaluation. No manual setup required for most configs.

> **SAM3 authentication:** SAM3 weights require HuggingFace access. Request access at the [SAM3 repo](https://github.com/facebookresearch/sam3), then authenticate locally with `huggingface-cli login`. Weights are cached after first download.

To pre-launch servers (e.g. for sharing across multiple eval runs):

```bash
# Start SAM3 + GraspNet + PyRoKi with automatic GPU allocation
uv run --no-sync --active secap/serving/launch_servers.py --profile default
```

Use `--dry-run` to preview the allocation. Other profiles:

```bash
--profile full      # All perception servers (SAM3, GraspNet, PyRoKi, OWL-ViT, SAM2)
--profile minimal   # PyRoKi only (for oracle/privileged evals)
```

### 2. Set up an LLM proxy

The examples below use the optional OpenRouter proxy. Start it in a separate terminal and leave it running during evaluation.

```bash
# OpenRouter (get a key at openrouter.ai/keys)
read -rsp "OpenRouter API key: " key
(umask 077 && printf '%s\n' "$key" > .openrouterkey)
unset key
uv run --no-sync --active secap/serving/openrouter_server.py --key-file .openrouterkey --port 8110
```

The proxy reads the Git-ignored file `.openrouterkey`. Pass its URL explicitly to the launcher.

See [docs/configuration.md](docs/configuration.md) for all provider options (OpenRouter, vLLM, custom).

### 3. Run evaluation

```bash
# Robosuite: single-turn benchmark (100 trials, 12 parallel workers)
uv run --no-sync --active secap/envs/launch.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml \
    --server-url http://127.0.0.1:8110/chat/completions \
    --model "google/gemini-3.1-pro-preview"

# Robosuite: multi-turn with visual differencing
uv run --no-sync --active secap/envs/launch.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack_multiturn_vdm.yaml \
    --server-url http://127.0.0.1:8110/chat/completions \
    --model "google/gemini-3.1-pro-preview"

# LIBERO-PRO: spatial task (requires .venv-libero)
source .venv-libero/bin/activate
uv run --no-sync --active secap/envs/launch.py \
    --config-path env_configs/libero/franka_libero_spatial_0.yaml \
    --server-url http://127.0.0.1:8110/chat/completions \
    --model "google/gemini-3.1-pro-preview"

# BEHAVIOR: R1Pro radio pickup (20 trials) — requires b1k venv
source secap/third_party/b1k/.venv/bin/activate
OMNI_KIT_ACCEPT_EULA=YES OMNIGIBSON_HEADLESS=1 \
uv run --no-sync --active secap/envs/launch.py \
    --config-path env_configs/r1pro/r1pro_pick_up_radio.yaml \
    --server-url http://127.0.0.1:8110/chat/completions \
    --model "google/gemini-3.1-pro-preview"

# Interactive Web UI (return to the Robosuite environment)
source .venv/bin/activate
uv run --no-sync --active secap/envs/launch.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml \
    --web-ui True
# Open http://localhost:8200

# Regression tests
./scripts/regression_test.sh quick    # 10-trial smoke test (~30s)
./scripts/regression_test.sh test1    # Full single-turn (~3 min)
```

> **Tip (BEHAVIOR):** Isaac Sim uses `OMNIGIBSON_GPU_ID` (not `CUDA_VISIBLE_DEVICES`) to select the GPU. For best performance on multi-GPU systems, run perception servers on a separate GPU (e.g. `OMNIGIBSON_GPU_ID=0` for the eval, and pre-launch SAM3/GraspNet with `CUDA_VISIBLE_DEVICES=1`). Set `OMNI_KIT_ACCEPT_EULA=YES` and `OMNIGIBSON_HEADLESS=1` for headless evaluation.

---

## Documentation

| Guide | Contents |
| ----- | -------- |
| [Adding Environments](docs/adding-environments.md) | Creating simulators, task environments, YAML configs |
| [Adding APIs](docs/adding-apis.md) | Implementing and registering new robot control APIs |
| [Configuration](docs/configuration.md) | YAML format, CLI flags, LLM provider setup |
| [LIBERO-PRO Tasks](docs/libero-tasks.md) | Setup, running any of 130+ LIBERO tasks, suite reference |
| [BEHAVIOR Tasks](docs/behavior-tasks.md) | Setup, R1Pro tasks, expected baselines, environment variables |
| [Development](docs/development.md) | Testing, linting, LIBERO/GraspNet setup, checkpoints, known issues |
| [Real-World Franka Panda Bringup](docs/real-franka.md) | Bringup with robots_realtime, real-robot QuickStart |
| [RL Training](docs/rl-training.md) | SeCAP-RL with GRPO/VeRL, sim-to-real transfer |
| [Skill Library Compilation](scripts/skill_library_compilation/README.md) | Analyze eval outputs, compile reusable skill libraries |

---

## Citation

```bibtex
@article{fu2025capx,
  title     = {{SeCAP}: A Framework for Benchmarking and Improving Coding Agents for Robot Manipulation},
  author    = {Fu, Max and Yu, Justin and El-Refai, Karim and Kou, Ethan and Xue, Haoru and Huang, Huang and Xiao, Wenli and Wang, Guanzhi and Li, Fei-Fei and Shi, Guanya and Wu, Jiajun and Sastry, Shankar and Zhu, Yuke and Goldberg, Ken and Fan, Jim},
  journal   = {arXiv preprint arXiv:2603.22435},
  year      = {2025},
  url       = {https://arxiv.org/abs/2603.22435}
}
```

## License

See the [MIT License](LICENSE) and the [third-party notices](THIRD_PARTY.md).
