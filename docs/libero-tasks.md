# LIBERO-PRO Tasks

SeCAP supports LIBERO-PRO tasks by adding additional environment configs.

## Setup

LIBERO requires a **separate virtual environment** because its Robosuite fork conflicts with the standard Robosuite used by other tasks.

```bash
# 1. Create a dedicated LIBERO venv
uv venv .venv-libero --python 3.12
source .venv-libero/bin/activate

# 2. Install LIBERO dependencies (--active targets the activated venv)
uv sync --active --extra libero --extra contactgraspnet

# 3. Set up an LLM proxy (needed for code generation)
read -rsp "OpenRouter API key: " key
(umask 077 && printf '%s\n' "$key" > .openrouterkey)
unset key
python secap/serving/openrouter_server.py --key-file .openrouterkey --port 8110
```

> **Note:** The PyRoKi IK server (port 8116) is auto-started by the YAML config. No manual setup needed.

### Headless / non-interactive setup

On headless servers or in non-interactive environments (CI, Docker), LIBERO needs a config file at `~/.libero/config.yaml` pointing to the submodule paths. Create it manually if the interactive setup prompt is not available:

```bash
mkdir -p ~/.libero
cat > ~/.libero/config.yaml << EOF
assets: $(pwd)/secap/third_party/LIBERO-PRO/libero/libero/assets
bddl_files: $(pwd)/secap/third_party/LIBERO-PRO/libero/libero/bddl_files
benchmark_root: $(pwd)/secap/third_party/LIBERO-PRO/libero/libero
datasets: $(pwd)/secap/third_party/LIBERO-PRO/libero/datasets
init_states: $(pwd)/secap/third_party/LIBERO-PRO/libero/libero/init_files
EOF
```

## Running a Task

### Web UI (recommended for exploration)

```bash
source .venv-libero/bin/activate
python secap/envs/launch.py \
    --config-path env_configs/libero/franka_libero_spatial_0.yaml \
    --web-ui True
```

### Headless evaluation

```bash
source .venv-libero/bin/activate
python secap/envs/launch.py \
    --config-path env_configs/libero/franka_libero_spatial_0.yaml \
    --server-url http://127.0.0.1:8110/chat/completions \
    --model google/gemini-3.1-pro-preview \
    --total-trials 10
```

## Choosing a Task

Each LIBERO task is specified by a **suite name** and **task index**. The YAML config's `low_level` field follows the pattern:

```
low_level:
  _target_: secap.envs.simulators.libero.FrankaLiberoEnv
  suite_name: <suite_name>
  task_id: <task_id>
```

For example, to run `libero_goal` task 2 ("put the wine bottle on top of the cabinet"), set:

```yaml
low_level:
  _target_: secap.envs.simulators.libero.FrankaLiberoEnv
  suite_name: libero_goal
  task_id: 2
```

### Available Suites, LIBERO

| Suite | Tasks | Description |
|-------|-------|-------------|
| `libero_10` | 10 | Core benchmark tasks (multi-object, multi-step) |
| `libero_90` | 90 | Extended benchmark (diverse kitchen/living room scenes) |
| `libero_object` | 10 | Object generalization (same scene, different objects) |
| `libero_spatial` | 10 | Spatial generalization (same objects, different positions) |
| `libero_goal` | 10 | Goal generalization (same scene, different goals) |

### Available Suites, LIBERO-PRO
| `libero_10_swap` | 10 | Position perturbation on `libero_10` |
| `libero_10_task` | 10 | Task perturbation on `libero_10` |
| `libero_object_swap` | 10 | Position perturbation on `libero_object` |
| `libero_object_task` | 10 | Task perturbation on `libero_object` |
| `libero_spatial_swap` | 10 | Position perturbation on `libero_spatial` |
| `libero_spatial_task` | 10 | Task perturbation on `libero_spatial` |
| `libero_goal_swap` | 10 | Position perturbation on `libero_goal` |
| `libero_goal_task` | 10 | Task perturbation on `libero_goal` |

All other LIBERO-PRO perturbations (i.e. Obj, Sem, Env) are also supported. To view the full list with the exact suite names please run the following in your terminal.

```bash
source .venv-libero/bin/activate
python -c "
from libero import benchmark  # type: ignore[import-not-found]
benchmark_dict = benchmark.get_benchmark_dict(help=True)"
```

### Example Tasks

**libero_10:**
| Index | Task |
|-------|------|
| 0 | Put both the alphabet soup and the tomato sauce in the basket |
| 1 | Put both the cream cheese box and the butter in the basket |
| 2 | Turn on the stove and put the moka pot on it |

**libero_spatial:**
| Index | Task |
|-------|------|
| 0 | Pick up the black bowl between the plate and the ramekin and place it on the plate |
| 1 | Pick up the black bowl next to the ramekin and place it on the plate |
| 2 | Pick up the black bowl from table center and place it on the plate |

**libero_goal:**
| Index | Task |
|-------|------|
| 0 | Open the middle drawer of the cabinet |
| 1 | Put the bowl on the stove |
| 2 | Put the wine bottle on top of the cabinet |

To list all tasks in a suite:

```bash
source .venv-libero/bin/activate
python -c "
from libero import benchmark
suite = benchmark.get_benchmark_dict()['libero_spatial']()
for i in range(suite.n_tasks):
    print(f'  [{i}] {suite.get_task(i).language}')
"
```

## Creating a Config for Any Task

Copy an existing config and change `suite_name` and `task_id`:

```bash
cp env_configs/libero/franka_libero_spatial_0.yaml env_configs/libero/franka_libero_goal_5.yaml
```

Then edit `suite_name` and `task_id` in the new file:

```yaml
low_level:
  _target_: secap.envs.simulators.libero.FrankaLiberoEnv
  suite_name: libero_goal
  task_id: 5
```

The task prompt is automatically populated from LIBERO's task language description via the `{libero_environment_goal}` placeholder.

## Config Reference

```yaml
env:
  _target_: secap.envs.tasks.franka.franka_libero_env.FrankaLiberoCodeEnv
  cfg:
    _target_: secap.envs.tasks.base.CodeExecEnvConfig
    low_level:
      _target_: secap.envs.simulators.libero.FrankaLiberoEnv
      suite_name: libero_goal
      task_id: 5
    privileged: true                                       # true = ground-truth state
    apis:
      - FrankaLiberoPrivilegedApi                          # privileged API
    prompt: |
      You are controlling a Franka Emika robot with API described below.
      Goal: {libero_environment_goal}
      ...
```

## Available APIs

| API | Description |
|-----|-------------|
| `FrankaLiberoPrivilegedApi` | Ground-truth object poses, IK-based control (privileged) |
| `FrankaLiberoApi` | Perception-based control with SAM3 + GraspNet (requires servers) |
| `FrankaLiberoApiReduced` | Low-level abstractions for perception and control functions (requires servers) |
| `FrankaLiberoApiReducedSkillLibrary` | Low-level abstractions for perception and control functions + extra utility functions from automatically synthesized skill library (requires servers) |

## Using CuRobo
To use CuRobo uncomment the following functions in the API you want to use (i.e. `secap/integrations/franka/libero.py`, `secap/integrations/franka/libero_reduced.py`).

```python
def functions(self) -> dict[str, Any]:
  fns =  {
      ...
      # # CuRobo, uncomment these for the coding agent to use them!
      # "plan_grasp_trajectory": self.plan_grasp_trajectory,
      # "plan_with_grasped_object": self.plan_with_grasped_object,
      # "execute_joint_trajectory": self.execute_joint_trajectory,
  }
```
