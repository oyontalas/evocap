# Benchmark setup

Run commands from the root of a clean EvoCAP checkout with Git and uv
installed. The two task families require different forks of the Python
package `robosuite`. Install them in separate environments. A checkout
can use ordinary local directories or links for `data`, `logs`,
`checkpoints` and `.venv`. Git ignores these paths. No sibling repository
is required at runtime.

## Robosuite

The four cube tasks use a 1.5.1 fork with custom cube dimensions and rewards.
The [Robosuite requirements](../requirements/robosuite.txt) pin that fork.
Linux with Python 3.10 and working MuJoCo EGL rendering is the tested setup.
The unit tests can run without the simulator by omitting the requirements file.

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e '.[dev]' -r requirements/robosuite.txt
.venv/bin/python -m pytest tests -q
EVOCAP_MODEL=mock .venv/bin/python scripts/run_training.py \
    --run-name smoke --num-rounds 1 --val-seeds-per-task 1
.venv/bin/python scripts/plot_history.py --run-name smoke
```

The mock injects occasional mistakes into its four cube task templates
to exercise the feedback loop. The same task, seed, attempt and context
produce the same mock code across processes. MuJoCo executes the code,
so individual trials can fail. Check `logs/runs/smoke/history.json` for
per-task results. Run in a disposable checkout to keep a training smoke
test from updating your existing skill library. For a read-only trial of
the shared skills, use `--num-rounds 0 --val-seeds-per-task 1`.

## LIBERO-PRO

This section reproduces the existing flat-package setup. For the two
upstream releases and PRO perturbations, follow
[Upstream LIBERO and LIBERO-PRO](#upstream-libero-and-libero-pro).

LIBERO-PRO needs Robosuite 1.4.0 with the EGL changes, the matching
LIBERO-PRO Python package and task assets, PyTorch for initial states
and PyRoKi for inverse kinematics. The examples use Python 3.12 and a
working EGL device. Installation needs network access unless you have
local sources and a populated package cache. Use trusted benchmark
sources because the loader deserializes the initial state files.

```bash
uv venv --python 3.12 .venv-libero
py=.venv-libero/bin/python
src=$(mktemp -d)
git clone https://github.com/uynitsuj/LIBERO-PRO.git "$src"
git -C "$src" checkout --detach 5368540790fde9a18584d64105ec5ac16d8926bd
uv pip install --python "$py" -e '.[dev]' "$src" \
    -r requirements/libero.txt --overrides requirements/libero-overrides.txt
"$py" scripts/prepare_libero.py "$src"
uv pip check --python "$py"
```

The [preparation script](../scripts/prepare_libero.py) copies the assets,
BDDL tasks, initial states and license to `data/libero/`. It also installs
the Panda URDF and meshes under `data/robots/panda_description/`.
For offline preparation pass `--panda /path/to/panda_description`
from [example-robot-data v4.0.9](https://github.com/Gepetto/example-robot-data/tree/d0d9098d752014aec3725b07766962acf06c5418/robots/panda_description).
Otherwise `robot_descriptions` obtains them during setup.

Some LIBERO classes look up meshes relative to the installed package.
The script adds a relative `libero/assets` link inside the environment
to the local data. It preserves existing files and stops on conflicting
content. You can remove the temporary source checkout after preparation.
Repeat the preparation step after recreating an environment. The
[adapter](../integrations/libero/__init__.py) builds a temporary
`config.yaml` before importing LIBERO. To use an explicit configuration,
set `LIBERO_CONFIG_PATH` to a directory with an existing `config.yaml`.
The installed package still needs its asset link.

Check all three environments and control tools without an LLM call.

```bash
MUJOCO_GL=egl .venv-libero/bin/python - <<'PY'
from benchmark.tasks import get_task
from benchmark.tool_registry import build_tool_registry

for name in ("libero_object_0", "libero_object_1", "libero_spatial_0"):
    task = get_task(name)
    env = task.env_factory(seed=0, max_steps=task.max_steps)
    try:
        _, info = env.reset(seed=0)
        tools = build_tool_registry(env, enable_perception=False)
        poses = tools.as_callables()["get_all_object_poses"]()
        assert info["task_prompt"] and poses and len(env.handle.init_states)
        print(name, info["task_prompt"], len(poses))
    finally:
        env.close()
PY
```

For a live evaluation see the [training commands](../README.md#running-it).
The shared loop receives tasks and tools from [benchmark/](../benchmark/).
Legacy YAML batch entry points under `envs/` require their own environment
configs and services. They are separate from the registered benchmark tasks.

## Upstream LIBERO and LIBERO-PRO

The two upstream projects both install as `libero.libero`. Give each one
its own Python 3.12 environment, using the same Robosuite 1.4.0 fork and
Panda meshes described above. This example installs both versions. The
temporary clones need an empty package marker for their setuptools
package discovery. Keep the source repositories unchanged by creating
this file only in each temporary clone.

```bash
set -e
for variant in base pro; do
    if [ "$variant" = base ]; then
        repo=https://github.com/Lifelong-Robot-Learning/LIBERO.git
        rev=8f1084e3132a39270c3a13ebe37270a43ece2a01
    else
        repo=https://github.com/Zxy-MLlab/LIBERO-PRO.git
        rev=eafdb809426b13153aa1e4c42d6601844217dfec
    fi
    src=$(mktemp -d)
    git clone "$repo" "$src"
    git -C "$src" checkout --detach "$rev"
    touch "$src/libero/__init__.py"
    uv venv --python 3.12 ".venv-libero-$variant"
    py=".venv-libero-$variant/bin/python"
    uv pip install --python "$py" -e '.[dev]' "$src" \
        -r requirements/libero.txt --overrides requirements/libero-overrides.txt
    "$py" scripts/prepare_libero.py "$src" --variant "$variant"
    uv pip check --python "$py"
done
.venv-libero-pro/bin/python scripts/fetch_libero_pro.py
```

The preparation script copies the resources to `data/libero-base/` and
`data/libero-pro/`. The adapter selects them using the relative asset
link inside each environment. Leave `LIBERO_CONFIG_PATH` unset for this
automatic selection. The [PRO download script](../scripts/fetch_libero_pro.py)
adds the task definitions and initial states for the three perturbations
below from the [LIBERO-Pro dataset](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602)
(CC BY 4.0). It verifies each file's SHA-256 and preserves the original
states in `data/libero-pro/source/init_files/`. The script re-encodes the
same NumPy arrays using pickle protocol 2 for the PyTorch weights-only
loader used by the benchmark.
For a local control check, run the previous Python example with the
corresponding interpreter and task names.

| Environment | Example task set |
| --- | --- |
| `.venv-libero-base` | `libero_object_0`, `libero_object_1`, `libero_spatial_0` |
| `.venv-libero-pro` | `libero_object_swap_0`, `libero_object_task_0`, `libero_spatial_swap_0` |

With a live model configured, run a frozen pass in each environment.
The shared tools read object poses directly from the simulator. The
benchmark checks the goal predicate after policy execution.

```bash
MUJOCO_GL=egl JAX_PLATFORMS=cpu .venv-libero-base/bin/python scripts/run_training.py \
    --run-name libero_base_eval --tasks libero_object_0 libero_object_1 libero_spatial_0 \
    --num-rounds 0 --val-seeds-per-task 1 --val-seed-offset 500025 --no-enable-perception
MUJOCO_GL=egl JAX_PLATFORMS=cpu .venv-libero-pro/bin/python scripts/run_training.py \
    --run-name libero_pro_eval --tasks libero_object_swap_0 libero_object_task_0 libero_spatial_swap_0 \
    --num-rounds 0 --val-seeds-per-task 1 --val-seed-offset 500025 --no-enable-perception
```

Each reset selects a published initial state by zero-based
`seed % len(init_states)` and returns its `init_state_index`. A large seed
offset alone does not ensure distinct scenes. For a 50-state task, seeds
0 and 500000 both select state 0. The examples start at state 25 and
advance the seed across tasks. When combining training and evaluation,
check the indices used for each task to avoid overlap.

With `--no-enable-perception` and video disabled, registered tasks skip
per-step RGB and depth observations. Use `--record-video` to capture
frames. For scenes with repeated objects, pass an exact key from
`get_all_object_poses()` to `get_object_pose()` or `sample_grasp_pose()`.
The first instance keeps the short name (e.g. `akita_black_bowl`).
Subsequent instances keep their original numbers (`akita_black_bowl_2`).
