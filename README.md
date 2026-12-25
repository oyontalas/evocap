# SelfCAP: a self-improving Code-as-Policy system

The `selfcap` branch of EvoCAP builds on the CaP-X robotics environments
and benchmark. Its multi-agent loop adapts **EvolveR**'s approach to
learning from previous attempts. See [third-party notices](THIRD_PARTY.md)
for upstream versions, licenses and local resource mappings.

- SelfCAP [adapts the gym and benchmark](#whats-copied-from-cap-x-and-whats-different) from CaP-X.
  `benchmark` keeps only *what task needs to be done* -- cap-x's tier
  axis (privileged / high-level-visual / reduced / exampleless / skill-library
  / multi-turn / hillclimb-ensemble) is dropped.
- cap-x's agent framework (code-generation loop, visual/control APIs) is
  copied directly as the starting point; three new agents implement the
  self-improvement loop on top of it: **Executor**, **Summarizer**,
  **Orchestrator**.
- The experience-accumulation/reflection/elevation methodology is adapted
  from **EvolveR**'s experience lifecycle (rollout -> distill -> store ->
  retrieve), reimplemented against a lightweight local store instead of
  EvolveR's Milvus vector DB.
- The basic experiment targets 3 `robosuite`/Franka tasks (`cube_lift`,
  `cube_stack`, `cube_restack`) via the **privileged**, ground-truth-state
  control API -- no perception servers, CPU-only, and a deterministic
  **mock LLM** by default so it runs fully offline.

## Architecture

```
ExecutorAgent            SummarizerAgent
(generate code)          (debug_fix / abstract_skill / distill_experience)
      |                          ^      |                    |
      v                          |      v                    v
 selfcap.envs (cap-x gym)  <-- code --  SkillLibrary   ExperienceManager
      |                                  (promoted           (principles +
      v                                   functions)          trajectories,
 selfcap.integrations                                         TF-IDF
 (privileged control API,                                     retrieval)
  local IK against MuJoCo)
      ^
      |
SelfCapOrchestrator ties all of the above into one loop (selfcap/agents/orchestrator.py)
```

For each `(iteration, task)`:

1. Retrieve the promoted **skills** (`selfcap/skills/library.py`) and
   **experience principles** (`selfcap/experience/manager.py`) relevant to
   the task.
2. `ExecutorAgent.generate_code` writes code using the task prompt + API
   docs + that retrieved context (`selfcap/agents/executor.py`).
3. Run the code against the copied cap-x gym env
   (`selfcap.envs.tasks.base.CodeExecutionEnvBase`).
4. On failure, `SummarizerAgent.debug_fix` proposes a correction and the
   trial is retried (bounded number of attempts) against a freshly-reset
   env with the same seed (`selfcap/agents/summarizer.py`).
5. `SummarizerAgent.distill_experience` turns the resolved trajectory into
   a guiding/cautionary principle, deduplicated-by-merge against existing
   principles (EvolveR-style reflection).
6. On success, `SummarizerAgent.abstract_skill` checks whether the code is
   worth promoting into the shared, evolving skill library.

All of this is orchestrated by `SelfCapOrchestrator`
(`selfcap/agents/orchestrator.py`); see `scripts/run_basic_experiment.py` for
the runnable entry point.

## What's copied from cap-x, and what's different

The following modules in `selfcap/` derive from CaP-X.

- `envs/` -- the gym (`base.py`, `tasks/base.py` `CodeExecutionEnvBase`,
  `trial.py`, `launch.py`, `runner.py`, `simulators/`, `configs/`,
  `adapters/`, `scripts/`).
- `integrations/` -- perception/control APIs (Franka privileged +
  non-privileged, R1Pro, motion utilities).
- `llm/client.py` -- the OpenAI-compatible model-query client (ensembles,
  providers, etc.), used as-is when running with a real model.
- `skills/` -- the evolving skill-library extraction/promotion mechanism.
- `utils/` -- shared helpers (code extraction, logging, video, camera/depth
  utilities, etc.).

SelfCAP adds these modules under `selfcap/`.

- `benchmark/tasks.py` -- task-goal-only registry (see above); no tiers.
- `agents/{base,executor,summarizer,orchestrator}.py` -- the three new
  agents.
- `experience/{manager,embeddings,prompts}.py` -- the EvolveR-inspired
  experience lifecycle (see below).
- `llm/mock.py` + `llm/router.py` -- the offline mock LLM and the
  mock/real dispatcher, so the whole loop runs with no network access.

Deliberately **substituted**, and why (both documented in-line at the point
of substitution):

- **Local IK instead of remote PyRoKi** (`integrations/motion/local_ik.py`).
  cap-x's privileged control API solves IK by calling a separate PyRoKi HTTP
  server (JAX-based nonlinear least squares). That requires standing up a
  second process and a `jax`/`jaxls`/`robot_descriptions` dependency chain.
  This project instead solves IK in-process with a damped-least-squares
  (Levenberg-Marquardt) Jacobian solver against the same MuJoCo model the
  env already has loaded, using MuJoCo's own `get_body_jacp`/`get_body_jacr`
  bindings. Same call signature, so `control_privileged.py` only differs by
  which solver factory it calls. Set `SELFCAP_USE_REMOTE_PYROKI=1` to use
  cap-x's original remote-server path instead (requires launching
  `selfcap.serving.launch_pyroki_server` separately, with `jax` installed).
- **TCP offset recalibrated for the local solver's end-effector body.**
  cap-x's `FrankaControlPrivilegedApi._TCP_OFFSET = [0, 0, -0.107]` was
  calibrated for whatever end-effector link cap-x's remote PyRoKi solver
  targets. Our local IK solves directly for the `gripper0_right_eef` MuJoCo
  body, which (per this project's vendored MuJoCo model) sits only ~1.14cm
  from the fingertip midpoint, not ~10.7cm. Reusing cap-x's constant
  unmodified made every grasp close ~9.6cm above the target object (100%
  silent failure -- confirmed even with cap-x's own verified `oracle_code`).
  Recalibrated to `-0.0114` by directly measuring the offset between
  `gripper0_right_eef` and the `gripper0_right_finger_jointN_tip` bodies at
  a neutral pose. **Only `FrankaControlPrivilegedApi` was recalibrated** --
  the many other, unrunnable-in-this-lean-setup API classes
  (`nut_assembly_privileged.py`, `two_arm_lift_privileged.py`,
  `handover_privileged.py`, etc.) still carry cap-x's original `-0.107` and
  would need the same recalibration before use with local IK.
- **Larger `move_to_joints_blocking` step budget for privileged control**
  (`control_privileged.py._solve_and_move`, 250 steps instead of the shared
  low-level default of 100). cap-x's remote solver warm-starts from a
  smooth nonlinear least-squares trajectory that stays close to the
  previous joint configuration; our simpler per-call DLS solve can land on
  a different periodic branch of a revolute joint for large pose changes
  (e.g. pick -> place), needing a bigger single joint swing than the
  default budget reliably tracks.
- Lazy-loaded `open3d` (only needed for one oriented-bounding-box helper,
  not the core control loop) and defensive `try/except` around every API
  import that needs `jax`/`torch` (`integrations/__init__.py`), so the
  package imports cleanly without those installed.
- `pyproject.toml` pins `mujoco==3.5.0` to match the `robosuite`
  fork's `mj_fullM` call signature (newer `mujoco` changed that API).

## The EvolveR-inspired experience lifecycle

```
   rollout -> store trajectory -> reflect (distill principle) -> local store
      ^                                                              |
      +---------- retrieve principles for next rollout <-------------+
```

`selfcap/experience/manager.py` reproduces EvolveR's lifecycle
(`Trajectory`/`Principle` records, Laplace-smoothed `(success+1)/(usage+2)`
metric scores, retrieval-before-generation, distill-after-rollout,
dedup-by-merging semantically-similar principles) against:

- a local **JSON file** instead of EvolveR's Milvus server, and
- **TF-IDF + cosine similarity** (`experience/embeddings.py`, scikit-learn)
  instead of a hosted embedding model, for retrieval and dedup.

Both are drop-in-replaceable behind small interfaces
(`ExperienceManager`/`TextIndex`) if you want to point this at a real vector
DB and embedding model later.

Differences from EvolveR, and why: EvolveR's agent is a text/search ReAct
loop; SelfCAP generates and runs *code* against a robot-manipulation
environment. Principles are still natural-language guidance (so they
generalize across tasks/APIs), but trajectories additionally carry the
generated code, reward, and stderr, which `SummarizerAgent.distill_experience`
uses.

## Running the basic experiment

Run the commands from the root of the `selfcap` checkout. Use Python 3.10
and a system with MuJoCo EGL support. Install Git and uv before creating a
new environment. If you already have a dedicated `.venv`, skip `uv venv`.

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -e . 'robosuite @ git+https://github.com/uynitsuj/robosuite.git@97292732ed909ac3ae116579fb768607034a4dbd'
```

The cube tasks use this Robosuite fork for their object dimensions and
rewards. After installation the default mock runs offline, without API
credentials. It uses [the local model router](selfcap/llm/router.py).

The training and ablation scripts clear their output directories by
default. To keep earlier results, pass a new `--output-dir` for each run.
The ablation and plotting examples below assume the default directories.

```bash
# Smoke test with a separate output directory
python scripts/run_basic_experiment.py --model mock --tasks cube_lift --iterations 1 --output-dir "runs/smoke-$(date +%s)"

# Full experiment with all three tasks and 20 iterations
python scripts/run_basic_experiment.py
```

### Interpreting the output

A representative 20-iteration run (`runs/basic_experiment/report.json`, with
reproducible `seed`s -- see "Known limitations" for two env-adapter bugs
this project found and fixed that affect these numbers):

```
task          it00 it01 it02 it03 it04 it05 it06 it07 it08 it09 it10 it11 it12 it13 it14 it15 it16 it17 it18 it19
cube_lift     1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st
cube_restack  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  1st  dbg  1st  1st  1st  1st  1st  1st
cube_stack    dbg  1st  1st  1st  1st  dbg  1st  1st  1st  1st  dbg  1st  1st  1st  1st  1st  1st  1st  1st  1st

cube_lift:     20/20 succeeded overall; 20/20 on the first attempt
               (first-half first-attempt rate=1.00, second-half=1.00)
cube_stack:    20/20 succeeded overall; 17/20 on the first attempt
               (first-half first-attempt rate=0.80, second-half=0.90)
cube_restack:  20/20 succeeded overall; 19/20 on the first attempt
               (first-half first-attempt rate=1.00, second-half=0.90)
```

`1st` = the `ExecutorAgent`'s first generation succeeded outright; `dbg` =
it took >=1 `SummarizerAgent.debug_fix` round; `FAIL` = still failing after
`max_debug_attempts` rounds. **Final success saturates near 100% quickly and
is a poor measure of self-improvement by itself** -- `debug_fix` reliably
corrects the mock's injected bugs. The **first-attempt success rate is the
meaningful trend**: it's the one actually shaped by the accumulated
`pick_and_lift`/`stack_on_top`/`restack` skills and the distilled experience
principles retrieved before generation (`MockLLM._select_template` lowers
its injected-bug probability as retrieved skill/experience text grows --
see `llm/mock.py` for exactly how). All three tasks now reach 20/20 *final*
success once the two env-adapter bugs below were fixed; the clearest
first-attempt-rate ramp-up within a single run is `cube_stack`'s 0 -> 0.8 in
its first 4 iterations -- see
`runs/basic_experiment/self_improvement_curve.png`. `cube_lift`/
`cube_restack` are already near-ceiling from iteration 0 in this run, which
mostly says the mock's bug-injection rarely lands on them by chance here --
see the [held-out comparison](#beforeafter-self-improvement-ablation) below.

`scripts/run_basic_experiment.py` also prints the final `SkillLibrary`
summary (`pick_and_lift`, `stack_on_top`, and `restack` all get promoted
after recurring across iterations) and `ExperienceManager` summary.

### Before/after self-improvement ablation

```bash
python scripts/run_basic_experiment.py              # produces the trained skills.json/experience.json first
python scripts/run_self_improvement_ablation.py      # then compares cold vs. warm start on held-out seeds
python scripts/plot_results.py                       # (re)generates both PNGs below from the two reports
```

This is a cleaner "before vs. after self-improvement" comparison than the
single-run curve above: it runs two orchestrators over the *same* held-out,
never-trained-on seeds (`seed_offset=100`, disjoint from training's `0..19`)
-- one cold-started with an empty `SkillLibrary`/`ExperienceManager`
("before"), one warm-started from a *copy* of the artifacts the training
run already produced ("after") -- and compares first-attempt success rates.
This isolates whether accumulated skills/experience actually *transfer* to
new episodes, as opposed to within-run learning. Results land in
`runs/ablation/comparison.json` and `runs/ablation/ablation_comparison.png`.
In one historical mock run, both starts reached the ceiling on `cube_lift`
and `cube_stack`. On `cube_restack` the cold start improved over several
held-out iterations, while the warm start succeeded from the first one.
These numbers describe the mock and its injected errors.

### Recording demo videos

```bash
python scripts/record_demo_video.py    # writes mp4s to runs/basic_experiment/videos/
```

Rebuilds a render-enabled env (offscreen MuJoCo `agentview` camera) and
re-executes: (1) a deterministic before/after pair illustrating
`SummarizerAgent.debug_fix` on a fixed cube placement (an injected typo bug
that crashes right after grasping, then the corrected code), and (2) an
actual generated-code success pulled from `report.json` for each of
`cube_lift`/`cube_stack`/`cube_restack`. See the script's docstring for why
these are *re-executed* rather than recorded inline during the main run
(video capture needs a camera the privileged-API loop otherwise doesn't pay
for). Thanks to the determinism fix below, replaying `report.json`'s
`(task_name, iteration)` trials reproduces the same cube placement the
original run saw, so the recorded clips correspond exactly to their
filename's seed/iteration -- no seed-searching needed.

### Running with a real LLM

```bash
export SELFCAP_MODEL=gpt-4o                      # or any OpenAI-compatible model name
# Set SELFCAP_API_KEY through your environment or secret manager.
export SELFCAP_SERVER_URL=https://api.openai.com/v1/chat/completions   # default; override for other providers
python scripts/run_basic_experiment.py --model "$SELFCAP_MODEL"
```

`AgentModelConfig` (`agents/base.py`) reads these same env vars, or pass
`model=` directly when constructing `SelfCapOrchestrator`/`ExecutorAgent`/
`SummarizerAgent` yourself. With a real model, `llm/mock.py` is never
invoked -- `llm/router.py` forwards straight to the copied
`llm/client.query_model`.

For the Volcengine Ark launcher, set `ARK_API_KEY` in the environment and
run `bash run-llm-server.sh`. The launcher uses the Ark endpoint and
accepts the model name and iteration count as optional arguments.

## Known limitations

- **(Fixed)** `robosuite`'s `ObjectPositionSampler` (`placement_initializer`)
  owns its own `np.random.default_rng()` instance, created once at task
  construction time from OS entropy -- it does **not** respond to
  `np.random.seed()`, and just keeps advancing across repeated `reset()`
  calls on the same env instance. This meant `env.reset(seed=X)` had *no*
  real effect on initial object placement: the same nominal `seed` could
  land on a different placement depending on how many prior resets had
  happened in the process (this is how the original video-replay pass
  surfaced it -- replaying a historically-failing seed sometimes succeeded).
  `envs/simulators/robosuite_cube_lift.py`, `robosuite_cubes.py`, and
  `robosuite_cubes_restack.py` now explicitly reseed
  `robosuite_env.placement_initializer.rng` inside `reset()`, so `seed` is
  genuinely reproducible across fresh env instances and repeated resets.
- **(Fixed)** `get_object_pose`/`sample_grasp_pose` (in
  `FrankaControlPrivilegedApi`) were reading stale cube coordinates.
  `robosuite_obs["cubeA_pos"/"cubeB_pos"]` are robosuite `Observable`
  values, cached and only refreshed on `robosuite_env.step()` calls -- but
  each of these envs' `reset()` settles the just-spawned cubes onto the
  table/onto each other via 50 direct `sim.step()` calls, which never
  triggers that cache to refresh. So the grasp/placement APIs kept reading
  each cube's *as-sampled, pre-settle* position. For cubes placed alone on
  the table (`cube_stack`) the sampled-vs-settled gap is only a few
  millimeters -- within most grasps' tolerance, so it silently caused only
  occasional failures and was mistaken for a physical-fidelity limit of the
  simplified local-IK control. For `cube_restack`'s *pre-stacked* initial
  placement, the gap is 2-4cm -- enough that virtually every grasp of the
  top cube closed on thin air. Fixed by having `_cube_pose_dict` in both
  `robosuite_cubes.py` and `robosuite_cubes_restack.py` read
  `sim.data.xpos`/`xquat` for the cube bodies directly, bypassing the
  observable cache entirely. After this fix, `cube_stack`'s reliability
  across a 20-iteration run went from 6/20 final successes to 20/20, and
  `cube_restack`'s oracle-code success rate across 10 seeds went from
  0/10 to 10/10.
- The optional CaP-X launchers and batch scripts need user-supplied YAML
  configurations. Set `CONFIG_PATH` to a compatible YAML file for the launcher
  examples. The basic experiment uses the Python task registry directly.
- Only `cube_lift`, `cube_stack`, and `cube_restack` (all via
  `FrankaControlPrivilegedApi`) are wired up to run end-to-end in this lean
  setup. `benchmark/tasks.py` lists cap-x's full task suite with
  `runnable=False` + a `notes` field explaining what's missing for each
  (mostly: `jax`/PyRoKi for other privileged APIs, LIBERO-PRO assets,
  BEHAVIOR-1K/OmniGibson assets, or physical hardware).
- The local IK solver has no joint-limit projection or multi-start restart,
  and (as noted above) the TCP offset recalibration was only done for
  `FrankaControlPrivilegedApi`. Extending local IK to the other task
  families needs the same per-API recalibration + validation against that
  API's own `oracle_code` first.
- `SummarizerAgent.abstract_skill`'s non-mock (real-LLM) path is exercised
  far less than the mock path in this basic experiment; it's implemented
  and reads sanely on inspection but hasn't been run against a real model
  end-to-end.

## Project layout

```
selfcap/
  pyproject.toml
  README.md
  scripts/run_basic_experiment.py     # basic-experiment entry point
  runs/                                # experiment output (report.json, skills.json, experience.json)
  data/, logs/, checkpoints/           # local resources, see THIRD_PARTY.md
  selfcap/
    agents/          # ExecutorAgent, SummarizerAgent, SelfCapOrchestrator (new)
    experience/       # EvolveR-inspired ExperienceManager, TextIndex, prompts (new)
    llm/
      client.py        # copied from cap-x
      mock.py, router.py  # new
    benchmark/
      tasks.py, env_factory.py   # new (task-goal registry + env wiring)
    envs/             # copied from cap-x (gym)
    integrations/     # copied from cap-x (perception/control APIs)
      motion/local_ik.py           # new (replaces remote PyRoKi)
    skills/           # copied from cap-x (skill library)
    utils/            # copied from cap-x
```
