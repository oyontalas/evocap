# EvoCAP

**EvoCAP** is a self-evolving Code-as-Policy (CaP) system for robot manipulation
-- or, more precisely, what we call **Skill-as-Policy**: the unit the LLM and
the Python interpreter share isn't arbitrary generated code, but a **skill**
-- a small, named Python **class** (constructor-injected with the atomic
tools / lower-level skills it depends on, `__call__` for its logic) with a
mandatory purpose/usage/examples docstring header, persisted as its own
importable Python **package** (`<skill_name>/__init__.py`) that generated
code can `import` directly. That header is simultaneously the prompt text an
LLM reads and the module's own docstring, so skills are compatible with both
an LLM's understanding and a Python interpreter's execution by construction,
not by convention.

An LLM (the **Executor**) generates high-level plans as executable Python code
on the fly, calling atomic tools and previously-distilled skills by name; a
self-evolving **Evolver** distills reusable low-level skills from successful
trials into a hierarchical, governed **skill library**. That same library
also carries natural-language principles (guiding and cautionary) distilled
from both successes and failures, as `TEXT`-kind skill records alongside the
`CODE`-kind ones -- "skill" is deliberately an abstract concept covering
both. The library is fed back into every future planning call, closing a
self-improvement loop -- validated end-to-end on a suite of Robosuite/Franka
manipulation tasks, including a new, harder **3-cube ordered tower** task
designed specifically to require skill composition.

This is a sibling project to `secap`/`selfcap` in this workspace (built from
scratch under a new name, not a fork), reusing `cap-x`'s Robosuite
environments/control stack where sensible but with a fully interface-based,
modular architecture and a different agent split (Executor / Evolver, with the
Evolver additionally responsible for real-time distillation, robustness
verification, and skill-library governance). See `REPORT.md` for experimental
results.

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │                LLMClient (interface)         │
                    │   RealLLMClient (ARK/glm-5.2)  |  MockLLMClient│
                    └───────────────┬───────────────┬─────────────┘
                                    │               │
                     ┌──────────────▼───┐   ┌───────▼──────────┐
                     │   ExecutorAgent   │   │      Evolver       │
                     │ generate_code /   │   │ propose/govern/    │
                     │ debug_fix         │   │ verify skills       │
                     └────────┬──────────┘   └─────────┬──────────┘
                              │                          │
                    ┌─────────▼──────────────────────────▼─────────┐
                    │      SelfImprovementLoop (orchestrator)        │
                    └───┬─────────────┬─────────────┬───────────┬──┘
                        │             │             │           │
                 ┌──────▼───┐ ┌───────▼──────┐ ┌────▼──────────────┐ ┌───▼────────────┐
                 │ ToolRegistry│ │ InProcessSandbox│ │SkillLibrary        │ │TrajectoryStore  │
                 │ (atomic API)│ │(exec + logging) │ │(CODE + TEXT skills,│ │(raw trial log,  │
                 └──────┬───┘ └──────────────┘ │ hierarchical)      │ │ offline analysis)│
                        │                       └────────────────────┘ └─────────────────┘
                 ┌──────▼───────────────┐
                 │ FrankaControlPrivilegedApi│
                 │ (get_object_pose, goto_pose,│
                 │  sample_grasp_pose, ...)   │
                 └──────┬───────────────┘
                        │
                 ┌──────▼───────────────┐
                 │ Robosuite/MuJoCo envs  │
                 │ cube_lift / cube_stack /│
                 │ cube_restack / cube_tower│
                 └────────────────────────┘
```

Every subsystem is defined behind an ABC/Protocol in `evocap/core/interfaces.py`
(`LLMClient`, `ToolInterface`, `SkillLibraryInterface`, `SandboxInterface`,
`TrajectoryStoreInterface`, `ExecutorInterface`, `EvolverInterface`), so any
implementation is swappable without touching callers -- e.g. `EVOCAP_MODEL=mock`
switches the entire system to a deterministic offline LLM with zero code
changes anywhere else.

### Package map

| Package | Responsibility |
|---|---|
| `evocap.core` | Dependency-free shared types (`ToolSpec`, `TaskSpec`, `Trajectory`, `SkillRecord`, `SkillKind`, `SkillDoc`, ...) + interfaces. Depends on nothing of EvoCAP's own -- and, notably, never on a simulator/platform. |
| `evocap.llm` | `RealLLMClient` (ARK/OpenAI-compatible), `MockLLMClient` (deterministic offline), `LLMRouter` dispatching between them. |
| `evocap.prompts` | Every prompt template/builder/parser used by `executor`/`evolver`/`experience`, in one place. |
| `evocap.sandbox` | `InProcessSandbox`: isolated stdout/stderr capture, `SIGALRM` timeout, structured `log(tag, **fields)` event capture, transparent per-skill I/O logging toggle. |
| `evocap.skills` | Hierarchical `SkillLibrary`: AST-based class extraction (`extract_skill_class`) + dependency graph (`SkillGraph`) + hierarchy levels, per-skill *package-directory* persistence, TF-IDF similarity (`TextIndex`) for dedup. Handles both `CODE`-kind skills (constructor-injected classes) and `TEXT`-kind skills (pure natural-language principles) through one store. Only defines the data structure -- the actual skill *packages* live in the repo-level `evocap/skills/` directory (see below), not inside this Python package. |
| `evocap.experience` | `TrajectoryStore` (raw trial history, for offline batch analysis) + `TrajectoryAnalyzer` (offline batch clustering -> LLM hypotheses). Real-time principle distillation/retrieval lives on `SkillLibrary` instead (see above). |
| `evocap.executor` | `ExecutorAgent`: turns (task prompt, skill docs, retrieved principles) into code; `debug_fix` on sandbox exceptions. |
| `evocap.evolver` | `Evolver`: propose-skill / governance (create vs. modify vs. reject, with a strict LLM rubric) / robustness verification (repeated real trials before promotion). Proposes classes, not bare functions. |
| `evocap.agents` | `SelfImprovementLoop`: the runtime tying every subsystem together into the per-trial and per-round loop. Task/platform-agnostic: takes a `task_lookup` callable and a `tool_registry_factory` callable from its caller rather than importing a concrete task registry or tool package itself. |

Everything above (`evocap.*`) is task- and simulator-agnostic core: it never
imports Robosuite, MuJoCo, a concrete task registry, or any perception-model
package. Everything that *does* depend on a specific simulator/platform or on
heavy model runtimes lives **outside** the `evocap.evocap` package, as
separate sibling top-level packages at the repo root -- not nested under an
`evocap.` prefix, since the repository root is already named `evocap` -- so
the core stays swappable to a different platform without touching it:

| Top-level package/dir | Responsibility |
|---|---|
| `benchmark` | `TaskSpec` registry (`benchmark.tasks`) for the Robosuite cube tasks plus a second platform, LIBERO-PRO (`libero_object_0`/`libero_object_1`/`libero_spatial_0`); each carries a `platform` (sim/real backend, e.g. `"robosuite"`/`"libero"`) and `skill_group` (defaults to the task name; the 4 cube tasks share `"cube_manipulation"`, the 3 LIBERO tasks share `"tabletop_pick_place"`) used to key its skill library. Also hand-authored preset skills (`benchmark.presets`/`benchmark.presets_libero`), the per-platform `ToolRegistry` factories (`benchmark.tool_registry`) that `SelfImprovementLoop` is wired up with, and offline-mock fixtures (`benchmark.mock_fixtures`) -- everything task/platform-specific that entry-point scripts need but core `evocap` must not import. |
| `tools` | Concrete `ToolRegistry` builders. `tools.base` (generic `ToolRegistry`/`RegisteredTool`), `tools.perception_services` (platform-agnostic HTTP clients wrapped as tools: `segment_object`, `estimate_depth`, `caption_image`, `caption_video`), `tools.robosuite.privileged`/`.camera` (Robosuite/MuJoCo-specific control + camera tools), `tools.libero.privileged` (LIBERO-PRO privileged control tools). Core `evocap` code depends only on `tools.base.ToolRegistry`'s interface; entry-point scripts wire concrete registries together. |
| `envs` | Robosuite/Franka *and* LIBERO-PRO/Franka simulator environments (reused/extended from `cap-x`/`selfcap`), including the new `robosuite_cubes_tower.py`. Robosuite and LIBERO need mutually incompatible robosuite forks in one venv -- see "A second platform: LIBERO-PRO" below -- so `envs/simulators/__init__.py` (and every `env_factory` closure in `benchmark.tasks`) imports each platform's env class lazily/defensively rather than unconditionally at module top. |
| `integrations` | Privileged (ground-truth) control APIs for both platforms (reused from `cap-x`/`selfcap`, Robosuite's extended to 3-cube support) plus `integrations.vision`: thin HTTP clients (`sam3`, `depth_anything3`, `captioning`) for the real perception services below. |
| `utils` | Misc helpers (camera/video/depth utilities, execution logging, ...) reused internally by `envs`/`integrations`, inherited wholesale from `cap-x`/`selfcap`. |
| `evocap/serving` | Standalone, dependency-isolated FastAPI launchers for the perception services (`launch_sam3_server.py`, `launch_da3_server.py`, `launch_caption_server.py`) -- see "Perception services" below. |
| `evocap/skills` | The persistent, on-disk skill library (package-per-skill directories) -- see next section. |

`tools`, `envs`, `integrations`, and `utils` are each installed as their own
top-level Python package (see `pyproject.toml`'s
`[tool.setuptools.packages.find]`), importable as e.g. `from tools.robosuite
import camera`, `from envs.base import BaseEnv` -- never `from evocap.tools`
or `from evocap.envs`.

### The `evocap/skills/` skill library (repo-level, persistent)

Skills are **not** stored inside the `evocap` Python package, scoped to one
`runs/<name>/` directory, or (by default) scoped to one task name. They
live at the repository root, one flat directory per `(platform,
skill_group)` combination -- and `skill_group` is a *task category*, not
necessarily a single task: `benchmark.tasks`' four cube-manipulation
`TaskSpec`s (`cube_lift`/`cube_stack`/`cube_restack`/`cube_tower`) all set
`skill_group="cube_manipulation"`, so they read from and write to *one
shared* library, not four isolated ones. Each `skill_group` directory holds
one **package subdirectory** per skill:

```
evocap/skills/<platform>/<skill_group>/
    <skill_name>/
        __init__.py        # module docstring = purpose/usage/examples (the
                            # LLM-facing prompt text) + class definition +
                            # trailing `SKILL_CLASS = <ClassName>`
    _hierarchy.json         # dependency levels + status + provenance -- for the
                             # Evolver only, never shown to the Executor
```

Every skill is a Python **class**, always following the same interface:

```python
class StackOn:
    """<purpose/usage/examples docstring>"""

    def __init__(self, get_object_pose, goto_pose, open_gripper, close_gripper):
        # constructor injection: every param name is either a real atomic
        # tool's name or another already-registered skill's class name.
        self.get_object_pose = get_object_pose
        ...

    def __call__(self, top: str, base: str) -> bool:
        ...  # the skill's logic, using only self.<dependency>(...) calls

SKILL_CLASS = StackOn
```

`SkillLibrary.inject_into_namespace(namespace, atomic_tools=tools.as_callables())`
loads each skill's `__init__.py` as a real module (`exec` into a fresh
`types.ModuleType`, registered in `sys.modules` so intra-package imports
work) and binds the **class itself** -- never a pre-built instance -- into
the sandbox namespace, keyed by its PascalCase `class_name` (e.g.
`namespace["StackOn"] = StackOn`, not `namespace["stack_on"] = <instance>`).
Generated code is responsible for constructing an instance itself via
constructor injection, exactly as every skill's own `usage` doc describes,
then calling it -- **except** any constructor parameter whose name matches a
real atomic tool, which is auto-filled for free (patched onto `__init__` at
load time, see `_wrap_init_with_tool_defaults`): `StackOn`'s 4 dependencies
above are *all* atomic tools, so it's actually zero-argument-constructible,
`skill = StackOn(); skill("green", "blue")`. Only a dependency on *another
skill* (e.g. `LocalizeObject3D(localize_object_point_cloud=...)`) still
requires the LLM to construct-and-pass an instance itself -- and this is the
*only* kind of dependency `SkillLibrary.get_skill_docs()`'s "Depends on" line
ever lists, precisely so the raw, platform-specific tool interface never
needs to be known/named by the LLM at all, keeping the skill abstraction the
sole thing generated code ever has to reason about (and keeping code
platform-agnostic in the process):

```python
# StackOn's dependencies are all atomic tools -> zero-argument construction.
skill = StackOn()
skill("green", "blue")

# LocalizeObject3D's one dependency is another *skill* -> construct-and-pass.
point_cloud_skill = LocalizeObjectPointCloud()  # also all-atomic-tool, zero-arg
localizer = LocalizeObject3D(localize_object_point_cloud=point_cloud_skill)
pos = localizer("red cube")
```

This is deliberate, not an oversight: it's what lets generated code actually
*operate on classes* -- hold an instance across multiple calls, pass one
skill's instance into another skill's constructor to compose them, reuse an
instance across several object names in a loop, etc. -- instead of only ever
invoking an opaque pre-made callable, while never forcing the LLM to learn or
repeat a raw tool's name just to wire up a skill that merely wraps it.
Binding by `class_name` rather than the skill's snake_case `name` also
sidesteps a namespace collision: an L1 client skill's `name` is often
identical to the atomic tool it wraps (e.g. both `mask_to_world_points`), so
binding under `name` would silently shadow the raw tool function
`tools.bind_into_namespace` already bound; every atomic tool therefore stays
directly callable, unshadowed, alongside every skill class (though generated
code should never need to call one directly -- every atomic tool already has
a same-named, zero-argument L1 skill wrapper). A constructor parameter that
can't actually be resolved when generated code tries to build a skill just
raises a normal `NameError`/`KeyError` inside the sandbox -- the same kind of
bug `ExecutorAgent.debug_fix` already retries against, not a separate
injection-time failure mode.

This is deliberate, not incidental:

- **A real, importable Python package** -- `evocap/skills/<platform>/<group>/<name>/`
  is a normal package directory; generated code (or a human) can
  `import <name>` directly, not just have it `exec`'d into a namespace by the
  library.
- **Persistent across runs** -- by default every `run_training.py` invocation
  reads from and writes back to the *same* `evocap/skills/<platform>/<skill_group>/`
  folder, so skills genuinely accumulate as a long-lived memory rather than
  starting from scratch each run.
- **Shared across a task category, not siloed per task name** -- a skill
  distilled from a `cube_lift` trial (e.g. `pick_and_lift`) is immediately
  available to a `cube_stack`/`cube_tower` trial in the very next round of
  the *same* run, since they all resolve to the same
  `evocap/skills/robosuite/cube_manipulation/` library
  (`SelfImprovementLoop._skill_libs` caches one `SkillLibrary` instance per
  `(platform, skill_group)`, not per task name). This is also what makes the
  `VERIFIED -> STABLE` promotion rule (reused across >= 2 *distinct* tasks,
  see `Evolver`) meaningful in practice, rather than something that can
  never actually trigger in isolated per-task libraries -- confirmed with a
  mock-LLM run: a `stack_on` skill created from a `cube_stack` trial got
  reused and `modify`-governed by a later `cube_tower` trial, ending up
  `stable` with `tasks=['cube_stack', 'cube_tower']`.
- **Human-inspectable** -- every skill's `__init__.py` is a plain,
  readable/importable file you can open directly; nothing about the library
  requires tooling to view.
- **Easy to reset or fork by hand** -- rename or delete a `skill_group`
  folder to start a fresh extraction from nothing, or copy it elsewhere to
  branch an experiment, without touching any code.
- **Hierarchy is metadata, not prompt content** -- `_hierarchy.json` records
  each skill's dependency level (for the Evolver's "use as few levels as
  possible" governance decisions); `SkillLibrary.get_skill_docs()`, the text
  actually shown to the Executor, never mentions the level number.
- **Predefined atomic skills are protected** -- a hand-authored skill can be
  marked `predefined=True`, which makes `SkillLibrary` refuse any Evolver
  attempt to modify, deprecate, or remove it (the Evolver falls back to
  proposing a new skill instead).
- **Concrete input/output examples, not just prose** -- a `SkillDoc`'s
  `examples` field holds doctest-style `>>> skill(...)` / expected-output
  lines, shown to both the LLM (as part of the docstring) and usable as an
  offline sanity check.
- **One store for code and text** -- a `TEXT`-kind `SkillRecord` (a
  distilled guiding/cautionary principle, no associated code) is persisted
  in this same directory, alongside `CODE`-kind skills, sharing the same
  `_hierarchy.json` bookkeeping and `trial_successes`/`trial_attempts`
  credit assignment; it's just never instantiated/bound into a namespace,
  only ever rendered into the Executor's prompt.

### The self-improvement loop (per trial)

1. Reset a fresh env instance for `(task, seed)`; build the atomic-tool
   registry for this episode via the injected `tool_registry_factory`
   (tools bind to one env instance each).
2. Retrieve context: hierarchy-ordered skill docs (`SkillLibrary.get_skill_docs`)
   + retrieved `TEXT`-kind principles (`SkillLibrary.retrieve_principles`)
   for this task -- both served by the same library.
3. `ExecutorAgent.generate_code` produces code; run it in the sandbox with
   every usable `CODE`-kind skill's *class* bound (by class name, not yet
   instantiated) into the exec namespace, so generated code can construct
   and call previously-distilled skills itself via constructor injection. A
   skill whose dependencies are all atomic tools needs zero constructor
   arguments (auto-wired, see above); only a dependency on another skill
   needs to be constructed and passed explicitly -- the raw atomic tools
   themselves are never something generated code needs to know by name.
4. On a sandbox exception, `ExecutorAgent.debug_fix` retries (bounded) against
   the captured stderr.
5. Success = `sandbox.ok AND env.task_completed()` -- a script can exit
   cleanly without ever completing the physical task.
6. Record the trajectory; distill one real-time principle (guiding or
   cautionary) into the skill library via `SkillLibrary.upsert_principle`;
   on success, hand the trajectory to the `Evolver` to propose/govern a
   new-or-modified `CODE` skill.
7. Periodically, re-run each still-`candidate` skill's originating task a few
   more times through the *same* full pipeline (fresh env + Executor +
   sandbox, never a synthetic direct call) to accumulate the repeated-trial
   evidence needed to promote it to `verified`/`stable`.

The Executor is also the mechanism used for **validation**: `run_trial(...,
freeze=True)` runs the identical pipeline (full context, sandbox execution)
but skips both principle distillation and Evolver governance afterwards, so
it never changes the thing it's measuring. `SelfImprovementLoop.run_validation`
wraps this to run a batch of held-out seeds per task and report a
per-task/overall success rate -- `run_training.py --val-seeds-per-task N`
runs this automatically right after training and prints train-vs-val numbers.

### Skill governance (the Evolver)

For every successful trial:

1. **`propose_skill`** -- ask the LLM whether the trial's code contains a
   sufficiently abstract, reusable routine (parameterized, not hardcoding
   this trial's exact object names, and ideally task-*type*-scoped rather
   than one skill per tiny action), and if so, extract it as a Python
   **class**: a PascalCase name, constructor injection for every atomic
   tool/skill dependency, a `__call__` holding the logic.
2. **Governance** -- search the library (TF-IDF over name + purpose + usage)
   for similar existing skills; if any are close enough, ask the LLM to apply
   a strict rubric: `REJECT` if an existing skill already covers this exactly,
   `MODIFY <name>` if a minimal, non-breaking change to an existing skill
   would cover both, else `CREATE_NEW`. Any `MODIFY` resets the skill back to
   `candidate` status (code changed -> robustness evidence no longer applies).
3. **`write_skill_doc`** -- for new skills, write the mandatory
   purpose/usage/examples header, which doubles as the skill package's own
   module docstring (so it's simultaneously the LLM-facing prompt text and a
   normal importable, human-readable module) -- including concrete
   doctest-style input/output examples.

Skills carry a lifecycle: `candidate -> verified -> stable` (promoted once
`Evolver.verify_skill`'s repeated-trial success rate clears a threshold, and
`stable` once reused across >= 2 distinct tasks) or `deprecated`. A
`SkillGraph` (plain dict-based DAG, no external dependency) computes each
skill's hierarchy level (`1 + max(level of dependencies)`; atomic tools are
level 0) purely from AST-extracted call names -- this is what let a real
training run in practice grow a level-3 `build_tower` skill on top of a
level-1 `stack_on_top` skill (see `REPORT.md`).

### Perception services + the preset localization skill

Real perception (segmentation, depth, captioning) runs as separate services,
each with an absolute-path reference to its own weights (never copied into
this repo), exposed to the Executor as ordinary atomic tools -- and also as
**predefined L1 client skills** in the skill library, indistinguishable
from control skills. Three real models are wired up this way, each its own
out-of-process FastAPI service in `evocap/serving/` (outside `evocap.evocap`,
since these launcher scripts are machine-specific: absolute weight paths,
heavy deps -- `torch`, `depth_anything_3`, `transformers`, `sam3` -- that live
only in the environment that launches the service, never in `evocap`'s own
venv):

| Service | Model | Weights (absolute path, this machine) | Launcher | Client / atomic tool | L1 client skill |
|---|---|---|---|---|---|
| Segmentation | SAM3 (`sam3.pt`) | `selfcap/checkpoints/sam3/sam3.pt` | `vllm-env/bin/python evocap/serving/launch_sam3_server.py --port 8114` | `integrations.vision.sam3` -> `segment_object` | `SegmentObject` |
| Monocular depth | Depth Anything 3 (`DA3MONO-LARGE`) | `dl/depth-anything/DA3MONO-LARGE` | `vllm-env/bin/python evocap/serving/launch_da3_server.py --port 8115` | `integrations.vision.depth_anything3` -> `estimate_depth` | `EstimateDepth` |
| Image/video captioning | Qwen3.5-2B | `dl/Qwen/Qwen3.5-2B` | `vllm-env/bin/python evocap/serving/launch_caption_server.py --port 8117` | `integrations.vision.captioning` -> `caption_image` / `caption_video` | `CaptionImage` / `CaptionVideo` |

Each launcher is a small, self-contained FastAPI service (one model resident
in memory, one HTTP endpoint) designed to all run from the *same* conda
environment (`vllm`, which already has `torch`/`sam3`/`transformers`) --
`evocap`'s own venv only ever talks to them over HTTP and never imports
`torch`. All three were verified end-to-end against real models/weights (not
mocked): SAM3 segmenting synthetic scenes, DA3 running real monocular
inference, and Qwen3.5-2B producing accurate one-line captions of a
synthetic image and a 2-frame "video". `tools.perception_services.
build_perception_tool_registry()` wraps the clients as a `ToolRegistry`;
`ToolRegistry.merge()` combines it with a task's control-tool registry.
On the (single, 24GB) dev GPU used here, only one service runs at a time --
each was started, exercised, and stopped before starting the next; nothing
about the client/server split requires that in general.

**`tools.robosuite.camera`** adds the missing piece for using real
perception *in* Robosuite: `capture_camera_image`/`capture_camera_depth`
(needs `enable_render=True`), `get_camera_params`, and
`pixel_to_world_point` -- a clean, JAX-free reimplementation of cap-x's
SAM+depth+camera back-projection math using `robosuite.utils.camera_utils`
directly, returning points in the same robot-base frame every other
control tool uses (so the result is a valid `goto_pose` target with no
further conversion). These are also wrapped as L1 client skills
(`CaptureCameraImage`, `CaptureCameraDepth`, `GetCameraParams`,
`PixelToWorldPoint`).

**`benchmark.presets`** (`register_preset_skills`) installs, on top of
these atomic tools, a genuine hierarchical composite covering **every**
atomic tool a task's episode has available -- not just perception: the
privileged control primitives (`get_object_pose`, `sample_grasp_pose`,
`goto_pose`, `open_gripper`, `close_gripper`) get the identical thin L1
"client skill" treatment as the perception/camera tools, so the Executor
can call e.g. `goto_pose(...)` either as a raw tool *or* discover it as a
documented skill in the library. Two levels of real composition sit on top:

```
L1 (client skills, one per atomic tool): SegmentObject, EstimateDepth,
    CaptionImage, CaptionVideo, CaptureCameraImage, CaptureCameraDepth,
    GetCameraParams, PixelToWorldPoint, MaskToWorldPoints,
    GetObjectPose, SampleGraspPose, GotoPose, OpenGripper, CloseGripper
L2: SegmentPixelCenter(text_prompt)        -> pixel (x, y) | None
        (composes SegmentObject + CaptureCameraImage)
L2: LocalizeObjectPointCloud(text_prompt)  -> point cloud (N, 3), robot-base frame
        (composes SegmentObject + CaptureCameraImage + CaptureCameraDepth
         + MaskToWorldPoints)
L3: LocalizeObject3D(text_prompt)          -> (x, y, z) robot-base-frame | None
        (composes LocalizeObjectPointCloud, then statistical-outlier removal
         + oriented-bounding-box center)
```

`LocalizeObject3D` reimplements the *idea* behind cap-x's own
`get_object_pose`/`sample_grasp_pose` (mask -> per-pixel depth -> point
cloud -> `open3d` statistical outlier removal -> oriented-bounding-box
center), not its code/class hierarchy -- back-projecting the object's
**entire mask**, not a single pixel, is what makes it robust
to noisy mask edges and gives an unbiased *center* estimate rather than a
biased near-surface point. All hand-authored (not LLM-distilled) and marked
`predefined=True` (Evolver-protected, see below); every one carries a
concrete doctest-style `examples` entry, not just prose.

Install into a task's skill library with `scripts/install_preset_skills.py`
(idempotent; installs all 17 skills above). Verified end-to-end with
`scripts/verify_localization_skill.py` against a real, rendering-enabled
Robosuite env + the real SAM3 service: a constructed `LocalizeObject3D`
instance called on `"red cube"`/`"green cube"` correctly distinguishes
between two differently-colored objects and matches the simulator's
ground-truth object position to
**~0.9cm** mean error across repeated seeds (using privileged ground-truth
depth for correct metric scale -- `estimate_depth` alone can't provide
that, see the skill's own docstring). This is a direct, measured
improvement over the original single-pixel-centroid approach (~2.1cm mean
error): the mask+point-cloud+OBB pipeline removes the systematic bias
toward the visible near-surface point that a single pixel's depth reading
has.

These atomic tools/skills are wired into every trial via the injected
`tool_registry_factory` (`benchmark.build_robosuite_tool_registry`), called
with `enable_perception=True` by default -- each episode's env is created
with `enable_render=True` and its `ToolRegistry` is
`build_privileged_tool_registry(env).merge(build_camera_tool_registry(env),
build_perception_tool_registry())`, the same combination
`verify_localization_skill.py` uses. This means every
skill the Executor sees in `skill_docs` is genuinely callable (not just
documented) as long as the SAM3 service is running; if it isn't, calling
`segment_object`/`localize_object_3d` fails at the HTTP-client level (a
normal sandbox exception the Executor's `debug_fix` gets a chance to react
to) rather than failing to bind at all. Pass `enable_perception=False` to
fall back to the cheaper privileged-control-only namespace (no forced
render, no perception-tool dependency) for e.g. a pure-speed ablation that
never needs perception.

## The 4 validation tasks

| Task | Cubes | Sub-goals | Notes |
|---|---|---|---|
| `cube_lift` | 1 | 0 | Sanity check: grasp + lift. |
| `cube_stack` | 2 | 1 | Pick a cube, place on another. |
| `cube_restack` | 2 | 2 | Move one cube aside, then stack in swapped order. |
| `cube_tower` | 3 | 2 (chained, ordered) | **New task** (`evocap/envs/simulators/robosuite_cubes_tower.py`): build a 3-cube tower in an exact bottom-to-top color order (blue, red, green). Requires composing a "stack A on B" routine twice, the second time reusing the (now-elevated) result of the first -- deliberately designed to reward an Executor that has abstracted a reusable, parameterized `stack_on(top, base)` skill rather than one that only ever hardcodes one pairing. |

`cube_lift`/`cube_stack`/`cube_restack` reuse `cap-x`/`selfcap`'s existing
Robosuite envs unmodified (aside from the color->slot generalization in
`FrankaControlPrivilegedApi`); `cube_tower` is a genuinely new environment
(robosuite's built-in `Stack` env only supports exactly 2 objects) with an
order-sensitive success check and accurate bounding-box extents (see that
file's docstring for a documented, pre-existing extent-reporting limitation
in the 2-cube tasks that this new task fixes).

## Running it

```bash
cd evocap
# reuses selfcap's existing venv (robosuite/mujoco/torch already installed there)
uv pip install -e . --python /path/to/selfcap/.venv/bin/python
ln -s /path/to/selfcap/.venv .venv   # convenience symlink

# offline smoke test (deterministic mock LLM, no network, seconds not minutes)
EVOCAP_MODEL=mock .venv/bin/python scripts/run_training.py --run-name smoke --num-rounds 3 --fresh

# real-LLM training run (defaults to ARK glm-5.2; set EVOCAP_API_KEY/EVOCAP_MODEL to override)
# --val-seeds-per-task also runs a frozen held-out validation pass afterwards
.venv/bin/python scripts/run_training.py --run-name real_run1 --num-rounds 4 --verify-every 2 --fresh --val-seeds-per-task 3
.venv/bin/python scripts/plot_history.py --run-name real_run1

# cold-vs-warm ablation on held-out seeds: "warm" copies each distinct
# (platform, skill_group)'s current evocap/skills/<platform>/<skill_group>/
# (code skills + distilled TEXT-kind principles together) into an isolated
# dir first (never mutates the shared library; deduped, so the 4
# cube-manipulation tasks sharing one skill_group only get copied once);
# both conditions run frozen (freeze=True)
.venv/bin/python scripts/run_ablation.py --ablation-name real_run1_ablation --num-seeds-per-task 3

# unit tests (fast, no simulator required)
.venv/bin/python -m pytest tests/ -q

# install/refresh the preset skills (17: L1 client skills for every atomic
# perception/camera/control tool + L2/L3 mask-based localization composites);
# --skill-groups defaults to every distinct skill_group *of this platform*
# across the registered tasks (just "cube_manipulation" for robosuite today),
# so this needs no arguments normally
.venv/bin/python scripts/install_preset_skills.py --platform robosuite

# launch the real SAM3 service first (separate conda env with torch/sam3;
# stays resident, Ctrl-C to stop)
/home/ubuntu/anaconda3/envs/vllm/bin/python evocap/serving/launch_sam3_server.py --port 8114

# verify it end-to-end against a real Robosuite env + the real SAM3 service
.venv/bin/python scripts/verify_localization_skill.py --task cube_lift --text-prompt "red cube"

# same as above, but also save an MP4 of every trial's episode
# (runs/<name>/videos/<task>_<train|verify>_r<round>_seed<seed>_<success|fail>.mp4)
# -- forces the env to stand up an offscreen renderer, so it's slower per
# trial than the camera-less default; use --record-verification-video too
# to also capture the periodic skill-verification trials.
.venv/bin/python scripts/run_training.py --run-name real_run1 --num-rounds 4 --verify-every 2 --fresh --record-video
.venv/bin/python scripts/run_ablation.py --ablation-name real_run1_ablation --record-video
```

### A second platform: LIBERO-PRO

`benchmark.tasks` also registers `libero_object_0`/`libero_object_1`/
`libero_spatial_0` (`platform="libero"`, shared `skill_group=
"tabletop_pick_place"`) on top of LIBERO-PRO, following the same task ->
tool_registry -> preset-skill pattern as Robosuite -- see
`tools.libero.privileged`/`benchmark.presets_libero`/
`envs.simulators.libero.FrankaLiberoEnv`. Every `env_factory`/tool-registry
closure that touches a specific platform's simulator does its import
*inside* the function body (see `benchmark/tasks.py`'s and
`benchmark/tool_registry.py`'s module docstrings) so this one repo/venv
split still works even though Robosuite and LIBERO need incompatible
robosuite forks.

LIBERO needs its own venv (a different, older robosuite fork than the one
Robosuite's own cube tasks use -- see `envs/simulators/__init__.py`'s "NOTE:
Can only have one of Robosuite or LIBERO installed at a time!"). Rather than
re-vendoring LIBERO-PRO (~650MB of assets) into `evocap`, this reuses
`cap-x`'s existing `.venv-libero` + `capx/third_party/LIBERO-PRO` checkout
directly (same reuse-not-duplicate convention as evocap's main venv pointing
its Robosuite install at `cap-x/capx/third_party/robosuite`):

```bash
# one-time: install evocap into cap-x's already-provisioned LIBERO venv
uv pip install -e . --python /path/to/cap-x/.venv-libero/bin/python --no-deps

# LIBERO_CONFIG_PATH points libero's own config.yaml lookup (default
# ~/.libero/config.yaml) at cap-x's checked-out LIBERO-PRO assets/bddl/init
# files -- without it, `import libero` hits an interactive first-run prompt
# that hangs a non-interactive script. run_training.py sets this default
# for you (os.environ.setdefault); export it yourself for one-off scripts.
export LIBERO_CONFIG_PATH=/path/to/cap-x/.libero
export MUJOCO_GL=egl

/path/to/cap-x/.venv-libero/bin/python scripts/install_preset_skills.py --platform libero
/path/to/cap-x/.venv-libero/bin/python scripts/run_training.py --run-name libero_val1 \
    --tasks libero_object_0 libero_object_1 libero_spatial_0 \
    --num-rounds 0 --val-seeds-per-task 1 --record-video --fresh
```

See `REPORT.md` for results from an actual `glm-5.2` run.

## Known limitations / future work

- The sandbox is in-process (not a separate OS process/container) --
  isolation is at the exception/timeout level, not memory/filesystem. See
  `evocap/sandbox/sandbox.py` for the documented tradeoff.
- Skill-governance dedup sometimes still creates near-duplicate skills
  instead of merging (observed in `REPORT.md`'s run: `stack_object_on_top`
  was independently proposed 3 times before `stack_on_top`/`build_tower`
  existed to merge into) -- the TF-IDF similarity index is a simple,
  inspectable baseline, but a real embedding-based retriever would likely
  catch more near-duplicates.
- `cube_restack` remains the hardest baseline task in practice and did not
  show a clean monotonic improvement curve in the one real-LLM run performed
  (see `REPORT.md`) -- likely needs either more rounds/seeds to accumulate
  a targeted cautionary principle, or a dedicated skill (none was
  successfully distilled for it in this run).
- Privileged ground-truth control tools (`get_object_pose`, `goto_pose`,
  ...) and real camera-based perception (SAM3 segmentation, Depth Anything
  3, Qwen3.5-2B captioning) are both merged into the *same* default tool
  registry every `run_trial` builds (`enable_perception=True`), via
  `benchmark.build_robosuite_tool_registry` -- see "Perception services"
  above. `SelfImprovementLoop(..., enable_perception=False)` remains
  available to fall back to the cheaper control-only namespace (no forced
  offscreen render, no dependency on the perception services actually
  running) for ablations that don't need vision.
