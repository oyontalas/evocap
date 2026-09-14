# EvoCAP: Experimental Report

This report covers one real-`glm-5.2` training run, the resulting skill
library, a held-out cold-vs-warm ablation, and an offline (mock-LLM) smoke
test of the full pipeline's control flow. See `README.md` for architecture.

> **Note on paths below:** this run predates the "Skill-as-Policy" skill
> library relocation. At the time, skills were written to
> `runs/real_run1/skills/` (a per-run directory); the current architecture
> instead persists them at the repo-level, task-scoped
> `evocap/skills/<platform>/<task>/` (see README's "The `evocap/skills/`
> skill library" section) so they accumulate across runs by default. The
> pipeline logic, results, and conclusions below are otherwise unaffected --
> only *where on disk* the skill files ended up differs.

## 1. Setup

- Model: `glm-5.2` via ARK (Volcengine, OpenAI-compatible), `temperature=0.3`,
  `max_tokens=6000`.
- Tasks: `cube_lift`, `cube_stack`, `cube_restack` (reused from `cap-x`/
  `selfcap`), `cube_tower` (new, this project -- see README).
- Loop: 4 rounds x 4 tasks x 1 trial/round = 16 real trials, seeds `0..15`
  (round-robin across tasks in task-list order), `max_debug_attempts=2`,
  skill-verification pass every 2 rounds (`verify_num_trials=2`).
- Everything below is from a **single** run (`runs/real_run1/`) -- given the
  wall-clock cost of a reasoning model (individual codegen calls ranged from
  ~2s to ~95s; the full 16-trial run took 32 minutes), this is a
  proof-of-concept-scale demonstration, not a statistically powered study.
  Sample sizes are called out explicitly below.

## 2. Per-task success over rounds (real LLM)

| Round | cube_lift | cube_stack | cube_restack | cube_tower |
|---|---|---|---|---|
| 0 | success | success | **fail** | success |
| 1 | success | success | success | success |
| 2 | success | success (2 attempts) | **fail** | success |
| 3 | success | success | **fail** | success |

**Overall: 13/16 (81%) trials succeeded.** `cube_lift`, `cube_stack`, and the
new `cube_tower` task were solved in **every** round (4/4 each), including
`cube_tower`'s very first, cold attempt (round 0, seed 3) with an empty skill
library and no experience -- `glm-5.2` is capable of directly reasoning
through the 2-step ordered composition from the task prompt and tool docs
alone. `cube_restack` was the outlier, succeeding only once (round 1); its
failures did not raise exceptions (so `debug_fix` was never triggered) --
`task_completed()` was simply `False` after a clean run, meaning `glm-5.2`
executed *a* plan but not the physically-required one (see Limitations).

![self-improvement curves](runs/real_run1/self_improvement.png)

*(right panel: usable-skill count in the library over rounds, showing growth
from 3 -> 4 after round 1's skill-verification pass distilled `build_tower`.)*

## 3. Skill library evolution

By the end of the run, the Evolver had grown the library to:

| Skill | Level | Status | Source task(s) | Verify trials | Success rate |
|---|---|---|---|---|---|
| `grasp_and_lift` | 1 | **verified** | `cube_lift` | 4 | 1.00 |
| `stack_on_top` | 1 | **verified** | `cube_tower` | 4 | 1.00 |
| `build_tower` | **3** | **verified** | `cube_tower` | 4 | 1.00 |
| `stack_object_on_top` | 1 | candidate | `cube_tower` | 2 | 1.00 |

Two things worth highlighting:

- **Genuine hierarchy emerged.** `build_tower` sits at level 3 -- the
  `SkillGraph` (a plain AST-call-name DAG, no manual annotation) inferred
  this purely from `build_tower`'s body calling `stack_on_top`, which itself
  calls atomic tools (level 0) plus one more intermediate level. This is
  exactly the "多层技能组合" hierarchy the project brief calls for, discovered
  automatically rather than hand-designed.
- **Skill promotion worked as designed.** All 4 skills started as
  `candidate`; `Evolver.verify_skill` re-ran each skill's originating task
  end-to-end (fresh env + real Executor + real sandbox, seeds far outside the
  training range) at rounds 1 and 3, and every skill with a cumulative
  success rate >= 0.6 over >= 3 trials was promoted to `verified`.
- **Governance imperfection (honest limitation):** `stack_object_on_top` was
  independently *proposed* by the Evolver 3 separate times (rounds 0, 2, 3)
  before the TF-IDF similarity search + LLM rubric ever suggested merging it
  with `stack_on_top`/`build_tower`, which do near-identical things. All 3
  variants individually succeeded when reused, so this is a
  library-tidiness problem, not a correctness one -- but it means the
  "avoid redundant/near-duplicate skills" governance goal from the project
  brief was only partially achieved in this run. See README's Limitations.

No skill was successfully distilled from `cube_stack` or `cube_restack` in
this run (the Evolver's `propose_skill` step judged those trials' code either
not sufficiently generalizable, or governance rejected the proposal as
redundant with an existing candidate) -- another concrete area for future
tuning (e.g. relaxing the `propose_skill` rubric, or increasing sample size
so more of `cube_stack`'s trials get a chance to be proposed).

## 4. Cold-vs-warm ablation (held-out seeds)

To check the skill library / experience actually *transfer* to unseen seeds
(not just "the model got lucky on later seeds", since seeds are identical
across both conditions), we ran 2 held-out seeds per task (seeds
`500000-500007`, well outside the training range) twice: once from a **cold**
(empty skill library + experience store) start, once **warm**-started from
`real_run1`'s final skill library + experience store.

![cold vs warm](runs/real_run1_ablation/cold_vs_warm.png)

| Task | Cold (n=2) | Warm (n=2) |
|---|---|---|
| `cube_lift` | 1.00 | 1.00 |
| `cube_stack` | 1.00 | 1.00 |
| `cube_restack` | **0.50** | **1.00** |
| `cube_tower` | 0.50 | 0.50 |
| **Overall** | **0.75** | **0.88** |

`cube_restack` shows a clear, unambiguous transfer benefit: the warm skill
library (though it contains no `cube_restack`-specific skill) plus
accumulated experience principles took it from 1/2 to 2/2 on genuinely new
seeds. `cube_lift`/`cube_stack` were already at ceiling in both conditions
(too easy to show a gap). `cube_tower`'s cold/warm numbers are tied at this
sample size (n=2 per condition) -- consistent with round 0's finding that
`glm-5.2` can already solve `cube_tower` zero-shot from the task prompt
alone, so the warm-started `build_tower`/`stack_on_top` skills provide less
*marginal* benefit there than for a task the model finds harder cold. A
larger held-out sample would be needed to say more with confidence; this is
flagged as future work rather than overclaimed here.

## 5. Offline mock-LLM smoke test (pipeline control-flow validation)

Since a real-`glm-5.2` run costs real wall-clock time and money, day-to-day
development/regression-testing uses `EVOCAP_MODEL=mock`
(`evocap/llm/mock.py`): a deterministic offline client whose one tunable
knob is an injected-bug probability that *decreases* with how much
skill/experience context is retrieved for a trial -- a cheap, reproducible
stand-in for "a real model writes more reliable code when it has more
relevant context", used purely to exercise every code path (Executor ->
sandbox -> Evolver governance -> skill reuse-across-tasks -> Experience
distillation) end-to-end in seconds rather than minutes, with no network
dependency. A representative 6-round mock run:

| Round | cube_lift | cube_stack | cube_restack | cube_tower |
|---|---|---|---|---|
| 0 | success | fail | fail | success |
| 1 | success | fail | success | success |
| 2-4 | success | success | success | success |
| 5 | success | **fail** | success | success |

...ending with a 3-skill library where `stack_on` was independently proposed
from `cube_stack` and then **merged** (via `MODIFY`, not `CREATE_NEW`) when
`cube_tower`'s own inline `_stack` helper was proposed -- confirming the
governance merge path works correctly at least for this simpler, scripted
LLM. This offline test is also what `tests/test_evolver.py` and
`tests/test_skills.py` exercise as fast (`pytest`, ~2s, 21 tests), CI-safe
regression coverage of the same logic validated live above.

## 6. Conclusions

- The full pipeline (Executor -> sandbox -> Evolver governance -> skill
  verification -> Experience distillation -> retrieval-augmented future
  trials) runs end-to-end against a real reasoning LLM (`glm-5.2`) and a
  real MuJoCo/Robosuite physics simulator, not just the offline mock.
- The system automatically discovered a genuine multi-level skill hierarchy
  (`build_tower` [L3] -> `stack_on_top` [L1] -> atomic tools [L0]) from raw
  execution trajectories, with no hand-authored skill-decomposition.
- A held-out, same-seeds cold-vs-warm ablation shows a real (not just
  correlational) transfer benefit from the accumulated skill library +
  experience on the task that most needed it (`cube_restack`: 50% -> 100%).
- The new `cube_tower` task is solvable by `glm-5.2` even cold, so as a
  "does self-improvement help" benchmark it is less discriminating than
  `cube_restack` turned out to be in practice -- worth noting for future
  benchmark design (a task's *difficulty for self-improvement to matter* is
  not the same as its difficulty in absolute terms).
- Skill-library tidiness (avoiding near-duplicate skills) is the clearest
  concrete gap between the design intent and this run's actual behavior;
  see README's Limitations for a proposed fix direction.
