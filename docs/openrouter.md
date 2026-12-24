# Running EvoCAP with OpenRouter Flex

Follow the [benchmark setup](benchmarks.md) first. Live runs send task
instructions, skill descriptions, generated code and debugging feedback to
the model. They incur API charges. Generated Python runs in-process, with
the permissions of the user running EvoCAP. Keep the environment isolated
from unrelated secrets, files and devices.

## Local configuration

Create a private `provider.yaml` in the Git root or use a relative symlink
to your local file. Git ignores this path. Keep the file readable only by
your account. The loader selects the first key under `openrouter` and
checks the requested model and tier against the lists in the file.

```yaml
providers:
  - name: openrouter
    base_url: https://openrouter.ai/api/v1
    keys: ["REPLACE_LOCALLY"]
    models: ["openai/gpt-6-luna"]
    service_tiers:
      openai/gpt-6-luna: [flex]
    model_limits:
      openai/gpt-6-luna:
        max_output_tokens: 65536
```

These examples use [GPT-6 Luna](https://openrouter.ai/openai/gpt-6-luna)
with the [OpenAI Flex endpoint](https://openrouter.ai/docs/guides/routing/provider-selection).
The client requests `service_tier=flex`, restricts routing to `openai/flex`
and disables fallback. A response must confirm the model and tier before
EvoCAP uses the program. The default reasoning effort for this route is
`low`. Supply `--openrouter-reasoning medium` or `high` to change it.

## Training and validation

Run these Bash commands from the Git root. Each run starts with an isolated
library of hand-authored skills. These tasks use simulator poses directly.
Perception services are disabled and images are unnecessary for control.

```bash
export MUJOCO_GL=egl JAX_PLATFORMS=cpu
options=(--openrouter-model openai/gpt-6-luna --service-tier flex
         --skill-source presets --no-enable-perception --max-debug-attempts 1)
.venv/bin/python scripts/run_training.py "${options[@]}" \
    --run-name luna_cubes --motion-guidance --tasks cube_lift cube_stack cube_restack \
    --num-rounds 1 --seed-offset 20 --verify-every 1 --verify-num-trials 3 \
    --val-seeds-per-task 2 --val-seed-offset 500025
.venv-libero-base/bin/python scripts/run_training.py "${options[@]}" \
    --run-name luna_base --tasks libero_object_0 libero_object_1 libero_spatial_0 \
    --num-rounds 0 --val-seeds-per-task 3 --val-seed-offset 0
.venv-libero-pro/bin/python scripts/run_training.py "${options[@]}" \
    --run-name luna_pro --tasks libero_object_swap_0 libero_object_task_0 libero_spatial_swap_0 \
    --num-rounds 0 --val-seeds-per-task 3 --val-seed-offset 0
```

Find each run under `logs/runs/<run-name>/`. The file `usage.jsonl` records
response IDs, model, tier, provider, token counts and reported costs.
`history.json` separates training, verification and validation. During
verification the model is asked to call a specific candidate. Only trials
that actually invoke it contribute to its verification score. Check
`verification_target`, `target_called` and the trial's `skill_io.jsonl`.
Each validation scene still receives freshly generated code. A successful
trial requires normal program completion and the simulator goal predicate.

## Replay one trusted policy

Inspect the generated program before replaying it. The example takes
the program from the first validation scene above. Use programs that
depend only on the selected skill library. The replay command runs one
fixed program without model calls, debugging or learning. It records
the SHA-256 of the stripped source in `history.json`.

```bash
MUJOCO_GL=egl JAX_PLATFORMS=cpu .venv-libero-base/bin/python scripts/run_training.py \
    --run-name replay_object --tasks libero_object_0 --skill-source presets \
    --no-enable-perception --num-rounds 0 --val-seeds-per-task 10 --val-seed-offset 25 \
    --replay-program logs/runs/luna_base/trials/0001_libero_object_0_seed0/attempt0_codegen_code.py
```

For a 50-state LIBERO task, split scenes by `init_state_index`. The
requested seed wraps modulo 50. Keep the indices used for development and
policy selection separate from those used for the final evaluation.
