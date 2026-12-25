# SeCAP Benchmarks

This directory contains simplified benchmark task configurations for SeCAP.

Unlike CaP-X's benchmark which has 8 tiers (S1-S4 single-turn, M1-M4 multi-turn)
with different abstraction levels and interaction modes, SeCAP benchmarks only
retain the **base task information** — what task needs to be completed.

## Task Categories

### Robosuite Tasks (Franka)

| Directory | Task | Description |
|-----------|------|-------------|
| `cube_lifting/` | Cube Lifting | Pick up a cube and lift it to a target height |
| `cube_stack/` | Cube Stack | Pick up a red cube and stack it on a green cube |
| `cube_restack/` | Cube Restack | Restack cubes in a different order |
| `nut_assembly/` | Nut Assembly | Assemble nuts onto pegs |
| `spill_wipe/` | Spill Wipe | Wipe spilled objects off a surface |
| `two_arm_handover/` | Two Arm Handover | Hand an object from one arm to another |
| `two_arm_lift/` | Two Arm Lift | Lift an object with two arms |

### LIBERO Tasks

| Directory | Task | Description |
|-----------|------|-------------|
| `libero/` | LIBERO Spatial/Goal | Various manipulation tasks from LIBERO benchmark |

### BEHAVIOR Tasks (R1Pro / Isaac Sim)

| Directory | Task | Description |
|-----------|------|-------------|
| `r1pro/` | R1Pro Pick Up Radio/Trash | Pick up objects in BEHAVIOR-1K scenes |
| `behavior/` | BEHAVIOR-1K Tasks | 50+ household manipulation tasks |

## Usage

```bash
# Run a single benchmark task in standard mode
uv run secap/envs/launch.py --config-path benchmarks/cube_stack/franka_robosuite_cube_stack.yaml

# Run a single benchmark task in self-improving mode
uv run secap/agents/launch_secap.py --config-path benchmarks/cube_stack/franka_robosuite_cube_stack.yaml
```

## Comparison with CaP-X

To compare SeCAP with CaP-X, use the same base task configs. The `env_configs/`
directory retains the full CaP-X benchmark configs (with tiers) for direct
comparison, while `benchmarks/` provides the simplified task-only configs.
