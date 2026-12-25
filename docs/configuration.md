# Configuration Reference

## CLI flags

Override evaluation settings from the command line, for example with a local OpenRouter proxy.

```bash
uv run --no-sync --active secap/envs/launch.py \
    --config-path env_configs/cube_stack/franka_robosuite_cube_stack.yaml \
    --model google/gemini-3.1-pro-preview \
    --server-url http://127.0.0.1:8110/chat/completions \
    --temperature 1.0 \
    --total-trials 100 \
    --num-workers 12 \
    --record-video True
```

| Flag                | Default                                  | Description                           |
| ------------------- | ---------------------------------------- | ------------------------------------- |
| `--config-path`     | *(required)*                             | Path to YAML task config              |
| `--model`           | `glm-5.2`                                | Model name                            |
| `--server-url`      | `https://ark.cn-beijing.volces.com/api/coding/v3/chat/completions` | LLM endpoint                          |
| `--temperature`     | `1.0`                                    | Sampling temperature                  |
| `--total-trials`    | from YAML                                | Number of evaluation trials           |
| `--num-workers`     | from YAML                                | Parallel worker count                 |
| `--web-ui`          | `False`                                  | Launch interactive web UI             |
| `--use-oracle-code` | `False`                                  | Run human-written reference solutions |

## YAML config format

```yaml
# env_configs/my_task/my_task.yaml
env:
  _target_: secap.envs.tasks.my_robot.my_task.MyTaskCodeEnv
  cfg:
    _target_: secap.envs.tasks.base.CodeExecEnvConfig
    low_level: my_sim_env
    privileged: false
    apis:
      - FrankaControlApi

record_video: true
output_dir: ./outputs/my_task
trials: 100
num_workers: 12
```

The `_target_` keys enable Hydra-style lazy instantiation via `secap.envs.configs.instantiate()`.

### Perception servers (api_servers)

YAML configs can include an `api_servers` section that **auto-launches** perception servers when the evaluation starts:

```yaml
api_servers:
  - _target_: secap.serving.launch_sam3_server.main
    device: cuda
    port: 8114
    host: 127.0.0.1

  - _target_: secap.serving.launch_contact_graspnet_server.main
    port: 8115
    host: 127.0.0.1

  - _target_: secap.serving.launch_pyroki_server.main
    port: 8116
    host: 127.0.0.1
    robot: panda_description
    target_link: panda_hand
```

The launcher automatically:
- Skips servers whose port is already in use (e.g. started externally)
- Waits for all servers to be ready before running trials
- Terminates all servers on exit

If you prefer to manage servers separately (e.g. for sharing across multiple eval runs), use `launch_servers.py`:

```bash
uv run --no-sync --active secap/serving/launch_servers.py --profile default
```

| Profile | Servers | GPU Required |
|---------|---------|-------------|
| `default` | SAM3 (8114) + ContactGraspNet (8115) + PyRoKi (8116) | Yes (~5 GB VRAM) |
| `full` | default + OWL-ViT (8118) + SAM2 (8113) | Yes (~14 GB VRAM) |
| `minimal` | PyRoKi (8116) only | No (CPU-only) |

## Adding new LLM providers

SeCAP defaults to Volcengine Ark. Export `ARK_API_KEY` in your shell to use it. The client reads this variable only when sending a request to the default Ark host. An explicit `--api-key` takes precedence. Local endpoints can run without an Ark key.

### OpenRouter (recommended for getting started)

1. Get an API key at [openrouter.ai/keys](https://openrouter.ai/keys)
2. Save it to a file in the project root:
   ```bash
   read -rsp "OpenRouter API key: " key
   (umask 077 && printf '%s\n' "$key" > .openrouterkey)
   unset key
   ```
3. Start the proxy (supports automatic key rotation across multiple keys):
   ```bash
   uv run --no-sync --active secap/serving/openrouter_server.py --key-file .openrouterkey --port 8110
   ```

OpenRouter provides access to Gemini, GPT, Claude, DeepSeek, Qwen, and other models through a single API key.

### Option B: vLLM (local models)

```bash
uv run python -m secap.serving.vllm_server --model Qwen/Qwen2.5-Coder-7B-Instruct --port 8080 --tensor-parallel-size 4
```

### Option C: Custom providers

For an OpenAI-compatible service, pass its full chat completions URL with `--server-url` and its model identifier with `--model`. See [the LLM client](../secap/llm/client.py) for request formatting.

> **Note:** `.openrouterkey` is git-ignored. Never commit API keys to the repository.
