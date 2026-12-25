# Third-party notices and local setup

## CaP-X

SelfCAP adapts the environments, controllers, perception, LLM clients and
utilities from [CaP-X](https://github.com/capgym/cap-x/tree/53e9966d7a8e2fa7494676772bccc35280f5c0ed).
The [MIT license and copyright notice](LICENSE) are included. This branch
changes the package imports and adds the executor and summarizer, skill store and experience loop.

The original [task configurations](https://github.com/capgym/cap-x/tree/53e9966d7a8e2fa7494676772bccc35280f5c0ed/env_configs)
are for reference. The local [task registry](selfcap/benchmark/tasks.py) defines
the SelfCAP experiments. For the cube tasks, install the MIT-licensed
[Robosuite fork](https://github.com/uynitsuj/robosuite/tree/97292732ed909ac3ae116579fb768607034a4dbd)
using the [setup instructions](README.md).

## EvolveR

The [experience manager](selfcap/experience/manager.py) adapts ideas from
[EvolveR](https://github.com/KnowledgeXLab/EvolveR/tree/63834b727ee6e7af3410657de36eb845814249ba)
(MIT) to a local JSON store and TF-IDF retrieval. It runs independently of
the EvolveR repository.

## PyRoKi

The motion examples in `selfcap/integrations/motion/pyroki_snippets/` come from
CaP-X's collection of [PyRoKi](https://github.com/chungmin99/pyroki)
examples. The original examples are covered by the MIT license.

```
MIT License

Copyright (c) 2025 Chung Min Kim

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Local resources

Run commands from this checkout. For a new workspace, prepare directories
for inputs, logs, weights and a Python environment outside the checkout.
Map them into the checkout with relative links. Use separate environments
and output directories for each variant. These local paths are ignored.

```bash
# Example layout with the resources one directory above this checkout.
# Inspect existing entries first and skip any links you already have.
mkdir -p ../data ../logs/selfcap/{runs,outputs} ../checkpoints
uv venv --python 3.10 ../.venv-selfcap
ln -sT ../.venv-selfcap .venv
ln -sT ../data data
ln -sT ../logs logs
ln -sT ../checkpoints checkpoints
ln -sT logs/selfcap/runs runs
ln -sT logs/selfcap/outputs outputs
```

Some legacy simulations use XML models and meshes from the original
[CaP-X assets](https://github.com/capgym/cap-x/tree/53e9966d7a8e2fa7494676772bccc35280f5c0ed/capx/envs/assets).
To prepare these assets once from the initial EvoCAP commit, use a checkout
with full history and a new destination. Reuse existing data when available.
Check upstream terms for individual meshes, datasets and weights before
redistributing them.

```bash
if [ ! -e data/cap-x/assets ] && [ ! -L data/cap-x/assets ]; then
    mkdir -p data/cap-x
    git archive 77f294e8597067cd448bc08176f4fc6a18a03d09:envs/assets --prefix=assets/ |
        tar -x -C data/cap-x
fi
ln -sT ../../data/cap-x/assets selfcap/envs/assets
```
