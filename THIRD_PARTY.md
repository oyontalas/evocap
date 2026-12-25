# Third-party notices and local setup

## CaP-X

SeCAP adapts the environments, controllers, perception, LLM clients and
utilities from [CaP-X](https://github.com/capgym/cap-x/tree/53e9966d7a8e2fa7494676772bccc35280f5c0ed).
The [MIT license and copyright notice](LICENSE) are included. This branch
changes the package imports and adds the executor, summarizer, skill library and simplified benchmarks.

This branch pins the external dependencies listed in [.gitmodules](.gitmodules)
at the revisions used by CaP-X. Run `git submodule update --init` to obtain
them and `git submodule status` to inspect each revision. Each project has
its own terms. The Robosuite forks require separate Python environments.

| Module | Purpose | Upstream terms |
| --- | --- | --- |
| robosuite | Cube tasks | MIT |
| libero_dependencies/robosuite | LIBERO simulation | MIT |
| LIBERO-PRO | Task definitions and simulation | MIT |
| b1k | Household tasks | MIT for OmniGibson, BDDL3 and JoyLo. Check separate asset terms |
| contact_graspnet_pytorch | Grasp prediction | See upstream License.pdf |
| curobo | GPU motion planning | NVIDIA License and LICENSE_ASSETS |
| sam3 | Segmentation | SAM License |
| verl | Reinforcement learning | Apache-2.0 and Notice.txt |

## PyRoKi

The motion examples in `secap/integrations/motion/pyroki_snippets/` come from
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
mkdir -p ../data ../logs/secap/{runs,outputs} ../checkpoints
uv venv --python 3.10 ../.venv-secap
ln -sT ../.venv-secap .venv
ln -sT ../data data
ln -sT ../logs logs
ln -sT ../checkpoints checkpoints
ln -sT logs/secap/runs runs
ln -sT logs/secap/outputs outputs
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
ln -sT ../../data/cap-x/assets secap/envs/assets
```
