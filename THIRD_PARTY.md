# Third-party notices

## CaP-X

EvoCAP adapts environments, simulator assets, controllers, motion and vision
integrations, LLM client code and utilities from
[CaP-X](https://github.com/capgym/cap-x/tree/53e9966d7a8e2fa7494676772bccc35280f5c0ed).
Local changes include the EvoCAP package imports, offline inverse kinematics
for cube tasks, three-cube support, benchmark resource discovery and logging.
See the Git history for changes to individual files.

```
MIT License

Copyright (c) 2026 Max Fu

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

## PyRoKi

The motion examples in `integrations/motion/pyroki_snippets/` come from
CaP-X's collection of [PyRoKi](https://github.com/chungmin99/pyroki)
examples. The tested library revision is
`95afccc22658c461ab1042a048ae4e9c24bc2a47`.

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

## Installed simulators and data

The [setup guide](docs/benchmarks.md) uses two MIT-licensed Robosuite forks
([cube tasks](https://github.com/uynitsuj/robosuite/tree/97292732ed909ac3ae116579fb768607034a4dbd)
and [LIBERO](https://github.com/Max-Fu/robosuite/tree/a498b087d4bc5a3981e3d27030d09bc537a537f3)).
The preparation script keeps the MIT notice from
[LIBERO-PRO](https://github.com/uynitsuj/LIBERO-PRO/tree/5368540790fde9a18584d64105ec5ac16d8926bd)
and the Apache-2.0 notice from the
[Panda description](https://github.com/Gepetto/example-robot-data/tree/d0d9098d752014aec3725b07766962acf06c5418/robots/panda_description).
Check the applicable upstream terms before redistributing individual meshes,
datasets or model weights.
