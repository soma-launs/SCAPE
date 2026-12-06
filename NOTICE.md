# Licenses and notices

## SCAPE material

The SCAPE authors license their original contributions in this repository, including the implementation, the bundled evaluation records, and the Arcade Hall and Square in the Rain example worlds and images, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) to the extent they hold the relevant rights. See [LICENSE.txt](LICENSE.txt) for the license text and [CITATION.cff](CITATION.cff) for attribution to the SCAPE authors. Third-party materials retain the terms described below.

## LingBot-World 2.0

Robbyant Team, *Infinite Worlds with Versatile Interactions*. [Paper](https://arxiv.org/abs/2607.07534) · [Upstream source at a3bd3c9](https://github.com/Robbyant/lingbot-world-v2/commit/a3bd3c96416c77b5a5431a92c14da3c7b30d4cc7)

This repository includes LingBot's inference code (`wan/` and `generate.py`), dependency list and original playback inputs (`examples/03/`). SCAPE adapted the inference code for browser streaming, camera input and tilt calibration, scene transitions with image anchors and cache resets, and single-GPU inference with FP8 and a lightweight decoder. The original LingBot material and SCAPE adaptations to it are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [the original license text](LICENSE.txt) for the terms and disclaimer.

## Wan and Diffusers

LingBot builds on [Wan2.2](https://github.com/Wan-Video/Wan2.2). Copyright 2024–2025 The Alibaba Wan Team Authors. The inherited Wan code has its upstream [Apache 2.0 license](licenses/Apache-2.0.txt). LingBot's adaptations are subject to the LingBot terms above.

The inherited schedulers in [fm_solvers.py](wan/utils/fm_solvers.py) and [fm_solvers_unipc.py](wan/utils/fm_solvers_unipc.py) are adapted from Hugging Face Diffusers for flow matching. Copyright 2024 TSAIL Team and The HuggingFace Team. The upstream files are licensed under [Apache 2.0](licenses/Apache-2.0.txt). [DPM-Solver](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_dpmsolver_multistep.py) · [UniPC](https://github.com/huggingface/diffusers/blob/v0.31.0/src/diffusers/schedulers/scheduling_unipc_multistep.py)

## FlashDreams and TAEHV

[The decoder port](wan/modules/taehv.py) adapts the Apache 2.0 [TAEHV implementation from NVIDIA FlashDreams](https://github.com/NVIDIA/flashdreams/blob/537f89a7b592c848c69c49141979b28942d829ff/flashdreams/flashdreams/recipes/taehv/impl.py). Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. SCAPE trimmed it to eager decoding and remapped the LightTAE checkpoint. See [Apache 2.0](licenses/Apache-2.0.txt) and the [FlashDreams NOTICE](https://github.com/NVIDIA/flashdreams/blob/main/NOTICE).

The underlying [TAEHV project](https://github.com/madebyollin/taehv) is by Ollin Boer Bohan and is available under the [MIT license](licenses/TAEHV-MIT.txt).

## Model checkpoints

The demo downloads checkpoints separately. The [Robbyant LingBot-World 2.0 14B checkpoint](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast) is listed as CC BY-NC-SA 4.0. The [LightX2V Autoencoders repository](https://huggingface.co/lightx2v/Autoencoders), which provides the LightTAE checkpoint, lists Apache 2.0. See each provider's model card for its terms.
