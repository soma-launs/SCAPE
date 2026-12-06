# Reproduction notes

## Code and data

| Paper step | Implementation |
| --- | --- |
| Story graph and scene images | [Graph generation](../scape_story/graph_generation.py), [world authoring](../scape_gateway/authoring.py) |
| Edge validation and cue staging | [Controller](../scape_story/controller.py), [cue authoring](../scape_gateway/lead_ins.py), [world conversion](../scape_gateway/worlds.py) |
| Branch choice and separate arrival check | [Arrival gate](../scape_gateway/arrival.py), [landmark prompts](../scape_gateway/landmarks.py) |
| Baseline routing | [Directors](../scape_gateway/qwen.py), [director with landmarks](../scape_gateway/landmark_director.py) |
| Streaming and transition application | [WASD server](../wasd_server.py), [causal generator](../wan/image2video.py) |
| Scripted inputs and judge prompts | [Linear runner](deployed_transition_study/run_matrix.py), [branch runner](branch_study/run_forks.py), [position judge](observer_v3_study/judge3.py) |

The data directories contain the world indexes, client chunk times and scene IDs, transition events, packet keys, and judge verdicts needed to re-score the published outcomes. The linear cohorts share the same 32 worlds and 65 edges per repetition. The branching index records the excluded world and the left and right yaw tapes for the remaining 15. The landmark-informed controller uses one linear repetition and both tapes for each branching world. The [offline script](reproduce.sh) checks the required inputs before scoring temporary copies.

The included records support recomputing outcomes from saved judgments. A fresh run requires original scene exports and cues, a Linux/CUDA runtime with model weights, live model endpoints, and freshly recorded frames for blinded judging. The full image and video archive and historical provider request logs are outside this export. Arcade Hall and Square in the Rain illustrate the two graph shapes.

## Historical configuration

The linear study started from controller commit `54c1744`, used the V1.1 checker and probability variant in `7b834a9`, and added the generative checker in `7c2e4f9`. The branching controller used `43db73f`, with additional controls in `50e626f`. The landmark-informed comparison used gateway code equivalent to `914d356`. This repository is a source snapshot of `3a935a3e5623de012cc6f8a779d161c8a3ce6642` plus release packaging. The two demo worlds come from `f03e4f64b1d27d30548342262ac1441ce7b8609a`. These source commits belong to the original LAUNS development repository.

The GPU release recorded for the studies was `20261006T112206Z-300`. The paper reports LingBot-World 2.0 14B causal, 832 × 480, four latent frames per chunk, three denoising steps plus a cache update, FP8 linear layers, LightTAE, and an 18-latent-frame context with six anchored frames. Sessions run for 240 seconds. Linear input holds forward. Branching input first turns toward the assigned exit, then holds forward. Sessions that stop before 235 seconds are rerun.

| Controller | Director option |
| --- | --- |
| SCAPE (DEC) | `arrival:perplexity/pplx-decider-v1.1-27b` |
| Timer (CLK) | `clock:20:40` |
| Director only (OBS) | `qwen.qwen3-vl-235b-a22b` |
| Director with landmarks (LMD) | `landmark-director` |
| SCAPE without check (HED) | `choose:perplexity/pplx-decider-v1.1-27b` |
| Threshold variant (D35) | `arrival:perplexity/pplx-decider-v1.1-27b@0.35` |
| Generative checker variant (GFL) | `arrival:llm:google/gemini-3.8-flash` |

For gateway sessions, enable these choices with individual `--director-option` flags on `python -m scape_gateway`. The historical runner operates on a configured gateway and its world exports. The demo relay accepts one of the same options with `--director`.

The reported comparisons use the majority of three judges and pair outcomes by world, averaging its two repetitions or two turns. Timer estimates at alternative cutoffs are computed from the saved SCAPE trajectories.
