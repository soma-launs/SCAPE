# SCAPE

Research implementation of [*SCAPE: Condition-Checked Story Graphs for Interactive Video World Models*](https://arxiv.org/abs/2611.40523) (ICCE 2027).

[Recompute results](#recompute-the-paper-results) · [Replay the controller](#try-the-controller) · [Citation](#citation)

SCAPE turns a short story into a graph of scenes with starting images and visible landmarks. During play, the controller stages cues to bring a landmark into view and uses the video to choose an edge at a fork. It switches scenes when two consecutive checks confirm arrival at the landmark. LingBot-World 2.0 generates the video from player input.

## Example worlds

Starting images from two worlds used in the evaluation. Each world export contains its story graph and scene images.

| [Arcade Hall](examples/arcade-hall.json) · Linear | [Square in the Rain](examples/square-in-the-rain.json) · Branching |
| --- | --- |
| ![Starting view of Arcade Hall](examples/arcade-hall.jpg) | ![Starting view of Square in the Rain](examples/square-in-the-rain.jpg) |

## Recompute the paper results

Run from the repository root with Python 3.12. The analysis uses the bundled records and runs on CPU without model credentials.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
bash research/reproduce.sh
```

The script checks the saved inputs, then re-scores the two linear repetitions (Table II), the branching study and landmark-informed baseline (Table III), the timer estimates (Table IV), and the arrival-check variant outcomes (Table V).

| Published outcome | SCAPE | Timer | Director only |
| --- | ---: | ---: | ---: |
| Linear transitions made at the landmark | **103/130** | 80/130 | 62/130 |
| Branching sessions that took the player's intended branch at its landmark | **21/30** | — | 5/30 |

The inputs are archived world indexes, per-session transition records and individual verdicts from three judges. These records support the aggregate outcomes reported in the paper. Regenerating the full study and judging the frames again requires the original scene exports and recording archive. See the [reproduction notes](research/README.md) for the historical settings.

## Try the controller

With the same Python environment:

```sh
python scripts/replay_story_director.py examples/director_replay_synthetic.json \
  --chunk-sizes 3 --latency-seconds 0 --output /tmp/scape-replay.json
```

The output records cue staging and a transition from `room` to `hall` at a chunk boundary. The replay runs locally using simulated observations.

## Find the system code

- [Story authoring](scape_gateway/authoring.py) calls the [graph generator](scape_story/graph_generation.py) and generates starting images.
- The [story controller](scape_story/controller.py) applies cues and validates transitions. The [arrival gate](scape_gateway/arrival.py) handles branch selection and the separate visual arrival check.
- The [WASD server](wasd_server.py) streams LingBot video to the browser and applies scene transitions.

## License and credits

The video backbone and base inference code come from [LingBot-World 2.0 by the Robbyant Team](https://github.com/Robbyant/lingbot-world-v2). Please also cite the [LingBot-World 2.0 paper](https://arxiv.org/abs/2607.07534) when using that backbone.

Original SCAPE contributions and LingBot adaptations are shared under [CC BY-NC-SA 4.0](LICENSE.txt), which requires attribution, noncommercial use and the same license when sharing adaptations. See [licenses and notices](NOTICE.md) for the scope of the SCAPE license, the pinned LingBot source, modifications and other third-party terms.

## Citation

If you use SCAPE in your research, please cite the paper.

```bibtex
@misc{lim2026scape,
  title         = {{SCAPE}: Condition-Checked Story Graphs for Interactive Video World Models},
  author        = {Lim, Chanyeong and Lee, Sumin and Lee, Eunji and Lee, Hyuk-Jae and Kim, Nam-Joon},
  year          = {2026},
  eprint        = {2611.40523},
  archivePrefix = {arXiv},
  primaryClass  = {cs.HC},
  url           = {https://arxiv.org/abs/2611.40523}
}
```
