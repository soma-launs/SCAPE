# Live browser demo

The demo uses the LingBot-World 2.0 code and checkpoint under [CC BY-NC-SA 4.0](LICENSE.txt). See the [third-party notices](NOTICE.md) for the decoder and checkpoint terms.

Run from the repository root on a Linux CUDA host. The paper used one H100 80 GB. Have Python 3.12, FFmpeg, a CUDA-enabled PyTorch installation, and compatible FlashAttention and TorchAO. For the historical runtime, use PyTorch 2.9.1 with CUDA 12.8, TorchAO 0.15.0, and FlashAttention 2.8.3.

```sh
python -m pip install -r requirements.txt 'torchao==0.15.0' huggingface_hub
hf download robbyant/lingbot-world-v2-14b-causal-fast --local-dir weights/lingbot
hf download lightx2v/Autoencoders lighttaew2_1.pth --local-dir weights/lingbot
```

Set `OPENROUTER_API_KEY` and configure AWS credentials authorized to call `qwen.qwen3-vl-235b-a22b` in Bedrock's `us-east-1` region. Run the two commands below in terminals on the same host, with the same relay token in each. The launcher defaults to the paper's Perplexity Decider V1.1 model ID. If that ID is unavailable through your provider, use `--director arrival:llm:<openrouter-model>` with an available vision-language model. This substitutes the arrival checker.

```sh
# Terminal 1. Enter the printed local token into Terminal 2.
export LINGBOT_QWEN_PROXY_TOKEN="$(openssl rand -hex 32)"
printf '%s\n' "$LINGBOT_QWEN_PROXY_TOKEN"
python -m scripts.play_demo examples/arcade-hall.json output/arcade
```

```sh
# Terminal 2 (bash). Paste the local token from Terminal 1.
read -rs LINGBOT_QWEN_PROXY_TOKEN
export LINGBOT_QWEN_PROXY_TOKEN
python wasd_server.py --host 127.0.0.1 --port 8090 \
  --ckpt_dir weights/lingbot --action_path examples/03 --size '480*832' \
  --chunk_size 4 --timesteps_index 0,250,750 --local_attn_size 18 --sink_size 6 \
  --fp8_linear --taehv --compile \
  --story-graph output/arcade/graph.json --image output/arcade/entry.png \
  --record-root output/recordings \
  --qwen-director --qwen-proxy-url http://127.0.0.1:18091 \
  --qwen-keyframes 3 --qwen-min-interval-seconds 2 --qwen-read-timeout-seconds 30 \
  --qwen-idle-advance-seconds 20 --qwen-min-scene-seconds 5 \
  --qwen-linear-advance-seconds 45 --qwen-max-calls 150
```

Open `http://127.0.0.1:8090` on the GPU host or forward port 8090 over SSH. Click the player and use the mouse and WASD. Follow the neon rocket archway in Arcade Hall. For a fork, restart both processes with `examples/square-in-the-rain.json` and a fresh bundle directory. Turn toward the glass cinema entrance or the brick archway before walking forward. The relay keeps one play's controller state per process. Restart both processes with a fresh bundle path for another independent play.

The launcher uses bundled key images and the runtime's template cues. The full paper evaluation used generated cues and fixed input tapes. See the [research configuration](research/README.md) for the five controller options and run inputs.

You can validate the exported world and prepare its graph and images locally with `python -m pip install -r requirements-analysis.txt aiohttp` and `python -m scripts.play_demo examples/arcade-hall.json output/arcade --prepare-only`.
