"""Minimal WASD play server for the interactive causal session.

Single file, single client: browser sends held keys + mouse deltas over a
WebSocket; the server integrates them into camera poses (FPSCameraIntegrator),
advances the rollout one chunk at a time (session_step), and streams the
decoded frames back as JPEGs. The browser paces each batch at the measured
production rate so a sub-realtime model does not burst at 16 fps and then
freeze until the next chunk arrives.

Run inside the runtime container (aiohttp + pillow required):

    python wasd_server.py --ckpt_dir /models --image examples/03/image.jpg \
        --action_path examples/03 --local_attn_size 18 --sink_size 6 \
        --fp8_linear --taehv --port 8090

Then tunnel from your laptop (`ssh -L 8090:localhost:8090 ubuntu@<box>`) and
open http://localhost:8090 — click the canvas to lock the mouse, drive with
WASD. The speed/sens sliders are the calibration knobs from camera_input.py.

ponytail: one client, one session, no auth, JSON+base64 frames — this is a
calibration/play harness, not the production server (that lives in
scape-inference-k8s later).
"""
import argparse
import asyncio
import base64
import hmac
import copy
import io
import json
import logging
import math
import os
import queue
import shutil
import sys
import threading
import time
from collections import deque
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from aiohttp import web, WSMsgType
from PIL import Image, ImageOps

import wan
from scape_story import (
    BedrockQwenDirector,
    HttpQwenDirector,
    DirectorFrame,
    QWEN3_VL_MODEL_ID,
    StoryController,
    StoryGraph,
    build_forward_reveal_proposal,
    forward_reveal_threshold,
    lint_story_graph,
    resolve_live_director_decision,
)
from scape_story.recording import DurableSessionRecorder
from scape_story.live_runtime import BoundedYawCarry, LatestChunkSender, ObservationGate
from scape_story.recording_validation import validate_live_recording
from scape_story.rollout_playlist import RolloutPlaylist
from scape_story.scene_bridge import SceneBridgeConfig, SceneBridgeController
from scape_story.generation_idle import resolve_generation_idle
from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
from wan.utils.camera_input import FPSCameraIntegrator, framewise_relative
from wan.utils.resolution import aligned_output_size

HTML = """<!doctype html>
<meta charset="utf-8"><title>lingbot WASD</title>
<style>
 body{margin:0;background:#111;color:#9a9;font:12px monospace;overflow:hidden}
 #hud{position:fixed;top:8px;left:8px;white-space:pre-wrap;pointer-events:none;
      max-width:min(760px,72vw);padding:10px 12px;border-radius:7px;
      background:#07100ddd;text-shadow:0 1px 2px #000;line-height:1.35}
 #panel{position:fixed;top:8px;right:8px;text-align:right}
 #pad{position:fixed;left:20px;bottom:20px;display:grid;
      grid-template-columns:52px 52px 52px;gap:6px;z-index:2}
 #pad button{width:52px;height:52px;border:1px solid #9a9;border-radius:8px;
             background:#111b;color:#cfc;font:bold 18px monospace}
 #pad button[data-key=w]{grid-column:2}
 #pad button[data-key=a]{grid-column:1;grid-row:2}
 #pad button[data-key=s]{grid-column:2;grid-row:2}
 #pad button[data-key=d]{grid-column:3;grid-row:2}
 #pad button.active{background:#486c;color:white}
 canvas{display:block;margin:0 auto;height:100vh;image-rendering:auto}
 input[type=range]{width:140px}
</style>
<canvas id="cv" tabindex="0"></canvas>
<div id="hud">connecting...</div>
<div id="panel">
 speed <span id="tspeedval">0.5</span>
 <input id="tspeed" type="range" min="0.01" max="1.0" step="0.01" value="0.5"><br>
 sens <input id="msens" type="range" min="0.01" max="0.2" step="0.01" value="0.04"><br>
 <select id="playback" aria-label="화면 재생 방식">
  <option value="smooth">연속 영상</option>
  <option value="fast">빠른 재생 · 생성 사이 멈춤</option>
 </select>
</div>
<div id="pad">
 <button data-key="w">W</button><button data-key="a">A</button>
 <button data-key="s">S</button><button data-key="d">D</button>
</div>
<script>
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const hud = document.getElementById('hud');
const tspeed = document.getElementById('tspeed');
const tspeedval = document.getElementById('tspeedval');
tspeed.addEventListener('input', () => { tspeedval.textContent = tspeed.value; });
const held = new Set(), pressed = new Set(); let mdx = 0, mdy = 0, resetMouse = false;
const queue = []; let lastMeta = {};
let playbackTimer = null, targetFrameMs = 1000 / 16;
let lastBatchAt = 0, smoothedBatchMs = null;
const pacingSamples = []; let nextFrameAt = 0;
let renderEpoch = 0, inputTimer = null, inputRaf = null;
const playback = document.getElementById('playback');
// e.code, not e.key: Korean/other IMEs remap e.key ('w' -> 'ㅈ') and
// silently kill WASD while the mouse keeps working.
const CODE = {KeyW:'w', KeyA:'a', KeyS:'s', KeyD:'d'};
window.addEventListener('keydown', e => {
  if (CODE[e.code]) {
    e.preventDefault(); held.add(CODE[e.code]); pressed.add(CODE[e.code]);
    sendInput(); }});
window.addEventListener('keyup', e => {
  if (CODE[e.code]) { e.preventDefault(); held.delete(CODE[e.code]); sendInput(); }});
// Alt-tab while holding a key eats the keyup and leaves the camera walking.
function clearInput() {
  held.clear(); pressed.clear(); mdx = 0; mdy = 0;
  resetMouse = true;
  for (const btn of document.querySelectorAll('#pad button')) btn.classList.remove('active');
  sendInput();
}
window.addEventListener('blur', clearInput);
document.addEventListener('pointerlockchange', () => {
  if (document.pointerLockElement !== cv) clearInput();
  else renderHud();
});
cv.addEventListener('click', () => {
  cv.focus();
  const lock = cv.requestPointerLock();
  if (lock && lock.catch) lock.catch(() => {});
});
for (const btn of document.querySelectorAll('#pad button')) {
  const key = btn.dataset.key;
  const down = e => { e.preventDefault(); held.add(key); pressed.add(key);
                      btn.classList.add('active'); sendInput(); };
  const up = e => { e.preventDefault(); held.delete(key);
                    btn.classList.remove('active'); sendInput(); };
  btn.addEventListener('pointerdown', down);
  btn.addEventListener('pointerup', up);
  btn.addEventListener('pointercancel', up);
  btn.addEventListener('pointerleave', up);
}
document.addEventListener('mousemove', e => {
  if (document.pointerLockElement === cv) {
    mdx += e.movementX; mdy += e.movementY;
    if (inputRaf === null) inputRaf = requestAnimationFrame(() => {
      inputRaf = null; sendInput();
    });
  }});
const ws = new WebSocket(`ws://${location.host}/ws`);
ws.onmessage = ev => {
  const m = JSON.parse(ev.data);
  if (m.error) { hud.textContent = 'SERVER ERROR: ' + m.error; return; }
  if (Array.isArray(m.frames) && m.frames.length) {
    const now = performance.now();
    const observedBatchMs = lastBatchAt ? now - lastBatchAt : 0;
    const serverBatchMs = Number(m.chunk_ms) || 0;
    // Arrival-to-arrival time includes JPEG/network overhead and is the best
    // playback clock during continuous generation.  It is not a valid sample
    // after intentional idle generation pauses, however: folding a multi-
    // minute pause into the EWMA can slow resumed playback below 1 fps for
    // many chunks.  Reject implausible arrival gaps and immediately reseed
    // from the server's actual generation time on resume.
    const pausedArrivalGap = observedBatchMs > 0 && serverBatchMs > 0 &&
      observedBatchMs > Math.max(serverBatchMs * 2, serverBatchMs + 1000);
    const batchMs = pausedArrivalGap
      ? serverBatchMs : (observedBatchMs || serverBatchMs);
    if (batchMs > 0) {
      smoothedBatchMs = pausedArrivalGap || smoothedBatchMs === null
        ? batchMs : smoothedBatchMs * 0.8 + batchMs * 0.2;
      pacingSamples.push(batchMs / m.frames.length);
      if (pacingSamples.length > 5) pacingSamples.shift();
      updateFrameInterval();
    }
    lastBatchAt = now;
    lastMeta = m;
    for (const f of m.frames) queue.push(f);
    // Background tabs throttle timers while WebSocket messages keep arriving.
    // Never replay more than the newest complete chunk after the user returns.
    // Keeping that chunk intact is essential: dropping most of its frames
    // creates a short burst followed by a long freeze until the next batch.
    const maxBufferedFrames = Math.max(1, m.frames.length);
    if (queue.length > maxBufferedFrames) {
      queue.splice(0, queue.length - maxBufferedFrames);
    }
    if (playbackTimer === null) drawNext();
  }
};
ws.onclose = () => {
  clearInterval(inputTimer); inputTimer = null;
  if (inputRaf !== null) cancelAnimationFrame(inputRaf);
  inputRaf = null; resetPlayback();
  held.clear(); pressed.clear(); mdx = 0; mdy = 0;
  hud.textContent += '\\n(disconnected — refresh to restart)';
};
ws.onopen = () => { sendInput(); inputTimer = setInterval(sendInput, 50); };
function sendInput() {
  if (ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({keys: [...held], pressed: [...pressed], mdx, mdy,
    reset_mouse: resetMouse,
    tspeed: +tspeed.value,
    msens: +document.getElementById('msens').value,
    buffered: queue.length}));
  pressed.clear(); mdx = 0; mdy = 0; resetMouse = false;
  renderHud();
}
function resetPlayback() {
  if (playbackTimer !== null) clearTimeout(playbackTimer);
  playbackTimer = null; queue.length = 0; renderEpoch++;
  nextFrameAt = performance.now();
}
function updateFrameInterval() {
  const sorted = [...pacingSamples].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length ? (sorted[mid] + sorted[Math.max(0, Math.ceil(sorted.length / 2) - 1)]) / 2 : 1000 / 16;
  // A slow producer can still cause pauses; do not stretch a chunk forever.
  targetFrameMs = playback.value === 'fast' ? 1000 / 16
    : Math.max(1000 / 16, Math.min(250, median));
}
playback.addEventListener('change', () => { updateFrameInterval(); renderHud(); });
document.addEventListener('visibilitychange', () => {
  if (document.hidden) clearInput();
  else if (queue.length) {
    const newest = queue[queue.length - 1];
    resetPlayback(); queue.push(newest); drawNext();
  }
});
function drawNext() {
  playbackTimer = null;
  if (!queue.length) { playbackTimer = null; return; }
  const epoch = renderEpoch;
  const img = new Image();
  const advance = () => {
    if (epoch !== renderEpoch) return;
    renderHud();
    if (queue.length) {
      // Decode time is part of the frame interval, not extra delay per frame.
      nextFrameAt += targetFrameMs;
      playbackTimer = setTimeout(drawNext, Math.max(0, nextFrameAt - performance.now()));
    }
  };
  img.onload = () => {
    // A slow decode from an older batch must never overwrite a newer pose.
    if (epoch !== renderEpoch) return;
    cv.width = img.width; cv.height = img.height;
    ctx.drawImage(img, 0, 0); advance();
  };
  img.onerror = advance;
  img.src = 'data:image/jpeg;base64,' + queue.shift();
}
function renderHud() {
  const generationFps = smoothedBatchMs ? (lastMeta.frames?.length || 0) * 1000 / smoothedBatchMs : 0;
  const story = lastMeta.story || null;
  const director = story && story.director;
  const node = story && story.current_node;
  const metadata = node && node.metadata || {};
  const title = metadata.title_ko || metadata.title || (node && node.id) || '-';
  const goal = metadata.player_goal_ko || metadata.player_goal || '-';
  const flags = story
    ? Object.entries(story.variables || {}).filter(([,v]) => v === true)
        .map(([k]) => k).join(', ') || '-'
    : '-';
  const choices = story
    ? (story.allowed_edges || []).map(e =>
        `${e.id}→${e.target_title_ko || e.target_title || e.target_node_id}`).join(', ') || '-'
    : '-';
  const leadIn = story && story.lead_in;
  const lastDecision = director && director.last_result || null;
  const confidence = lastDecision && lastDecision.qwen_confidence;
  const idleRemaining = director && director.enabled
    ? Math.max(0, director.idle_advance_seconds - director.idle_seconds) : 0;
  const sceneRemaining = director && director.enabled
    ? Math.max(0, director.linear_advance_seconds - director.scene_seconds) : 0;
  const storyLine = story
    ? `\nscene ${story.current_node_id} (${story.revision})  ${title}` +
      `\ngoal ${goal}` +
      `\nflags ${flags}` +
      `\nnext ${choices}` +
      (leadIn
        ? `\nlead-in ${leadIn.edge_id} stage ${leadIn.stage + 1}`
        : `\nlead-in -`) +
      (director && director.enabled
        ? `\nqwen ${lastDecision && lastDecision.qwen_decision || director.last_source || '-'} ` +
          `confidence ${confidence == null ? '-' : Number(confidence).toFixed(2)}  ` +
          `calls ${director.calls}/${director.max_calls}  ` +
          `idle ${director.idle_seconds.toFixed(1)}s ` +
          `(idle fallback ${idleRemaining.toFixed(1)}s, ` +
          `scene cap ${sceneRemaining.toFixed(1)}s)`
        : '')
      + `\nrecord ${story.recording && story.recording.mode || '-'}`
    : '';
  hud.textContent = `chunk ${lastMeta.chunk_id ?? '-'}  ` +
    `dit+dec ${lastMeta.chunk_ms ?? '-'} ms  ` +
    `generation ${generationFps.toFixed(1)} fps  ` +
    `재생 대기 ${Math.round(queue.length * targetFrameMs)} ms (${queue.length} frames)\\n` +
    `keys ${[...held].join('')||'-'}  mouse ${document.pointerLockElement === cv ? 'ON' : 'OFF · 화면 클릭'}  ` +
    `${playback.value === 'fast' ? '빠른 재생 · 다음 생성까지 멈출 수 있음' : '연속 영상'} ` +
    storyLine;
}
</script>"""

log = logging.getLogger("wasd")

# One session owns the GPU at a time. On reconnect the old Player thread can
# still be mid-encode when the new one starts; the shared VAE keeps causal
# feature caches on the module, so two concurrent encodes interleave their
# cache state and die in conv3d ("kernel size can't be greater than input").
GPU_LOCK = threading.Lock()

DEFAULT_LIVE_WIDTH = 832
DEFAULT_LIVE_HEIGHT = 480
LIVE_SPATIAL_QUANTUM = 16
BASELINE_SESSION_WIDTH = 832
BASELINE_SESSION_HEIGHT = 480


def distributed_runtime_from_env(env=None):
    values = os.environ if env is None else env
    rank = int(values.get("RANK", "0"))
    world_size = int(values.get("WORLD_SIZE", "1"))
    local_rank = int(values.get("LOCAL_RANK", "0"))
    if world_size < 1 or not 0 <= rank < world_size or local_rank < 0:
        raise ValueError(
            f"invalid torchrun topology rank={rank} world_size={world_size} "
            f"local_rank={local_rank}"
        )
    return SimpleNamespace(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        enabled=world_size > 1,
        is_main=rank == 0,
    )


class DistributedSessionCoordinator:
    """Rank-0 command stream for one sequence-parallel live session."""

    def __init__(self, dist, device):
        self.dist = dist
        self.device = device
        self.started = False

    def _broadcast(self, command):
        values = [command]
        self.dist.broadcast_object_list(values, src=0, device=self.device)

    def start_session(
        self,
        *,
        prompt,
        image,
        prepared_prompts,
        prepared_anchors=None,
    ):
        self._broadcast({
            "op": "start",
            "prompt": prompt,
            "image": str(image),
            "prepared_prompts": dict(prepared_prompts),
            "prepared_anchors": dict(prepared_anchors or {}),
        })
        self.started = True

    def step(
        self,
        rel,
        prompt_node_id=None,
        anchor_node_id=None,
        reset_visual_kv=False,
        keep_recent_visual_chunks=None,
        keep_latent_reference=False,
        sink_reanchor=False,
    ):
        self._broadcast({
            "op": "step",
            "relative_camera": np.asarray(rel).tolist(),
            "prompt_node_id": prompt_node_id,
            "anchor_node_id": anchor_node_id,
            "reset_visual_kv": bool(reset_visual_kv),
            "keep_recent_visual_chunks": keep_recent_visual_chunks,
            "keep_latent_reference": bool(keep_latent_reference),
            "sink_reanchor": bool(sink_reanchor),
        })

    def stop_session(self):
        if self.started:
            self._broadcast({"op": "stop"})
            self.started = False


def run_distributed_worker(pipe, args, dist, distributed):
    """Run rank>0 as a deterministic mirror of rank 0's live session."""

    device = torch.device("cuda", distributed.local_rank)
    log.info("distributed worker rank %d ready", distributed.rank)
    while True:
        values = [None]
        dist.broadcast_object_list(values, src=0, device=device)
        command = values[0]
        if command.get("op") == "shutdown":
            return
        if command.get("op") != "start":
            raise RuntimeError(f"worker expected start, got {command!r}")
        prompt = command["prompt"]
        session = make_session(
            pipe,
            args,
            prompt=prompt,
            image=command["image"],
        )
        prepared_prompts = {
            node_id: pipe.session_prepare_prompt(session, node_prompt)
            for node_id, node_prompt in command["prepared_prompts"].items()
        }
        prepared_anchors = {}
        for node_id, anchor_path in command.get("prepared_anchors", {}).items():
            with Image.open(anchor_path) as source:
                anchor_image = source.convert("RGB")
            prepared_anchors[node_id] = pipe.session_prepare_image_anchor(
                session,
                anchor_image,
            )
        while True:
            values = [None]
            dist.broadcast_object_list(values, src=0, device=device)
            command = values[0]
            op = command.get("op")
            if op == "stop":
                del session
                torch.cuda.empty_cache()
                break
            if op != "step":
                raise RuntimeError(f"worker expected step/stop, got {command!r}")
            keep_recent_visual_chunks = command.get("keep_recent_visual_chunks")
            if keep_recent_visual_chunks is not None:
                pipe.session_keep_recent_visual_kv(
                    session,
                    keep_chunks=int(keep_recent_visual_chunks),
                    keep_latent_reference=bool(
                        command.get("keep_latent_reference")),
                )
            prompt_node_id = command.get("prompt_node_id")
            if prompt_node_id is not None:
                try:
                    prepared = prepared_prompts[prompt_node_id]
                except KeyError as exc:
                    raise RuntimeError(
                        f"rank 0 requested unknown prompt node {prompt_node_id}"
                    ) from exc
                pipe.session_apply_prepared_prompt(session, prepared)
            anchor_node_id = command.get("anchor_node_id")
            if anchor_node_id is not None:
                try:
                    anchor = prepared_anchors[anchor_node_id]
                except KeyError as exc:
                    raise RuntimeError(
                        f"rank 0 requested unknown anchor node {anchor_node_id}"
                    ) from exc
                pipe.session_queue_image_anchor(
                    session,
                    anchor,
                    reset_visual_kv=bool(command.get("reset_visual_kv")),
                )
            if command.get("sink_reanchor"):
                pipe.session_reanchor_sink(session)
            rel = torch.as_tensor(
                command["relative_camera"],
                dtype=torch.float32,
                device=pipe.device,
            )
            frames = pipe.session_step(
                session,
                pipe.session_plucker(session, rel),
            )
            del frames


def preencode_story_prompts(pipe, graph):
    """T5-encode every authored prompt of a graph into the pipe's cache.

    Node prompts and lead-in cues are the only prompts a session can apply
    (the director selects edges, never raw text), so encoding them once at
    startup makes each connection's StoryController.bind_session a cache hit
    instead of per-connection T5 work.
    """
    prompts = [graph.conditioned_prompt(node) for node in graph.nodes.values()]
    for edge in graph.edges.values():
        if edge.lead_in is not None:
            prompts += [graph.lead_in_prompt(edge, i)
                        for i in range(len(edge.lead_in.prompts))]
    started = time.perf_counter()
    for prompt in dict.fromkeys(prompts):
        pipe._encode_prompt(prompt, offload_model=False)
    log.info("pre-encoded %d story prompts in %.2fs",
             len(set(prompts)), time.perf_counter() - started)


def log_compile_stats(label):
    """One line of torch.compile cache/compile counters for startup tuning.

    fxgraph_cache_miss > 0 on a warm Inductor cache means a graph was
    compiled again; the per-phase times show where warmup time goes.
    """
    try:
        from torch._dynamo.utils import compile_times, counters
    except ImportError:
        return
    keep = ("inductor", "aot_autograd", "stats", "recompiles", "graph_break")
    summary = {
        k: {n: v for n, v in counters[k].items()
            if "cache" in n or k != "inductor" or n in ("async_compile_cache_miss",)}
        for k in keep if k in counters
    }
    log.info("compile stats %s: %s", label, json.dumps(summary, default=str))
    try:
        log.info("compile times %s:\n%s", label,
                 compile_times(repr="str", aggregate=True))
    except Exception:  # noqa: BLE001 - diagnostics only
        pass


def story_initial_image(args):
    """Use the initial scene's authored anchor as the session image."""

    graph = getattr(args, "story_graph_model", None)
    if graph is not None:
        initial = graph.nodes[graph.initial_node_id]
        anchor = graph.anchor_file(initial)
        if anchor is not None:
            return str(anchor)
    return str(args.image)


def story_anchor_catalog(graph):
    """Return only runtime-injectable anchors for distributed workers."""

    if graph is None:
        return {}
    return {
        node_id: str(anchor)
        for node_id in graph.runtime_anchor_node_ids()
        for node in (graph.nodes[node_id],)
        if (anchor := graph.anchor_file(node)) is not None
    }


def predict_session_shape(source_width, source_height, max_area):
    """Mirror Wan's exact integer /16 geometry without a GPU."""

    for value, name in (
        (source_width, "source_width"),
        (source_height, "source_height"),
        (max_area, "max_area"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    return aligned_output_size(
        source_width,
        source_height,
        max_area,
        width_alignment=LIVE_SPATIAL_QUANTUM,
        height_alignment=LIVE_SPATIAL_QUANTUM,
    )


def requested_input_geometry(args):
    """Return the crop contract and predicted Wan session dimensions."""

    max_area = MAX_AREA_CONFIGS[args.size]
    predicted_width, predicted_height = predict_session_shape(
        args.crop_width,
        args.crop_height,
        max_area,
    )
    return {
        "resize_mode": "center_crop_bicubic",
        "requested_width": args.crop_width,
        "requested_height": args.crop_height,
        "requested_aspect_ratio": round(args.crop_width / args.crop_height, 8),
        "max_area_key": args.size,
        "max_area": max_area,
        "predicted_session_width": predicted_width,
        "predicted_session_height": predicted_height,
    }


def validate_requested_input_geometry(args):
    """Fail before model loading unless this is the known baseline shape."""

    geometry = requested_input_geometry(args)
    predicted = (
        geometry["predicted_session_width"],
        geometry["predicted_session_height"],
    )
    expected = (BASELINE_SESSION_WIDTH, BASELINE_SESSION_HEIGHT)
    if predicted != expected and not args.allow_input_shape_mismatch:
        raise ValueError(
            "live input geometry would not match the established baseline: "
            f"prepared={geometry['requested_width']}x"
            f"{geometry['requested_height']} "
            f"predicted={predicted[0]}x{predicted[1]} size={args.size}; "
            f"expected={expected[0]}x{expected[1]}; choose matching "
            "--size/--crop-width/--crop-height or pass "
            "--allow-input-shape-mismatch for an intentional A/B run"
        )
    return geometry


def describe_story_anchors(
    graph,
    *,
    reference_width,
    reference_height,
    session_width,
    session_height,
):
    """Record source and prepared geometry for every authored scene anchor."""

    if graph is None:
        return []
    result = []
    for node in graph.nodes.values():
        anchor = graph.anchor_file(node)
        if anchor is None:
            continue
        with Image.open(anchor) as source:
            source_size = list(source.size)
        result.append({
            "node_id": node.id,
            "path": str(anchor),
            "source_size": source_size,
            "reference_input_size": [reference_width, reference_height],
            "encoded_session_size": [session_width, session_height],
            "resize_mode": "center_crop_bicubic",
        })
    return result


_CAMERA_TILT = {"loaded": False, "estimator": None, "lock": threading.Lock()}


def camera_tilt_estimator(device):
    """The process-wide camera tilt estimator, loaded once; None when
    GeoCalib is not installed or LINGBOT_CAMERA_TILT=0. Startup loads it on
    a side thread while the pipeline warms up; callers wait on the lock."""
    with _CAMERA_TILT["lock"]:
        if not _CAMERA_TILT["loaded"]:
            from wan.utils.camera_tilt import load_estimator

            _CAMERA_TILT["estimator"] = load_estimator(device)
            _CAMERA_TILT["loaded"] = True
        return _CAMERA_TILT["estimator"]


def scene_camera_tilts(device, focal, size, graph, start_image):
    """How far each picture's camera looks up or down: {"start": ...} plus
    one entry per story node with a key image. Each value is
    CameraTiltEstimator.base_pitch's dict; {} when estimation is off.

    FPSCameraIntegrator needs the tilt of whatever picture the rollout
    continues from (base_pitch), or turning rolls the horizon and walking
    follows the optical axis instead of the ground. focal is the world
    model's focal length in pixels for pictures of `size` (width, height).
    Estimates are cached per file, so the startup call (warm_camera_tilts)
    leaves a session nothing to compute.
    """
    estimator = camera_tilt_estimator(device)
    if estimator is None:
        return {}
    try:
        tilts = {"start": estimator.base_pitch(start_image, focal, size)}
        if graph is not None:
            for node_id in graph.runtime_anchor_node_ids():
                anchor = graph.anchor_file(graph.nodes[node_id])
                if anchor is not None:
                    tilts[node_id] = estimator.base_pitch(anchor, focal, size)
    except Exception:  # noqa: BLE001 - play level rather than fail the session
        log.exception("camera tilt estimation failed; treating every picture as level")
        return {}
    return tilts


def warm_camera_tilts(device, args):
    """Load the estimator and estimate this server's pictures while the
    pipeline warms up, so the first session does not wait for either."""
    try:
        focal = float(np.load(f"{args.action_path}/intrinsics.npy")[0][1]) * args.crop_height / 480
        scene_camera_tilts(device, focal, (args.crop_width, args.crop_height),
                           getattr(args, "story_graph_model", None), story_initial_image(args))
    except Exception:  # noqa: BLE001 - optional; sessions estimate again and log
        log.exception("camera tilt warm-up failed")


def make_session(pipe, args, *, prompt=None, image=None):
    image_path = str(image or story_initial_image(args))
    with Image.open(image_path) as source:
        source_size = list(source.size)
        img = ImageOps.fit(
            source.convert("RGB"),
            (args.crop_width, args.crop_height),
            method=Image.Resampling.BICUBIC,
            centering=(0.5, 0.5),
        )
    intr = np.load(f"{args.action_path}/intrinsics.npy")
    session = pipe.begin_causal_session(
        prompt or args.prompt, img, intrinsics=intr, chunk_size=args.chunk_size,
        max_area=MAX_AREA_CONFIGS[args.size],
        timesteps_index=[int(i) for i in args.timesteps_index.split(",")],
        shift=args.sample_shift, seed=args.base_seed, offload_model=False,
        max_attention_size=args.max_attention_size,
        skip_cache_update=args.skip_cache_update)
    requested = (args.crop_width, args.crop_height)
    geometry = requested_input_geometry(args)
    predicted = (
        geometry["predicted_session_width"],
        geometry["predicted_session_height"],
    )
    actual = (int(session.w), int(session.h))
    if actual != predicted:
        message = (
            "live session shape mismatch after begin_causal_session: "
            f"prepared={requested[0]}x{requested[1]} "
            f"predicted={predicted[0]}x{predicted[1]} "
            f"actual={actual[0]}x{actual[1]} source={source_size[0]}x"
            f"{source_size[1]} size={args.size}"
        )
        if not args.allow_input_shape_mismatch:
            raise RuntimeError(message)
        log.warning("%s (allowed by explicit override)", message)
    session.input_geometry = {
        **geometry,
        "image_path": image_path,
        "source_size": source_size,
        "prepared_size": list(img.size),
        "actual_session_width": actual[0],
        "actual_session_height": actual[1],
    }
    return session


def args_for_rollout_scenario(args, scenario):
    """Create session-local args while retaining the loaded model process."""

    scenario_args = copy.copy(args)
    scenario_args.story_graph = str(scenario.story_graph_path)
    scenario_args.story_graph_model = scenario.graph
    scenario_args.image = str(scenario.image_path)
    scenario_args.rollout_scenario_id = scenario.id
    scenario_args.rollout_playlist_id = args.rollout_playlist_model.id
    scenario_args.record_root = str(Path(args.record_root).resolve() / scenario.id)
    return scenario_args


def make_scene_bridge(args):
    config = getattr(args, "scene_bridge_model", None)
    if config is None:
        return None
    return SceneBridgeController(
        config, graph=args.story_graph_model, prompt=args.prompt,
    )


class Player:
    """One live session: input state (written by the WS handler) + the
    blocking generation loop (runs in a worker thread)."""

    def __init__(self, pipe, args, loop, coordinator=None):
        self.pipe = pipe
        self.args = args
        self.loop = loop            # asyncio loop, for send-backs
        self.coordinator = coordinator
        self.ws = None
        self.lock = threading.Lock()
        self.keys = set()
        # Key presses shorter than one GPU chunk used to disappear when the
        # key was released before drain_input(). Keep a one-shot union so the
        # next chunk observes taps as well as currently held keys.
        self.pressed = set()
        self.mdx = 0.0
        self.mdy = 0.0
        self.mouse_reset_pending = False
        self.tspeed = None
        self.msens = None
        self.buffered = 0
        # Client input sequence: the newest one received, and the newest one a
        # chunk consumed (echoed with that chunk so the browser can measure
        # input-to-screen latency).
        self.input_seq = 0
        self.consumed_input_seq = 0
        self.stop = threading.Event()
        self.generation_done = threading.Event()
        self.run_error = None
        self.scene_bridge = make_scene_bridge(args)
        self.recorder = None
        self.record_log_handler = None
        if args.record_root is not None:
            self.recorder = DurableSessionRecorder(
                args.record_root,
                fps=args.record_fps,
                write_video=not args.record_raw_only,
                metadata={
                    "rollout_playlist_id": getattr(
                        args, "rollout_playlist_id", None
                    ),
                    "rollout_scenario_id": getattr(
                        args, "rollout_scenario_id", None
                    ),
                    "story_graph": args.story_graph,
                    "story_id": (
                        args.story_graph_model.story_id
                        if args.story_graph_model is not None else None
                    ),
                    "image": story_initial_image(args),
                    "input_geometry": requested_input_geometry(args),
                    "story_anchors": describe_story_anchors(
                        args.story_graph_model,
                        reference_width=args.crop_width,
                        reference_height=args.crop_height,
                        session_width=requested_input_geometry(args)[
                            "predicted_session_width"
                        ],
                        session_height=requested_input_geometry(args)[
                            "predicted_session_height"
                        ],
                    ),
                    "size": args.size,
                    "chunk_size": args.chunk_size,
                    "timesteps_index": args.timesteps_index,
                    "base_seed": args.base_seed,
                    "scene_bridge": (
                        self.scene_bridge.config.to_dict()
                        if self.scene_bridge is not None else None
                    ),
                    "sample_shift": args.sample_shift,
                    "skip_cache_update": args.skip_cache_update,
                    "sink_reanchor": not args.no_sink_reanchor,
                    "reanchor_lead_in": args.reanchor_lead_in,
                    "local_attn_size": args.local_attn_size,
                    "sink_size": args.sink_size,
                    "fp8_linear": args.fp8_linear,
                    "compile": args.compile,
                    "taehv": args.taehv,
                    "max_proposal_age_chunks": args.max_proposal_age_chunks,
                    "qwen_enabled": args.qwen_director,
                    "qwen_model_id": args.qwen_model_id,
                    "qwen_idle_advance_seconds": args.qwen_idle_advance_seconds,
                    "qwen_min_scene_seconds": args.qwen_min_scene_seconds,
                    "qwen_linear_advance_seconds": args.qwen_linear_advance_seconds,
                    "qwen_static_heartbeat_seconds": args.qwen_static_heartbeat_seconds,
                    "yaw_carry": not args.no_yaw_carry,
                    "qwen_final_lead_in_recheck_chunks": (
                        args.qwen_final_lead_in_recheck_chunks
                    ),
                    "qwen_final_lead_in_recheck_keyframes": (
                        args.qwen_final_lead_in_recheck_keyframes
                    ),
                    "qwen_allow_linear_anchor_timeout": (
                        args.qwen_allow_linear_anchor_timeout
                    ),
                    "story_keep_recent_chunks": args.story_keep_recent_chunks,
                    "distributed_world_size": args.distributed_world_size,
                    "recording_mode": (
                        "raw_frames_only" if args.record_raw_only else "raw_plus_mp4"
                    ),
                },
            )
            self.record_log_handler = logging.FileHandler(
                self.recorder.server_log_path,
                encoding="utf-8",
            )
            self.record_log_handler.setFormatter(logging.Formatter(
                "[%(asctime)s] %(levelname)s: %(message)s"
            ))
            log.addHandler(self.record_log_handler)
        self.story = (StoryController(
                          args.story_graph_model,
                          max_proposal_age_chunks=args.max_proposal_age_chunks,
                          sink_reanchor=not args.no_sink_reanchor,
                          reanchor_lead_in=args.reanchor_lead_in,
                          prompt_keep_recent_chunks=args.story_keep_recent_chunks,
                          lead_in_pressure_interval_chunks=(
                              args.story_lead_in_pressure_interval_chunks
                          ))
                      if args.story_graph_model is not None else None)
        self.story_director = (
            args.story_director_factory(
                self.recorder.record_qwen if self.recorder is not None else None
            )
            if self.story is not None and args.story_director_factory is not None
            else None
        )
        self.forward_chunks = 0
        self.forward_trigger_node_id = None
        self.forward_reveal_submitted = False
        self.forward_reveal_request_id = None
        self.forward_reveal_edge_id = None
        self.forward_lead_in_started_chunk = None
        self.last_user_activity = time.monotonic()
        self.scene_started_at = self.last_user_activity
        self.recent_actions = deque(maxlen=8)
        self.director_lock = threading.RLock()
        self.director_frames = deque(maxlen=args.qwen_keyframes)
        self.director_frame_node_id = None
        # Every prompt/anchor conditioning change begins a new visual evidence
        # epoch. Frames queued by the async sender under the previous prompt or
        # before an anchor injection must never be mixed with new evidence.
        self.director_observation_epoch = 0
        self.director_in_flight = False
        self.director_pending_node_id = None
        self.director_pending_request_id = None
        self.director_no_event_context = None
        self.director_last_started = 0.0
        self.director_calls = 0
        self.director_last_result = None
        self.observation_gate = ObservationGate(
            max_silence=args.qwen_static_heartbeat_seconds,
        )
        self.latest_completed_chunk_id = -1
        # GPU loop hands raw frames to a sender thread here, so JPEG
        # encode (+~0.2 s/chunk on CPU) overlaps the next chunk's DiT work.
        self.outq = queue.Queue(maxsize=3)
        self.frame_sender = LatestChunkSender(
            loop, self._send_frames, self._sender_failed,
        )
        self.generation_wake = threading.Event()
        self.generation_paused = False
        self.generation_pause_reason = None
        self.generation_paused_at = None

    def update_input(self, msg):
        if msg.get("type") == "director_proposal":
            if self.recorder is not None:
                self.recorder.record_input(msg)
            return self.submit_director_proposal(msg.get("proposal"))

        import math

        # Python's JSON decoder accepts NaN/Infinity. Keep those out of both
        # camera state and durable JSONL, including otherwise ignored fields.
        try:
            json.dumps(msg, allow_nan=False)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("input must contain only finite JSON values") from exc

        def key_set(name):
            values = msg.get(name, [])
            if not isinstance(values, list) or any(
                not isinstance(value, str) for value in values
            ):
                raise ValueError(f"{name} must be an array of strings")
            return set(values)

        def finite_number(name, default):
            value = msg.get(name, default)
            if value is None and default is None:
                return None
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise ValueError(f"{name} must be a finite number")
            try:
                value = float(value)
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be a finite number") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            return value

        keys, pressed = key_set("keys"), key_set("pressed")
        reset_mouse = msg.get("reset_mouse", False)
        if not isinstance(reset_mouse, bool):
            raise ValueError("reset_mouse must be a boolean")
        mdx, mdy = finite_number("mdx", 0.0), finite_number("mdy", 0.0)
        tspeed, msens = finite_number("tspeed", None), finite_number("msens", None)
        # Translation is written into the camera's float32 target/velocity.
        # A finite Python float may still become infinity at that boundary.
        if tspeed is not None and abs(tspeed) > float.fromhex("0x1.fffffep+127"):
            raise ValueError("tspeed must fit in a finite float32 camera value")
        try:
            # Preserve the existing int conversion for telemetry, including
            # numeric strings. Do not let its failure partially apply input.
            buffered = int(msg.get("buffered", 0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("buffered must be convertible to an integer") from exc
        seq = msg.get("seq", 0)
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError("seq must be a non-negative integer")
        active = bool(keys or pressed or mdx or mdy)
        action = "keys:" + "".join(sorted(keys | pressed))
        if mdx or mdy:
            action += f" mouse:{mdx:.1f},{mdy:.1f}"
        with self.lock:
            next_mdx = (0.0 if reset_mouse else self.mdx) + mdx
            next_mdy = (0.0 if reset_mouse else self.mdy) + mdy
            if not math.isfinite(next_mdx) or not math.isfinite(next_mdy):
                raise ValueError("accumulated mouse deltas must remain finite")
            # Recorder methods never acquire the Player lock. Record only a
            # fully validated input, before committing its state atomically.
            if self.recorder is not None:
                self.recorder.record_input(msg)
            self.keys = keys
            if reset_mouse:
                self.mouse_reset_pending = True
                self.pressed.clear()
            self.pressed.update(pressed)
            self.mdx, self.mdy = next_mdx, next_mdy
            self.tspeed, self.msens = tspeed, msens
            self.buffered = buffered
            self.input_seq = max(getattr(self, "input_seq", 0), seq)
            if active:
                self.last_user_activity = time.monotonic()
                if not self.recent_actions or self.recent_actions[-1] != action:
                    self.recent_actions.append(action)
        if active:
            generation_wake = getattr(self, "generation_wake", None)
            if generation_wake is not None:
                generation_wake.set()

    def submit_director_proposal(self, proposal):
        if self.story is None:
            raise RuntimeError("server was started without --story-graph")
        with self.director_lock:
            result = self.story.submit(proposal)
            self._note_evicted_story_request(result.dropped_request_id)
        # A paused generation thread must reach the next chunk boundary to
        # validate and, if accepted, materialize this control.
        generation_wake = getattr(self, "generation_wake", None)
        if generation_wake is not None:
            generation_wake.set()
        return result

    def _clear_forward_reveal(self):
        # Caller holds director_lock. Keep movement progress so a rejected or
        # expired cue can be retried while the player is still moving forward.
        self.forward_reveal_submitted = False
        self.forward_reveal_request_id = None
        self.forward_reveal_edge_id = None
        self.forward_lead_in_started_chunk = None

    def _note_evicted_story_request(self, request_id):
        # Both external and Qwen submissions can evict a navigation proposal.
        if request_id is None:
            return
        if request_id == self.director_pending_request_id:
            self.director_pending_node_id = None
            self.director_pending_request_id = None
        if request_id == self.forward_reveal_request_id:
            self._clear_forward_reveal()

    def story_status(self):
        if self.story is None:
            return None
        status = self.story.status()
        status["navigation"] = {
            "consecutive_forward_chunks": self.forward_chunks,
            "reveal_submitted": self.forward_reveal_submitted,
        }
        status["director"] = self.director_status()
        status["dev"] = self.story_dev_status(status)
        bridge = getattr(self, "scene_bridge", None)
        if bridge is not None:
            status["scene_bridge"] = bridge.status()
        status["observation_epoch"] = self.director_observation_epoch
        status["runtime"] = self.generation_runtime_status()
        status["recording"] = {
            "mode": (
                "raw_frames_only" if self.args.record_raw_only else "raw_plus_mp4"
            ),
            "session_dir": (
                str(self.recorder.session_dir) if self.recorder is not None else None
            ),
        }
        return status

    def story_dev_status(self, status):
        """What the world model is conditioned on and what each exit waits for.

        Only for the browser's dev overlay, which shows the story graph, the
        VLM director and the world model working together.
        """
        try:
            graph = self.story.engine.graph
            catalog = getattr(self, "_dev_prompt_catalog", None)
            if catalog is None:
                catalog = self._dev_prompt_catalog = self.story.distributed_prompt_catalog()
            lead_in = status.get("lead_in")
            key = (
                self.story.lead_in_prompt_key(lead_in["edge_id"], lead_in["stage"])
                if lead_in else status["current_node_id"]
            )
            edges = []
            for edge_id in status.get("allowed_edge_ids", []):
                edge = graph.edges[edge_id]
                edges.append({
                    "id": edge.id,
                    "target": edge.target,
                    "trigger_type": edge.trigger_type,
                    "required_observations": list(edge.required_observations),
                    "min_confidence": edge.min_confidence,
                    "transition_mode": edge.transition_mode.value,
                    "lead_in_prompts": list(edge.lead_in.prompts) if edge.lead_in else [],
                })
            return {"prompt_key": key, "prompt": catalog.get(key), "edges": edges}
        except Exception as exc:  # noqa: BLE001 - telemetry must never break a chunk
            return {"error": f"{type(exc).__name__}: {exc}"}

    def user_idle_seconds(self):
        with self.lock:
            last_activity = self.last_user_activity
        return max(0.0, time.monotonic() - last_activity)

    def scene_elapsed_seconds(self):
        with self.lock:
            scene_started_at = self.scene_started_at
        return max(0.0, time.monotonic() - scene_started_at)

    def reset_user_activity_clock(self):
        """Start idle timing when the prepared session becomes playable."""

        with self.lock:
            now = time.monotonic()
            self.last_user_activity = now
            self.scene_started_at = now
            self.recent_actions.clear()

    def generation_runtime_status(self):
        with self.lock:
            paused = self.generation_paused
            paused_at = self.generation_paused_at
            reason = self.generation_pause_reason
        return {
            "generation_state": "paused" if paused else "active",
            "pause_reason": reason,
            "paused_seconds": (
                max(0.0, time.monotonic() - paused_at)
                if paused and paused_at is not None
                else 0.0
            ),
            "terminal_idle_pause_seconds": getattr(
                self.args, "terminal_idle_pause_seconds", 5.0
            ),
            "nonterminal_idle_pause_seconds": getattr(
                self.args, "nonterminal_idle_pause_seconds", 30.0
            ),
        }

    def _set_generation_pause(self, *, paused, reason, chunk_id, idle_seconds):
        with self.lock:
            changed = paused != self.generation_paused
            if not changed:
                return False
            self.generation_paused = paused
            self.generation_pause_reason = reason if paused else None
            self.generation_paused_at = time.monotonic() if paused else None
        event = {
            "chunk_id": chunk_id,
            "reason": reason,
            "idle_seconds": round(idle_seconds, 3),
            "terminal": not bool(self.story.engine.allowed_edge_ids()),
        }
        kind = "generation_paused" if paused else "generation_resumed"
        if self.recorder is not None:
            self.recorder.record_control(kind, event)
        log.info("%s: %s", kind, event)
        return True

    def director_status(self):
        if self.story_director is None:
            return {"enabled": False}
        with self.director_lock:
            state = {
                "enabled": True,
                "model_id": self.story_director.model_id,
                "in_flight": self.director_in_flight,
                "pending_node_id": self.director_pending_node_id,
                "calls": self.director_calls,
                "max_calls": self.args.qwen_max_calls,
                "idle_advance_seconds": self.args.qwen_idle_advance_seconds,
                "min_scene_seconds": self.args.qwen_min_scene_seconds,
                "linear_advance_seconds": self.args.qwen_linear_advance_seconds,
                "allow_linear_anchor_timeout": (
                    getattr(self.args, "qwen_allow_linear_anchor_timeout", False)
                ),
                "final_lead_in_recheck_chunks": (
                    self.args.qwen_final_lead_in_recheck_chunks
                ),
                "final_lead_in_recheck_keyframes": (
                    self.args.qwen_final_lead_in_recheck_keyframes
                ),
                "observation_epoch": self.director_observation_epoch,
                "last_source": (
                    self.director_last_result.get("source")
                    if self.director_last_result else None
                ),
                "last_result": (
                    dict(self.director_last_result)
                    if self.director_last_result else None
                ),
            }
        state["idle_seconds"] = self.user_idle_seconds()
        state["scene_seconds"] = self.scene_elapsed_seconds()
        return state

    def _record_director_result(self, *, context=None, **values):
        with self.director_lock:
            self.director_no_event_context = (
                context if values.get("source") == "qwen_no_event" else None
            )
            self.director_last_result = {
                "at_monotonic": time.monotonic(),
                **values,
            }
        if self.recorder is not None:
            self.recorder.record_control("director_result", values)

    def schedule_story_observation(self, chunk_id, jpeg_bytes, story):
        """Queue at most one non-blocking Qwen observation from a JPEG chunk."""

        if (
            self.stop.is_set()
            or self.story_director is None
            or not jpeg_bytes
            or not story
        ):
            return False
        node_id = story.get("current_node_id")
        if story.get("scene_settling"):
            return False
        if not node_id or not story.get("allowed_edge_ids"):
            return False
        now = time.monotonic()
        idle_seconds = self.user_idle_seconds()
        scene_seconds = self.scene_elapsed_seconds()
        with self.director_lock:
            current_epoch = getattr(self, "director_observation_epoch", 0)
            frame_epoch = story.get("observation_epoch", current_epoch)
            if frame_epoch != current_epoch:
                # The JPEG sender can lag the GPU loop. Drop source-scene
                # batches that were queued before the latest anchor boundary.
                return False
            if self.director_frame_node_id != node_id:
                self.director_frames.clear()
                self.director_frame_node_id = node_id
            self.director_frames.append(
                DirectorFrame(chunk_id=chunk_id, image_bytes=jpeg_bytes)
            )
            # Keep authored scenes on screen for the configured minimum without
            # spending Bedrock calls on decisions that the host must reject.
            if scene_seconds < self.args.qwen_min_scene_seconds:
                return False
            if self.director_pending_node_id is not None:
                return False
            if self.director_in_flight:
                return False
            reuse_no_event = bool(
                self.director_last_result
                and self.director_last_result.get("source") == "qwen_no_event"
                and self.director_last_result.get("node_id") == node_id
                and self.director_no_event_context is not None
                and self.story.is_director_context_current(
                    self.director_no_event_context
                )
                and (
                    idle_seconds >= self.args.qwen_idle_advance_seconds
                    or scene_seconds >= self.args.qwen_linear_advance_seconds
                )
            )
            no_event_context = self.director_no_event_context
            if not reuse_no_event:
                if self.director_calls >= self.args.qwen_max_calls:
                    return False
                if (
                    now - self.director_last_started
                    < self.args.qwen_min_interval_seconds
                ):
                    return False
                ready, signature, phase = self.observation_gate.ready(
                    jpeg_bytes, story, now,
                    user_active=self.last_user_activity > self.director_last_started,
                )
                if (
                    not ready
                    and self.director_last_result
                    and self.director_last_result.get("source") == "qwen_no_event"
                    and self.director_last_result.get("node_id") == node_id
                ):
                    return False
                self.director_in_flight = True
            frames = tuple(self.director_frames)
            observation_epoch = getattr(self, "director_observation_epoch", 0)
        with self.lock:
            actions = tuple(self.recent_actions)
        try:
            context = self.story.director_context(
                chunk_id=chunk_id,
                recent_actions=actions,
                keyframes=frames,
                scene_seconds=scene_seconds,
                idle_seconds=idle_seconds,
                observation_epoch=observation_epoch,
                lead_in_recheck_min_chunks=(
                    getattr(self.args, "qwen_final_lead_in_recheck_chunks", 6)
                ),
                lead_in_recheck_min_keyframes=(
                    getattr(self.args, "qwen_final_lead_in_recheck_keyframes", 2)
                ),
            )
        except Exception:
            with self.director_lock:
                self.director_in_flight = False
            raise
        if (
            context.current_node_id != node_id
            or not context.allowed_edges
            or not self.story.is_director_context_current(context)
        ):
            with self.director_lock:
                self.director_in_flight = False
            return False
        if reuse_no_event:
            with self.director_lock:
                latest_completed_chunk_id = self.latest_completed_chunk_id
            decision = resolve_live_director_decision(
                context,
                None,
                idle_seconds=idle_seconds,
                idle_advance_seconds=self.args.qwen_idle_advance_seconds,
                scene_seconds=scene_seconds,
                minimum_scene_seconds=self.args.qwen_min_scene_seconds,
                linear_advance_seconds=self.args.qwen_linear_advance_seconds,
                allow_linear_anchor_timeout=(
                    getattr(self.args, "qwen_allow_linear_anchor_timeout", False)
                ),
                idle_based_on_chunk=max(
                    context.chunk_id,
                    latest_completed_chunk_id,
                ),
            )
            result = {
                "source": decision.source,
                "reason": decision.reason,
                "node_id": context.current_node_id,
                "based_on_chunk": (
                    decision.proposal.based_on_chunk
                    if decision.proposal is not None
                    else context.chunk_id
                ),
                "idle_seconds": round(decision.idle_seconds, 3),
                "scene_seconds": round(scene_seconds, 3),
                "qwen_decision": "no_event",
                "qwen_latency_ms": None,
                "qwen_confidence": None,
                "edge_id": (
                    decision.proposal.edge_id if decision.proposal else None
                ),
                "observation_epoch": observation_epoch,
                "lead_in_recheck": context.lead_in_recheck,
                "lead_in_final_stage_generated_chunks": (
                    context.lead_in_final_stage_generated_chunks
                ),
                "lead_in_fresh_keyframe_count": (
                    context.lead_in_fresh_keyframe_count
                ),
            }
            if decision.proposal is None:
                self._record_director_result(**result)
                log.info("live director idle override held scene: %s", result)
                return False
            submission = self._queue_director_proposal(
                decision.proposal, context.current_node_id,
                observed_context=no_event_context,
            )
            result["request_id"] = submission.request_id
            result["dropped_request_id"] = submission.dropped_request_id
            self._record_director_result(**result)
            log.info("live director reused no_event for idle transition: %s", result)
            return True
        with self.director_lock:
            self.director_last_started = now
            self.director_calls += 1
            self.observation_gate.submitted(signature, phase, now)
        asyncio.run_coroutine_threadsafe(
            self._run_story_director(context, observation_epoch),
            self.loop,
        )
        return True

    def _queue_director_proposal(self, proposal, node_id, *, observed_context=None):
        # Publish the pending marker before the generation thread can clear it.
        # A fast chunk boundary between submit() and the marker used to leave
        # the director permanently waiting for a request already applied.
        with self.director_lock:
            submission = (
                self.story.submit(proposal, observed_context=observed_context)
                if observed_context is not None else self.story.submit(proposal)
            )
            self._note_evicted_story_request(
                getattr(submission, "dropped_request_id", None)
            )
            self.director_pending_node_id = node_id
            self.director_pending_request_id = submission.request_id
        generation_wake = getattr(self, "generation_wake", None)
        if generation_wake is not None:
            generation_wake.set()
        return submission

    async def _run_story_director(self, context, observation_epoch=None):
        if observation_epoch is None:
            observation_epoch = getattr(
                self,
                "director_observation_epoch",
                context.observation_epoch,
            )
        try:
            qwen_proposal = await self.story_director.propose(context)
            with self.director_lock:
                superseded = self.director_pending_node_id is not None
                epoch_changed = (
                    observation_epoch
                    != getattr(self, "director_observation_epoch", 0)
                )
            current_node_id = self.story.status()["current_node_id"]
            if (
                self.stop.is_set()
                or superseded
                or epoch_changed
                or not self.story.is_director_context_current(context)
            ):
                log.info(
                    "discarding superseded Qwen result: observed_node=%s "
                    "current_node=%s pending=%s observed_epoch=%d "
                    "current_epoch=%d",
                    context.current_node_id,
                    current_node_id,
                    superseded,
                    observation_epoch,
                    getattr(self, "director_observation_epoch", 0),
                )
                return
            idle_seconds = self.user_idle_seconds()
            scene_seconds = self.scene_elapsed_seconds()
            with self.director_lock:
                latest_completed_chunk_id = self.latest_completed_chunk_id
            decision = resolve_live_director_decision(
                context,
                qwen_proposal,
                idle_seconds=idle_seconds,
                idle_advance_seconds=self.args.qwen_idle_advance_seconds,
                scene_seconds=scene_seconds,
                minimum_scene_seconds=self.args.qwen_min_scene_seconds,
                linear_advance_seconds=self.args.qwen_linear_advance_seconds,
                allow_linear_anchor_timeout=(
                    getattr(self.args, "qwen_allow_linear_anchor_timeout", False)
                ),
                idle_based_on_chunk=max(
                    context.chunk_id,
                    latest_completed_chunk_id,
                ),
            )
            call = self.story_director.last_call
            result = {
                "source": decision.source,
                "reason": decision.reason,
                "node_id": context.current_node_id,
                "based_on_chunk": (
                    decision.proposal.based_on_chunk
                    if decision.proposal is not None
                    else context.chunk_id
                ),
                "idle_seconds": round(decision.idle_seconds, 3),
                "scene_seconds": round(scene_seconds, 3),
                "qwen_decision": call.decision if call is not None else None,
                "qwen_latency_ms": call.latency_ms if call is not None else None,
                "qwen_confidence": call.confidence if call is not None else None,
                # What the VLM said and which frames it saw (dev overlay).
                "qwen_observations": list(call.observations) if call is not None else [],
                "qwen_evidence": list(call.evidence)[:3] if call is not None else [],
                "keyframe_chunk_ids": [frame.chunk_id for frame in context.keyframes],
                "edge_id": (
                    decision.proposal.edge_id if decision.proposal else None
                ),
                "observation_epoch": observation_epoch,
                "lead_in_recheck": context.lead_in_recheck,
                "lead_in_final_stage_generated_chunks": (
                    context.lead_in_final_stage_generated_chunks
                ),
                "lead_in_fresh_keyframe_count": (
                    context.lead_in_fresh_keyframe_count
                ),
            }
            if decision.proposal is None:
                self._record_director_result(context=context, **result)
                log.info("live director held scene: %s", result)
                return
            submission = self._queue_director_proposal(
                decision.proposal, context.current_node_id,
                observed_context=context,
            )
            result["request_id"] = submission.request_id
            result["dropped_request_id"] = submission.dropped_request_id
            self._record_director_result(**result)
            log.info("live director queued transition: %s", result)
        except Exception as exc:
            with self.director_lock:
                epoch_changed = (
                    observation_epoch
                    != getattr(self, "director_observation_epoch", 0)
                )
            if epoch_changed:
                log.info(
                    "discarding Qwen error from obsolete observation epoch %d",
                    observation_epoch,
                )
                return
            self._record_director_result(
                source="provider_error",
                reason=f"{type(exc).__name__}: {exc}",
                node_id=context.current_node_id,
                based_on_chunk=context.chunk_id,
                observation_epoch=observation_epoch,
            )
            log.exception("live director call failed; story remains unchanged")
        finally:
            with self.director_lock:
                self.director_in_flight = False

    def note_story_control(self, control):
        if control is None or control.status == "deferred":
            return
        if control.status == "applied":
            # Every authored scene gets its own full idle grace period. Without
            # this reset, one idle episode cascades through the whole graph.
            self.reset_user_activity_clock()
        if self.recorder is not None:
            self.recorder.record_control("story_control", control.to_dict())
        with self.director_lock:
            # The epoch describes what Qwen observed, not the model's private
            # KV layout. Lead-in memory pressure compacts old visual KV but
            # leaves the prompt, anchor, and already-rendered JPEG evidence
            # unchanged. Invalidating an in-flight call here discarded valid
            # commits solely because Bedrock latency overlapped compaction.
            # A prompt switch still starts a genuinely new observation epoch;
            # transition controls always carry their destination prompt key.
            if getattr(control, "prompt_key", None) is not None:
                # Except the next, stronger cue of the same active lead-in: a
                # commit observed under the weaker cue saw the cue already, and
                # dropping it here discarded a 0.92 commit whose Bedrock call
                # overlapped the stage advance (2026-09-26 E2E).
                if getattr(control, "code", None) != "lead_in_advanced":
                    self._reset_director_observation_locked()
            if self.director_pending_request_id == control.request_id:
                self.director_pending_node_id = None
                self.director_pending_request_id = None
            if self.forward_reveal_request_id == control.request_id:
                if control.status in {"rejected", "expired"}:
                    self._clear_forward_reveal()
                elif control.status == "staged":
                    self.forward_lead_in_started_chunk = control.applied_before_chunk
                elif control.status == "held":
                    # A Qwen stage may have reached the same cue first. Track
                    # that episode so its timeout also permits navigation retry.
                    active = self.story.status()["lead_in"]
                    if active and active["edge_id"] == self.forward_reveal_edge_id:
                        self.forward_lead_in_started_chunk = active["started_chunk"]
                    else:
                        self._clear_forward_reveal()
            if (
                getattr(control, "code", None) == "lead_in_timeout"
                and control.source_node_id == self.forward_trigger_node_id
                and control.edge_id == self.forward_reveal_edge_id
                and self.forward_lead_in_started_chunk is not None
                and control.applied_before_chunk > self.forward_lead_in_started_chunk
                and self.story.status()["lead_in"] is None
            ):
                # Timeout has its own host request id. Match the active episode,
                # not just its node, so a late old timeout cannot cancel a retry.
                self._clear_forward_reveal()

    def _reset_director_observation_locked(self):
        self.director_observation_epoch = (
            getattr(self, "director_observation_epoch", 0) + 1
        )
        self.director_frames.clear()
        self.director_frame_node_id = self.story.engine.state.current_node_id
        self.director_last_result = None

    def update_forward_story(self, keys, session):
        if self.story is None:
            return None
        with self.director_lock:
            node_id = self.story.engine.state.current_node_id
            threshold = forward_reveal_threshold(self.story.engine.graph, node_id)
            if threshold is None or self.forward_trigger_node_id != node_id:
                self.forward_chunks = 0
                self.forward_trigger_node_id = node_id
                self._clear_forward_reveal()
            if threshold is None:
                return None
            if "w" in keys:
                self.forward_chunks += 1
            else:
                self.forward_chunks = 0
            if self.forward_reveal_submitted:
                return None
            proposal = build_forward_reveal_proposal(
                self.story.engine.graph,
                current_node_id=node_id,
                consecutive_forward_chunks=self.forward_chunks,
                based_on_chunk=session.chunk_id,
            )
            if proposal is None:
                return None
            # Publish the navigation marker atomically with submission. Another
            # producer must not evict it before the marker becomes visible.
            result = self.submit_director_proposal(proposal)
            self.forward_reveal_submitted = True
            self.forward_reveal_request_id = result.request_id
            self.forward_reveal_edge_id = proposal.edge_id
            self.forward_lead_in_started_chunk = None
        log.info(
            "navigation reveal queued: node=%s edge=%s forward_chunks=%d",
            node_id,
            proposal.edge_id,
            self.forward_chunks,
        )
        return result

    def drain_input(self, *, include_reset=False):
        with self.lock:
            keys = set(self.keys) | self.pressed
            mdx, mdy = self.mdx, self.mdy
            self.pressed.clear()
            self.mdx = 0.0
            self.mdy = 0.0
            self.consumed_input_seq = getattr(self, "input_seq", 0)
            values = (keys, mdx, mdy, self.tspeed, self.msens)
            if include_reset:
                reset = self.mouse_reset_pending
                self.mouse_reset_pending = False
                return (*values, reset)
            return values

    def run(self):
        """Worker thread: session rollout until stop/disconnect. Errors are
        pushed to the client — a silently dead thread reads as an eternal
        'connecting...' in the browser."""
        try:
            self._run()
        except Exception as exc:
            self.run_error = f"{type(exc).__name__}: {exc}"
            log.exception("session thread died")
            if self.ws is not None and not self.ws.closed:
                asyncio.run_coroutine_threadsafe(
                    self.ws.send_str(json.dumps(
                        {"error": f"{type(exc).__name__}: {exc}"})),
                    self.loop)
        finally:
            if self.story_director is not None:
                deadline = time.monotonic() + (
                    self.args.qwen_read_timeout_seconds * 3 + 5
                )
                while time.monotonic() < deadline:
                    with self.director_lock:
                        if not self.director_in_flight:
                            break
                    time.sleep(0.05)
            if self.recorder is not None:
                self.recorder.close(
                    status="failed" if self.run_error else "closed",
                    error=self.run_error,
                )
            if self.record_log_handler is not None:
                log.removeHandler(self.record_log_handler)
                self.record_log_handler.close()
                self.record_log_handler = None

    async def _send_frames(self, payload):
        if self.ws is None or self.ws.closed:
            raise ConnectionError("frame WebSocket is closed")
        await self.ws.send_str(payload)

    def _sender_failed(self, exc):
        self.run_error = f"frame sender: {type(exc).__name__}: {exc}"
        self.stop.set()
        log.error("%s", self.run_error)
        # Wake ws_handler's receive loop too, so a stalled client cannot keep
        # the single-player slot reserved after generation has stopped.
        asyncio.run_coroutine_threadsafe(self._close_failed_socket(), self.loop)

    async def _close_failed_socket(self):
        if self.ws is not None and not self.ws.closed:
            await self.ws.close(code=1011, message=b"frame stream failed")

    def _sender(self):
        try:
            self._encode_frames()
        except Exception as exc:
            self._sender_failed(exc)

    def _encode_frames(self):
        """Encode+send thread: keeps JPEG work off the GPU loop."""
        while not self.generation_done.is_set() or not self.outq.empty():
            try:
                frames_np, chunk_id, chunk_ms, story, meta = self.outq.get(timeout=0.5)
            except queue.Empty:
                continue
            encode_started = time.monotonic()
            jpegs = []
            jpeg_bytes = []
            last_jpeg = None
            for f in frames_np:
                buf = io.BytesIO()
                Image.fromarray(f).save(buf, format="JPEG", quality=85)
                last_jpeg = buf.getvalue()
                jpeg_bytes.append(last_jpeg)
                jpegs.append(base64.b64encode(last_jpeg).decode())
            payload = json.dumps({
                "frames": jpegs, "chunk_id": chunk_id,
                "chunk_ms": round(chunk_ms),
                # Input-latency telemetry for the browser's dev overlay.
                "input_seq": meta["input_seq"],
                "queued_ms": round((encode_started - meta["done_at"]) * 1000),
                "encode_ms": round((time.monotonic() - encode_started) * 1000),
                "story": story})
            if self.recorder is not None:
                self.recorder.record_stream(
                    chunk_id=chunk_id,
                    chunk_ms=chunk_ms,
                    frames=frames_np,
                    jpeg_frames=jpeg_bytes,
                    story=story,
                    payload_text=payload,
                )
            if self.ws is not None and not self.ws.closed:
                self.frame_sender.offer(payload)
            self.schedule_story_observation(
                chunk_id,
                last_jpeg,
                story,
            )

    def _run(self):
        a = self.args
        with GPU_LOCK:
            self._run_locked(a)

    def _run_locked(self, a):
        prompt = self.story.initial_prompt if self.story is not None else None
        initial_image = story_initial_image(a)
        if self.coordinator is not None:
            prepared_prompts = (
                self.story.distributed_prompt_catalog()
                if self.story is not None else {}
            )
            if self.scene_bridge is not None:
                prepared_prompts.update(self.scene_bridge.prompt_catalog())
            self.coordinator.start_session(
                prompt=prompt or a.prompt,
                image=initial_image,
                prepared_prompts=prepared_prompts,
                prepared_anchors=story_anchor_catalog(
                    self.story.engine.graph if self.story is not None else None
                ),
            )
        started = time.perf_counter()
        session = make_session(self.pipe, a, prompt=prompt, image=initial_image)
        session_s = time.perf_counter() - started
        log.info("live session input geometry: %s", session.input_geometry)
        if (
            self.recorder is not None
            and hasattr(self.recorder, "update_metadata")
        ):
            self.recorder.update_metadata({
                "input_geometry": session.input_geometry,
            })
        if self.story is not None:
            started = time.perf_counter()
            self.story.bind_session(self.pipe, session)
            log.info(
                "story ready: id=%s initial_node=%s prompts=%d anchors=%d "
                "(make_session %.2fs, bind %.2fs %s)",
                self.story.engine.graph.story_id,
                self.story.engine.state.current_node_id,
                self.story.prepared_prompt_count,
                self.story.prepared_anchor_count,
                session_s,
                time.perf_counter() - started,
                getattr(self.story.engine, "bind_timings", None)
                or getattr(self.story, "bind_timings", None),
            )
        if self.scene_bridge is not None:
            self.scene_bridge.bind_session(self.pipe, session)
        tilts = scene_camera_tilts(
            self.pipe.device, float(session.Ks[0, 1]), (int(session.w), int(session.h)),
            self.story.engine.graph if self.story is not None else None,
            session.input_geometry["image_path"])
        if tilts:
            log.info("camera tilt: %s", tilts)
            if self.recorder is not None:
                self.recorder.record_control("camera_tilt", {"tilts": tilts})

        def base_pitch(key):
            return tilts.get(key, {}).get("base_pitch_deg", 0.0)

        self.reset_user_activity_clock()
        sender = threading.Thread(target=self._sender, daemon=True)
        sender.start()
        integ = FPSCameraIntegrator(base_pitch_deg=base_pitch("start"))
        yaw_carry = BoundedYawCarry()
        prev_anchor = None
        cs = a.chunk_size
        try:
            while not self.stop.is_set():
                # Clear before inspecting durable input/proposal state. Any
                # activity racing with this boundary sets the event again and
                # prevents a paused worker from missing its wake-up.
                self.generation_wake.clear()
                prompt_node_id = None
                anchor_node_id = None
                reset_visual_kv = False
                keep_recent_visual_chunks = None
                keep_latent_reference = False
                sink_reanchor = False
                force_generation = False
                if self.story is not None:
                    idle_seconds = self.user_idle_seconds()
                    control = self.story.apply_next(
                        self.pipe,
                        session,
                        idle_seconds=idle_seconds,
                    )
                    if control is not None:
                        log.info("story control: %s", control.to_dict())
                        self.note_story_control(control)
                        force_generation = control.prompt_key is not None
                        if control.prompt_key is not None:
                            prompt_node_id = control.prompt_key
                        if (
                            control.status == "applied"
                            and control.transition_mode in {
                                "anchor_keep_kv",
                                "anchor_reset_kv",
                            }
                        ):
                            anchor_node_id = control.target_node_id
                            reset_visual_kv = (
                                control.transition_mode == "anchor_reset_kv"
                            )
                        if (
                            control.status == "applied"
                            and control.transition_mode == "prompt_keep_recent"
                        ):
                            keep_recent_visual_chunks = (
                                control.recent_visual_chunks
                            )
                    lead_in_control = self.story.maybe_advance_lead_in(
                        self.pipe,
                        session,
                        idle_seconds=self.user_idle_seconds(),
                    )
                    if lead_in_control is not None:
                        log.info(
                            "story lead-in control: %s",
                            lead_in_control.to_dict(),
                        )
                        self.note_story_control(lead_in_control)
                        force_generation = force_generation or (
                            lead_in_control.prompt_key is not None
                            or lead_in_control.visual_cache_transition is not None
                        )
                        if lead_in_control.prompt_key is not None:
                            prompt_node_id = lead_in_control.prompt_key
                        if lead_in_control.recent_visual_chunks is not None:
                            keep_recent_visual_chunks = (
                                lead_in_control.recent_visual_chunks
                            )
                            keep_latent_reference = (
                                lead_in_control.code == "lead_in_memory_pressure"
                            )
                    reanchor = self.story.maybe_reanchor_sink(self.pipe, session)
                    if reanchor is not None:
                        log.info("story sink re-anchor: %s", reanchor)
                        with self.director_lock:
                            self._reset_director_observation_locked()
                        sink_reanchor = True
                        force_generation = True
                    if self.story.status().get("scene_settling"):
                        # Do not let terminal-idle pausing freeze a newly
                        # committed continuity scene before its destination
                        # prompt has filled one local-attention window.
                        force_generation = True
                if self.scene_bridge is not None:
                    state = self.story.status() if self.story is not None else {}
                    bridge_event = self.scene_bridge.at_boundary(
                        self.pipe, session,
                        node_id=state.get("current_node_id"),
                        transition_active=bool(state.get("lead_in")),
                        prompt_overridden=prompt_node_id is not None,
                    )
                    if bridge_event is not None:
                        log.info("scene bridge: %s", bridge_event)
                        if self.recorder is not None:
                            self.recorder.record_control("scene_bridge", bridge_event)
                        if bridge_event["prompt_key"] is not None:
                            prompt_node_id = bridge_event["prompt_key"]
                keys, mdx, mdy, tspeed, msens, reset_mouse = self.drain_input(include_reset=True)
                input_seq = self.consumed_input_seq
                self.update_forward_story(keys, session)
                if self.story is not None:
                    idle_seconds = self.user_idle_seconds()
                    terminal = not bool(self.story.engine.allowed_edge_ids())
                    idle_decision = resolve_generation_idle(
                        idle_seconds=idle_seconds,
                        terminal=terminal,
                        force_generation=force_generation,
                        terminal_pause_seconds=getattr(
                            a, "terminal_idle_pause_seconds", 5.0
                        ),
                        nonterminal_pause_seconds=getattr(
                            a, "nonterminal_idle_pause_seconds", 30.0
                        ),
                    )
                    if idle_decision.pause:
                        self._set_generation_pause(
                            paused=True,
                            reason=idle_decision.reason,
                            chunk_id=session.chunk_id,
                            idle_seconds=idle_seconds,
                        )
                        # Freeze the browser on the last complete frame. The
                        # sender remains independent and drains queued chunks;
                        # no duplicate frames are written to the recording.
                        self.generation_wake.wait(timeout=0.25)
                        continue
                    self._set_generation_pause(
                        paused=False,
                        reason=idle_decision.reason,
                        chunk_id=session.chunk_id,
                        idle_seconds=idle_seconds,
                    )
                if tspeed:
                    integ.tspeed = tspeed
                if msens:
                    import math
                    integ.msens = math.radians(msens)
                requested_mdx = mdx
                if not a.no_yaw_carry:
                    mdx = yaw_carry.apply(
                        mdx, sensitivity=integ.msens,
                        limit=integ.max_yaw_step * cs,
                        now=time.monotonic(), reset=reset_mouse,
                    )
                if self.recorder is not None:
                    self.recorder.record_control("camera_input", {
                        "before_chunk": session.chunk_id,
                        "requested_mdx": requested_mdx,
                        "applied_mdx": mdx,
                        "residual_yaw_radians": yaw_carry.angle,
                        "reset_mouse": reset_mouse,
                    })
                if anchor_node_id is not None and reset_visual_kv:
                    # The key image replaces the picture: it is level, and
                    # its frame carries no motion, like a session's first
                    # frame. With one step of the held motion on it, walking
                    # covered the same ground three times slower for the rest
                    # of the scene (2026-10-04, docs/DEPLOYMENT.md section 21).
                    integ.level(base_pitch_deg=base_pitch(anchor_node_id))
                    prev_anchor = None
                # Spread this chunk's mouse delta evenly over its latent frames.
                c2ws = np.stack([integ.step(keys, mdx / cs, mdy / cs)
                                 for _ in range(cs)])
                rel = framewise_relative(c2ws, prev_anchor=prev_anchor)
                prev_anchor = c2ws[-1]
                if self.coordinator is not None:
                    self.coordinator.step(
                        rel,
                        prompt_node_id=prompt_node_id,
                        anchor_node_id=anchor_node_id,
                        reset_visual_kv=reset_visual_kv,
                        keep_recent_visual_chunks=keep_recent_visual_chunks,
                        keep_latent_reference=keep_latent_reference,
                        sink_reanchor=sink_reanchor,
                    )
                t0 = time.perf_counter()
                plucker = self.pipe.session_plucker(
                    session, torch.from_numpy(rel).to(self.pipe.device))
                frames = self.pipe.session_step(session, plucker)  # [T,H,W,3] u8
                chunk_ms = (time.perf_counter() - t0) * 1000.0
                with self.director_lock:
                    self.latest_completed_chunk_id = session.chunk_id - 1
                # Snapshot StoryState with the generated chunk. Reading it later
                # in the async sender can mislabel an older frame batch after the
                # generation thread has already committed the next transition.
                batch = (
                    frames.numpy(),
                    session.chunk_id - 1,
                    chunk_ms,
                    self.story_status(),
                    {"input_seq": input_seq, "done_at": time.monotonic()},
                )
                while True:
                    try:
                        self.outq.put(batch, timeout=0.5)
                        break
                    except queue.Full:
                        if not sender.is_alive():
                            raise RuntimeError("frame encoder stopped with a full queue")
                        continue
                log.info("chunk %d: %d frames, %.0f ms, keys=%s",
                         session.chunk_id - 1, frames.shape[0], chunk_ms,
                         "".join(sorted(keys)) or "-")
        finally:
            self.stop.set()
            self.generation_done.set()
            self.generation_wake.set()
            sender.join(timeout=120)
            self.frame_sender.close()
            if self.recorder is not None:
                self.recorder.record_control("frame_transport", {
                    "sent_chunks": self.frame_sender.sent,
                    "superseded_chunks": self.frame_sender.dropped,
                })
            if self.coordinator is not None:
                self.coordinator.stop_session()
            del session
            # Release only session-local KV/latent storage. Model weights and
            # compiled graphs remain resident for the next playlist scenario.
            torch.cuda.empty_cache()


def make_index_handler(args):
    async def index(_request):
        if args.rollout_playlist_model is None:
            return web.Response(text=HTML, content_type="text/html")
        path = Path(__file__).resolve().parent / "assets/rollout_playlist.html"
        return web.Response(
            text=path.read_text(encoding="utf-8"),
            content_type="text/html",
        )

    return index


def rollout_playlist_status(args, current):
    playlist = args.rollout_playlist_model
    if playlist is None:
        return {"enabled": False}
    completed = set(current["completed"])
    next_id = playlist.next_scenario_id(completed)
    active_id = current.get("active_scenario_id")
    attempts = list(current["attempts"])
    scenarios = []
    for order, scenario in enumerate(playlist.scenarios, start=1):
        scenario_attempts = [
            item for item in attempts if item["scenario_id"] == scenario.id
        ]
        last_attempt = scenario_attempts[-1] if scenario_attempts else None
        if scenario.id in completed:
            status = "completed"
        elif active_id == scenario.id:
            status = "running"
        elif last_attempt is not None and last_attempt["status"] == "failed":
            status = "failed"
        elif scenario.id == next_id:
            status = "ready"
        else:
            status = "locked"
        scenarios.append({
            **scenario.public_dict(),
            "order": order,
            "status": status,
            "can_start": (
                scenario.id == next_id
                and active_id is None
                and not current["finalizing"]
            ),
            "attempt_count": len(scenario_attempts),
            "last_attempt": last_attempt,
        })
    return {
        "enabled": True,
        "playlist_id": playlist.id,
        "title": playlist.title,
        "active_scenario_id": active_id,
        "finalizing": current["finalizing"],
        "completed_count": len(completed),
        "all_completed": next_id is None,
        "next_scenario_id": next_id,
        "scenarios": scenarios,
    }


def make_rollout_playlist_handler(args, current):
    async def rollout_playlist(_request):
        return web.json_response(rollout_playlist_status(args, current))

    return rollout_playlist


def make_ws_handler(pipe, args, current, coordinator=None):
    async def ws_handler(request):
        if current["player"] is not None or current.get("connecting", False):
            return web.Response(status=409, text="already playing")
        session_args = args
        scenario_id = None
        playlist = args.rollout_playlist_model
        if playlist is not None:
            scenario_id = request.query.get("scenario")
            expected = playlist.next_scenario_id(set(current["completed"]))
            if expected is None:
                return web.Response(status=409, text="all rollout scenarios completed")
            if scenario_id != expected:
                return web.Response(
                    status=409,
                    text=f"next rollout scenario must be {expected}",
                )
            session_args = args_for_rollout_scenario(
                args,
                playlist.scenario(scenario_id),
            )
        elif request.query.get("scenario"):
            return web.Response(status=400, text="server has no rollout playlist")
        # Reserve before the first await: two concurrent handshakes must not
        # both pass the single-player gate while WebSocket.prepare yields.
        current["connecting"] = True
        try:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            player = Player(
                pipe,
                session_args,
                asyncio.get_running_loop(),
                coordinator=coordinator,
            )
            player.ws = ws
            thread = threading.Thread(target=player.run, daemon=True)
            thread.start()
            current["player"] = player
            current["active_scenario_id"] = scenario_id
        finally:
            # Failed/cancelled handshakes must not leave the Pod busy forever.
            current["connecting"] = False
        log.info("client connected — new session scenario=%s", scenario_id)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                        if not isinstance(payload, dict):
                            raise ValueError("WebSocket message must be a JSON object")
                        if payload.get("type") == "finish_experiment":
                            status = player.story_status()
                            if status is None or status.get("allowed_edge_ids"):
                                await ws.send_json({
                                    "error": "finish is allowed only at the terminal node"
                                })
                                continue
                            await ws.send_json({
                                "experiment_finishing": True,
                                "scenario_id": scenario_id,
                            })
                            await ws.close()
                            break
                        result = player.update_input(payload)
                        if result is not None:
                            await ws.send_json({
                                "director_submission": {
                                    "request_id": result.request_id,
                                    "queued": result.queued,
                                    "dropped_request_id": result.dropped_request_id,
                                }
                            })
                    except (TypeError, ValueError, RuntimeError) as exc:
                        await ws.send_json({"error": str(exc)})
        finally:
            player.stop.set()
            generation_wake = getattr(player, "generation_wake", None)
            if generation_wake is not None:
                generation_wake.set()
            current["finalizing"] = True
            await asyncio.to_thread(thread.join, 120)
            while thread.is_alive():
                # Never unlock the next scenario while the previous GPU
                # session still owns causal caches. A slow/hung teardown is
                # safer as an explicit finalizing state than overlapping two
                # sessions and corrupting both recordings.
                log.warning(
                    "rollout session teardown still running; next scenario "
                    "remains locked scenario=%s",
                    scenario_id,
                )
                await asyncio.to_thread(thread.join, 30)
            session_dir = (
                player.recorder.session_dir if player.recorder is not None else None
            )
            terminal = bool(
                player.story is not None
                and not player.story.status().get("allowed_edge_ids")
            )
            errors = []
            if session_dir is None:
                errors.append("recording was not enabled")
            else:
                errors.extend(
                    await asyncio.to_thread(validate_live_recording, session_dir)
                )
            if not terminal:
                errors.append("story did not reach its terminal node")
            if scenario_id is not None:
                attempt = {
                    "scenario_id": scenario_id,
                    "status": "failed" if errors else "completed",
                    "terminal_node_reached": terminal,
                    "session_dir": str(session_dir) if session_dir else None,
                    "errors": errors,
                }
                current["attempts"].append(attempt)
                if not errors:
                    current["completed"].add(scenario_id)
                log.info("rollout attempt finalized: %s", attempt)
            if session_dir is not None:
                current["last_session_dir"] = str(session_dir)
            current["player"] = None
            current["active_scenario_id"] = None
            current["finalizing"] = False
            log.info("client disconnected — session stopped scenario=%s", scenario_id)
        return ws

    return ws_handler


def make_director_proposal_handler(current):
    async def director_proposal(request):
        player = current.get("player")
        if player is None:
            return web.json_response({"error": "no active player"}, status=409)
        try:
            result = player.submit_director_proposal(await request.json())
        except (json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({
            "request_id": result.request_id,
            "queued": result.queued,
            "dropped_request_id": result.dropped_request_id,
        }, status=202)

    return director_proposal


# Filled once warmup finishes (see main); served by /api/health.
HEALTH = {"warmup_steady_ms": None}


def make_health_handler(args):
    async def health(_request):
        return web.json_response({**HEALTH, "chunk_size": args.chunk_size})

    return health


def make_recording_handler(current):
    """The last finished play session's video, for the gateway to keep.

    Only the gateway may ask (the session's pod token, LINGBOT_POD_TOKEN).
    A session still open is ended first so its recorder finalizes play.mp4.
    """

    async def recording(request):
        token = os.environ.get("LINGBOT_POD_TOKEN")
        given = request.headers.get("Authorization", "")
        if not token or not hmac.compare_digest(given, f"Bearer {token}"):
            return web.json_response({"error": "unauthorized"}, status=401)
        player = current.get("player")
        ws = getattr(player, "ws", None) if player is not None else None
        if ws is not None and not ws.closed:
            await ws.close(code=4410, message=b"session ended")
        deadline = time.monotonic() + 90
        while ((current.get("player") is not None or current.get("finalizing"))
               and time.monotonic() < deadline):
            await asyncio.sleep(0.5)
        session_dir = current.get("last_session_dir")
        video = Path(session_dir) / "play.mp4" if session_dir else None
        if video is None or not video.is_file() or video.stat().st_size == 0:
            return web.json_response({"error": "no recording"}, status=404)
        frames = len(list((video.parent / "frames").glob("*.jpg")))
        return web.FileResponse(video, headers={
            "Content-Type": "video/mp4",
            "X-Recording-Frames": str(frames),
            "X-Recording-Fps": str(current.get("record_fps") or 16),
        })

    return recording


# The heavy parts of a finished session's recording. Logs and the jsonl
# records (inputs, director calls, stream summary) stay for debugging.
RECORDING_BULK = ("frames", "wire", "play.mp4")


def make_recording_prune_handler(current):
    """Drop the last session's frames, wire payloads and video once kept.

    The gateway calls this after copying play.mp4 to S3: left on the network
    volume they cost ~750 MB per session (2026-09-27: 14 GB across 68 pods).
    """

    async def prune(request):
        token = os.environ.get("LINGBOT_POD_TOKEN")
        given = request.headers.get("Authorization", "")
        if not token or not hmac.compare_digest(given, f"Bearer {token}"):
            return web.json_response({"error": "unauthorized"}, status=401)
        if current.get("player") is not None or current.get("finalizing"):
            return web.json_response({"error": "session still recording"}, status=409)
        session_dir = current.get("last_session_dir")
        if not session_dir:
            return web.json_response({"removed_bytes": 0})

        def remove():
            removed = 0
            for name in RECORDING_BULK:
                path = Path(session_dir) / name
                if path.is_dir():
                    removed += sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                    shutil.rmtree(path, ignore_errors=True)
                elif path.is_file():
                    removed += path.stat().st_size
                    path.unlink(missing_ok=True)
            return removed

        removed = await asyncio.to_thread(remove)
        log.info("pruned %d bytes of recording bulk from %s", removed, session_dir)
        return web.json_response({"removed_bytes": removed})

    return prune


def make_story_state_handler(current):
    async def story_state(_request):
        player = current.get("player")
        if player is None:
            return web.json_response({"error": "no active player"}, status=409)
        status = player.story_status()
        if status is None:
            return web.json_response(
                {"error": "server was started without --story-graph"},
                status=404,
            )
        return web.json_response(status)

    return story_state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--image", default="examples/03/image.jpg")
    p.add_argument("--action_path", default="examples/03",
                   help="directory with intrinsics.npy")
    p.add_argument("--prompt", default=(
        "A serene lakeside scene with a lone tree standing in calm water, "
        "surrounded by distant snow-capped mountains under a bright blue sky "
        "with drifting white clouds - gentle ripples reflect the tree and "
        "sky, creating a tranquil, meditative atmosphere."))
    p.add_argument(
        "--story-graph",
        help="SCAPE StoryGraph JSON; enables validated director proposals",
    )
    p.add_argument(
        "--scene-bridge-config",
        help="optional authored within-scene prompt pulses; generated-chunk clock, "
             "story transitions take priority; requires --record-root",
    )
    p.add_argument(
        "--rollout-playlist",
        help=(
            "ordered rollout playlist JSON; each browser session selects one "
            "graph and anchor while the loaded GPU pipeline stays resident"
        ),
    )
    p.add_argument(
        "--qwen-director",
        action="store_true",
        help="let Bedrock Qwen observe live keyframes and propose graph edges",
    )
    p.add_argument("--qwen-region", default="us-east-1")
    p.add_argument("--qwen-model-id", default=QWEN3_VL_MODEL_ID)
    p.add_argument(
        "--qwen-proxy-url",
        help=(
            "loopback HTTP endpoint for a reverse-SSH Qwen proxy; keeps AWS "
            "credentials off the GPU host"
        ),
    )
    p.add_argument("--qwen-read-timeout-seconds", type=int, default=15)
    p.add_argument("--qwen-max-image-edge", type=int, default=512)
    p.add_argument("--qwen-keyframes", type=int, default=2)
    p.add_argument("--qwen-min-interval-seconds", type=float, default=2.0)
    p.add_argument("--qwen-static-heartbeat-seconds", type=float, default=0.0,
                   help="optional static-scene observation interval (e.g. 12); default 0 preserves cadence")
    p.add_argument("--qwen-idle-advance-seconds", type=float, default=5.0)
    p.add_argument("--qwen-min-scene-seconds", type=float, default=0.0)
    p.add_argument("--qwen-linear-advance-seconds", type=float, default=12.0)
    p.add_argument(
        "--qwen-final-lead-in-recheck-chunks",
        type=int,
        default=6,
        help=(
            "minimum real generated chunks under the final lead-in prompt "
            "before Qwen receives the conservative final-cue recheck hint"
        ),
    )
    p.add_argument(
        "--qwen-final-lead-in-recheck-keyframes",
        type=int,
        default=2,
        help=(
            "minimum fresh final-prompt JPEG keyframes required for the "
            "final-cue recheck hint"
        ),
    )
    p.add_argument(
        "--qwen-allow-linear-anchor-timeout",
        action="store_true",
        help=(
            "after the linear scene deadline, commit an active lead-in only "
            "when exactly one authored edge exists; anchored edges are recorded "
            "as scene_anchor_timeout and continuity edges as "
            "scene_continuity_timeout"
        ),
    )
    p.add_argument("--qwen-max-calls", type=int, default=64)
    p.add_argument(
        "--terminal-idle-pause-seconds",
        type=float,
        default=5.0,
        help="pause GPU generation after this much user idle time at a terminal node",
    )
    p.add_argument(
        "--nonterminal-idle-pause-seconds",
        type=float,
        default=30.0,
        help=(
            "pause GPU generation after this much user idle time at a node "
            "that still has an outgoing story edge"
        ),
    )
    p.add_argument(
        "--record-root",
        help="required durable artifact root for StoryGraph live sessions",
    )
    p.add_argument("--record-fps", type=int, default=10)
    p.add_argument(
        "--record-raw-only",
        action="store_true",
        help="preserve exact generated JPEG/wire artifacts without creating MP4",
    )
    p.add_argument("--distributed-timeout-seconds", type=int, default=1800)
    p.add_argument("--size", choices=tuple(MAX_AREA_CONFIGS), default="480*832")
    p.add_argument(
        "--crop-width",
        type=int,
        default=DEFAULT_LIVE_WIDTH,
        help="center-crop/resize every session and story anchor to this width",
    )
    p.add_argument(
        "--crop-height",
        type=int,
        default=DEFAULT_LIVE_HEIGHT,
        help="center-crop/resize every session and story anchor to this height",
    )
    p.add_argument(
        "--allow-input-shape-mismatch",
        action="store_true",
        help=(
            "allow a prepared crop whose predicted Wan session h/w differs "
            "from the established baseline; intended only for an explicitly "
            "labelled A/B experiment"
        ),
    )
    p.add_argument("--chunk_size", type=int, default=3)
    p.add_argument("--no-yaw-carry", action="store_true",
                   help="restore immediate discard of mouse rotation beyond the per-chunk limit")
    p.add_argument("--local_attn_size", type=int, default=18)
    p.add_argument("--sink_size", type=int, default=6)
    p.add_argument(
        "--reanchor-lead-in",
        action="store_true",
        help=(
            "experimentally refresh visual sink K/V after lead-in prompt "
            "changes; disabled by default and overridden by "
            "--no-sink-reanchor"
        ),
    )
    p.add_argument(
        "--no-sink-reanchor", action="store_true",
        help="keep sink K/V pinned to the start scene across story "
             "transitions (pre-re-anchor behavior, for A/B)")
    p.add_argument(
        "--story-keep-recent-chunks",
        type=int,
        default=3,
        help=(
            "visual chunks retained by prompt_keep_recent transitions; "
            "three chunks preserve the immediate camera/geometry while "
            "dropping older scene identity"
        ),
    )
    p.add_argument(
        "--story-lead-in-pressure-interval-chunks",
        type=int,
        default=4,
        help=(
            "generated chunks between gradual visual-memory compactions at "
            "an unconfirmed final prompt_keep_recent lead-in stage"
        ),
    )
    p.add_argument(
        "--max-proposal-age-chunks", type=int, default=8,
        help="reject director transitions whose evidence frame is older "
             "than this many chunks (default 8 ≈ 6.4s at 800ms/chunk)")
    p.add_argument("--timesteps_index", default="0,250,500,750")
    p.add_argument("--sample_shift", type=float, default=10.0)
    p.add_argument("--base_seed", type=int, default=42)
    p.add_argument("--max_attention_size", type=int, default=None)
    p.add_argument("--skip_cache_update", action="store_true")
    p.add_argument("--fp8_linear", action="store_true")
    p.add_argument("--prepared-dit", default=os.environ.get("LINGBOT_PREPARED_DIT") or None,
                   help="FP8 DiT from scripts/prepare_fp8_dit.py (skips the FP32 load "
                        "and quantization; needs --fp8_linear)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--taehv", action="store_true")
    p.add_argument("--taehv_ckpt", default=None)
    p.add_argument("--t5_cpu", action="store_true", default=True)
    p.add_argument("--t5-gpu", action="store_true",
                   help="run the T5 text encoder on the GPU (+~11 GB VRAM). On the "
                        "CPU each new prompt takes ~7 s on an H100 pod; the CPU "
                        "default stays for existing experiments")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--warmup_chunks", type=int, default=None,
                   help="throwaway chunks rolled before serving so the "
                   "steady-state graphs compile up front instead of "
                   "mid-play (default: 8 with --compile, else 0)")
    args = p.parse_args()
    if args.chunk_size <= 0:
        p.error("--chunk_size must be positive")
    if args.chunk_size > 10:
        p.error("--chunk_size must be at most 10: the current 81-frame "
                "(21-latent) conditioning horizon needs at least two chunks")
    if args.local_attn_size <= 0 or args.sink_size < 0:
        p.error("--local_attn_size must be positive and --sink_size non-negative")
    if args.chunk_size + args.sink_size > args.local_attn_size:
        p.error("--chunk_size + --sink_size must fit inside --local_attn_size")
    # Story refresh copies a full sink from the rolling region. Plain WASD
    # sessions never refresh it, and --no-sink-reanchor keeps it pinned.
    if (
        (args.story_graph or args.rollout_playlist)
        and not args.no_sink_reanchor
        and 2 * args.sink_size > args.local_attn_size
    ):
        p.error("sink refresh requires --local_attn_size >= 2 * --sink_size")
    if args.crop_width <= 0 or args.crop_height <= 0:
        p.error("--crop-width/--crop-height must be positive")
    if args.story_keep_recent_chunks <= 0:
        p.error("--story-keep-recent-chunks must be positive")
    if args.story_lead_in_pressure_interval_chunks <= 0:
        p.error("--story-lead-in-pressure-interval-chunks must be positive")
    try:
        planned_input_geometry = validate_requested_input_geometry(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.story_graph and args.rollout_playlist:
        p.error("--story-graph and --rollout-playlist are mutually exclusive")
    if args.qwen_director and not (args.story_graph or args.rollout_playlist):
        p.error("--qwen-director requires --story-graph or --rollout-playlist")
    if args.qwen_read_timeout_seconds <= 0:
        p.error("--qwen-read-timeout-seconds must be positive")
    if (
        args.terminal_idle_pause_seconds <= 0
        or args.nonterminal_idle_pause_seconds <= 0
    ):
        p.error("generation idle pause seconds must be positive")
    if args.qwen_max_image_edge <= 0 or args.qwen_keyframes <= 0:
        p.error("--qwen-max-image-edge/--qwen-keyframes must be positive")
    if not math.isfinite(args.qwen_static_heartbeat_seconds) or args.qwen_static_heartbeat_seconds < 0:
        p.error("--qwen-static-heartbeat-seconds must be finite and non-negative")
    if (
        args.qwen_final_lead_in_recheck_chunks <= 0
        or args.qwen_final_lead_in_recheck_keyframes <= 0
    ):
        p.error("Qwen final lead-in recheck thresholds must be positive")
    if args.qwen_final_lead_in_recheck_keyframes > args.qwen_keyframes:
        p.error(
            "--qwen-final-lead-in-recheck-keyframes cannot exceed "
            "--qwen-keyframes"
        )
    if (
        args.qwen_min_interval_seconds <= 0
        or args.qwen_idle_advance_seconds <= 0
        or args.qwen_min_scene_seconds < 0
        or args.qwen_linear_advance_seconds <= 0
    ):
        p.error("Qwen interval and fallback seconds must be positive")
    if (
        args.qwen_max_calls <= 0
        or args.record_fps <= 0
        or args.distributed_timeout_seconds <= 0
    ):
        p.error("--qwen-max-calls must be positive")
    if args.qwen_proxy_url and not args.qwen_director:
        p.error("--qwen-proxy-url requires --qwen-director")
    if (args.story_graph or args.rollout_playlist) and not args.record_root:
        p.error(
            "--story-graph/--rollout-playlist requires --record-root; "
            "unrecorded runs are forbidden"
        )
    if args.scene_bridge_config and not args.record_root:
        p.error("--scene-bridge-config requires --record-root")
    args.story_graph_model = None
    if args.story_graph:
        try:
            args.story_graph_model = StoryGraph.from_json_file(args.story_graph)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            p.error(f"invalid --story-graph: {exc}")
        for node in args.story_graph_model.nodes.values():
            anchor = args.story_graph_model.anchor_file(node)
            if anchor is not None and not anchor.is_file():
                p.error(f"story anchor does not exist: {anchor}")
        for finding in lint_story_graph(args.story_graph_model):
            log.warning("story graph lint: %s", finding)
    args.rollout_playlist_model = None
    if args.rollout_playlist:
        try:
            args.rollout_playlist_model = RolloutPlaylist.from_json_file(
                args.rollout_playlist
            )
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            p.error(f"invalid --rollout-playlist: {exc}")
        for scenario in args.rollout_playlist_model.scenarios:
            for finding in lint_story_graph(scenario.graph):
                log.warning(
                    "rollout scenario %s story graph lint: %s",
                    scenario.id,
                    finding,
                )
    args.scene_bridge_model = None
    if args.scene_bridge_config:
        try:
            args.scene_bridge_model = SceneBridgeConfig.from_json_file(args.scene_bridge_config)
            if args.rollout_playlist_model is None:
                make_scene_bridge(args)
            else:
                for scenario in args.rollout_playlist_model.scenarios:
                    make_scene_bridge(args_for_rollout_scenario(args, scenario))
        except (OSError, ValueError) as exc:
            p.error(f"invalid --scene-bridge-config: {exc}")
    try:
        distributed = distributed_runtime_from_env()
    except ValueError as exc:
        p.error(str(exc))
    if args.reanchor_lead_in and distributed.enabled:
        p.error("--reanchor-lead-in currently supports single-process sessions only")
    args.distributed_world_size = distributed.world_size
    args.story_director_factory = None
    if args.qwen_director:
        def story_director_factory(audit_sink):
            if args.qwen_proxy_url:
                return HttpQwenDirector(
                    args.qwen_proxy_url,
                    model_id=args.qwen_model_id,
                    timeout_seconds=args.qwen_read_timeout_seconds,
                    audit_sink=audit_sink,
                    # Set by the gateway pod entrypoint; never passed on argv.
                    bearer_token=os.environ.get("LINGBOT_QWEN_PROXY_TOKEN") or None,
                )
            return BedrockQwenDirector.from_boto3(
                region_name=args.qwen_region,
                model_id=args.qwen_model_id,
                read_timeout_seconds=args.qwen_read_timeout_seconds,
                max_image_edge=args.qwen_max_image_edge,
                audit_sink=audit_sink,
            )

        args.story_director_factory = story_director_factory
    if args.warmup_chunks is None:
        args.warmup_chunks = 8 if args.compile else 0

    logging.basicConfig(level=logging.INFO,
                        format=(
                            f"[%(asctime)s] %(levelname)s rank={distributed.rank}: "
                            "%(message)s"
                        ),
                        handlers=[logging.StreamHandler(stream=sys.stdout)])
    if (
        planned_input_geometry["predicted_session_width"],
        planned_input_geometry["predicted_session_height"],
    ) != (
        BASELINE_SESSION_WIDTH,
        BASELINE_SESSION_HEIGHT,
    ):
        log.warning(
            "live input geometry mismatch explicitly allowed: %s",
            planned_input_geometry,
        )
    else:
        log.info("live input geometry contract: %s", planned_input_geometry)

    dist = torch.distributed
    if distributed.enabled:
        torch.cuda.set_device(distributed.local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=distributed.rank,
            world_size=distributed.world_size,
            timeout=timedelta(seconds=args.distributed_timeout_seconds),
        )

    cfg = WAN_CONFIGS["i2v-A14B"]
    log.info("loading pipeline (this takes ~10 min cold)...")
    pipe = wan.WanI2VCausal(
        config=cfg, checkpoint_dir=args.ckpt_dir,
        device_id=distributed.local_rank, rank=distributed.rank,
        t5_fsdp=False, dit_fsdp=False, use_sp=distributed.enabled,
        t5_cpu=args.t5_cpu and not args.t5_gpu,
        convert_model_dtype=False, local_attn_size=args.local_attn_size,
        sink_size=args.sink_size, infer_mode="causal_fast",
        fp8_linear=args.fp8_linear, compile_model=args.compile,
        use_taehv=args.taehv, taehv_ckpt=args.taehv_ckpt,
        prepared_dit=args.prepared_dit)
    if args.story_graph_model is not None:
        preencode_story_prompts(pipe, args.story_graph_model)
    if (args.warmup_chunks and getattr(pipe.model, "precompiled_graphs", 0)
            and os.getenv("LINGBOT_PRECOMPILE_WARMUP") != "1"):
        # Every steady-state graph came from the precompile package, so the
        # warmup would only load kernels: the first session pays that once
        # (~1 s over its first steady chunks) instead of ~35 s here.
        log.info("warmup skipped: %d precompiled graphs loaded",
                 pipe.model.precompiled_graphs)
        args.warmup_chunks = 0
    # GeoCalib takes a few seconds to load and to read this world's pictures;
    # do both beside the warmup.
    tilt_warmup = threading.Thread(target=warm_camera_tilts, args=(pipe.device, args), daemon=True)
    tilt_warmup.start()
    warmup_args = args
    if args.rollout_playlist_model is not None:
        warmup_args = args_for_rollout_scenario(
            args,
            args.rollout_playlist_model.scenarios[0],
        )
    if args.warmup_chunks:
        warmup_chunks = args.warmup_chunks
        prompt_switch_warmup = bool(
            args.compile
            and (warmup_args.scene_bridge_model is not None or (
                warmup_args.story_graph_model is not None
                and len(warmup_args.story_graph_model.nodes) > 1
            ))
        )
        if prompt_switch_warmup and args.local_attn_size > 0:
            steady_chunks = (
                args.local_attn_size + args.chunk_size - 1
            ) // args.chunk_size
            warmup_chunks = max(warmup_chunks, steady_chunks + 1)
        log.info("warmup: rolling %d throwaway chunks so the steady-state "
                 "graphs compile before play...", warmup_chunks)
        warmup_prompt = (
            warmup_args.story_graph_model.conditioned_prompt(
                warmup_args.story_graph_model.nodes[
                    warmup_args.story_graph_model.initial_node_id
                ]
            )
            if warmup_args.story_graph_model is not None else warmup_args.prompt
        )
        s = make_session(pipe, warmup_args, prompt=warmup_prompt)
        integ = FPSCameraIntegrator()
        prev = None
        times = []
        for _ in range(warmup_chunks):
            c2ws = np.stack([integ.step(set())
                             for _ in range(args.chunk_size)])
            rel = framewise_relative(c2ws, prev_anchor=prev)
            prev = c2ws[-1]
            t0 = time.perf_counter()
            pipe.session_step(s, pipe.session_plucker(
                s, torch.from_numpy(rel).to(pipe.device)))
            times.append((time.perf_counter() - t0) * 1000.0)
        if prompt_switch_warmup:
            if warmup_args.scene_bridge_model is not None:
                alternate_prompt = next(
                    text for key, text in make_scene_bridge(warmup_args).prompt_catalog().items()
                    if key.endswith(":detail")
                )
            else:
                initial_node_id = warmup_args.story_graph_model.initial_node_id
                alternate_prompt = next(
                    warmup_args.story_graph_model.conditioned_prompt(node)
                    for node in warmup_args.story_graph_model.nodes.values()
                    if node.id != initial_node_id
                )
            prepared = pipe.session_prepare_prompt(s, alternate_prompt)
            pipe.session_apply_prepared_prompt(s, prepared)
            c2ws = np.stack([integ.step(set())
                             for _ in range(args.chunk_size)])
            rel = framewise_relative(c2ws, prev_anchor=prev)
            t0 = time.perf_counter()
            pipe.session_step(s, pipe.session_plucker(
                s, torch.from_numpy(rel).to(pipe.device)))
            prompt_switch_ms = (time.perf_counter() - t0) * 1000.0
            log.info(
                "prompt-switch warmup done: %.0f ms (paid before serving)",
                prompt_switch_ms,
            )
            prev = c2ws[-1]
            if (args.local_attn_size > 0
                    and s.chunk_id >= args.story_keep_recent_chunks):
                # A prompt_keep_recent commit compacts the KV cache to the
                # newest chunks and swaps the prompt at the same boundary, so
                # the next forward is a prefill-geometry call with a fresh
                # cross-attention cache at a nonzero KV offset. Walk that path
                # and refill the cache once, so those graphs exist before play
                # (2026-09-26: left out, the first VLM-confirmed transition
                # compiled mid-session and froze play for minutes).
                pipe.session_keep_recent_visual_kv(
                    s, keep_chunks=args.story_keep_recent_chunks)
                pipe.session_apply_prepared_prompt(
                    s, pipe.session_prepare_prompt(s, warmup_prompt))
                refill = (steady_chunks - args.story_keep_recent_chunks) + 1
                continuity_times = []
                for _ in range(max(refill, 1)):
                    c2ws = np.stack([integ.step(set())
                                     for _ in range(args.chunk_size)])
                    rel = framewise_relative(c2ws, prev_anchor=prev)
                    prev = c2ws[-1]
                    t0 = time.perf_counter()
                    pipe.session_step(s, pipe.session_plucker(
                        s, torch.from_numpy(rel).to(pipe.device)))
                    continuity_times.append((time.perf_counter() - t0) * 1000.0)
                log.info("continuity-transition warmup done: chunk_ms=%s",
                         [round(t) for t in continuity_times])
        del s
        torch.cuda.empty_cache()
        tail = times[-3:]
        log.info("warmup done: chunk_ms=%s steady_avg=%.0f",
                 [round(t) for t in times], sum(tail) / len(tail))
        # Steady compiled chunks (the continuity refill when present) say
        # whether this host is healthy; the gateway reads it from /api/health.
        steady = sorted(locals().get("continuity_times") or tail)
        HEALTH["warmup_steady_ms"] = round(steady[len(steady) // 2])
        log_compile_stats("warmup")
        if os.getenv("LINGBOT_PRECOMPILE_SAVE") == "1":
            log.info("saved dynamo precompile package to %s",
                     wan.image2video.save_precompiled())
    if args.compile and os.getenv("LINGBOT_SEAL_COMPILE", "1") == "1":
        # From here on a call no compiled graph matches runs eagerly (logged)
        # instead of compiling while a player waits.
        pipe.seal_compiled_graphs()
    # The tilt estimator started loading with the warmup; be done before serving.
    tilt_warmup.join()
    log.info("camera tilt estimation: %s",
             "on" if camera_tilt_estimator(pipe.device) is not None else "off")
    log.info("pipeline ready — serving on :%d", args.port)

    if distributed.enabled:
        dist.barrier()
    if not distributed.is_main:
        try:
            run_distributed_worker(pipe, args, dist, distributed)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
        return

    coordinator = (
        DistributedSessionCoordinator(
            dist,
            torch.device("cuda", distributed.local_rank),
        )
        if distributed.enabled else None
    )

    app = web.Application()
    current = {
        "player": None,
        "active_scenario_id": None,
        "finalizing": False,
        "completed": set(),
        "attempts": [],
        "last_session_dir": None,
        "record_fps": args.record_fps,
    }
    app.router.add_get("/", make_index_handler(args))
    app.router.add_get(
        "/ws",
        make_ws_handler(pipe, args, current, coordinator=coordinator),
    )
    app.router.add_post(
        "/api/director/proposal",
        make_director_proposal_handler(current),
    )
    app.router.add_get("/api/story/state", make_story_state_handler(current))
    app.router.add_get("/api/health", make_health_handler(args))
    app.router.add_get("/api/recording/latest.mp4", make_recording_handler(current))
    app.router.add_delete("/api/recording/latest", make_recording_prune_handler(current))
    app.router.add_get(
        "/api/rollout/playlist",
        make_rollout_playlist_handler(args, current),
    )
    try:
        web.run_app(app, host=args.host, port=args.port, print=None)
    finally:
        if coordinator is not None:
            coordinator._broadcast({"op": "shutdown"})
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
