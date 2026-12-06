import gc
import hashlib
import logging
import math
import os
import random
import sys
import time
import types
from contextlib import contextmanager
from functools import partial

import numpy as np
import torch
# import torch.cuda.amp as amp
import torch.distributed as dist
import torchvision.transforms.functional as TF
from tqdm import tqdm

from .distributed.fsdp import shard_model
from .distributed.sequence_parallel import sp_attn_forward_causal, sp_dit_forward_causal
from .distributed.util import get_world_size
from .modules.causal_ops import (plan_kv_write, plan_sink_reanchor,
                                 rope_time_pairs, rope_time_shifted)
from .modules.model_fast import WanModelFast
from .modules.model_causal import WanModelCausal
from .modules.t5 import T5EncoderModel
from .modules.taehv import LightTAEDecoder
from .modules.vae2_1 import Wan2_1_VAE

from .utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from .utils.resolution import aligned_output_size
from .utils.cam_utils import (
    compute_relative_poses,
    interpolate_camera_poses,
    get_plucker_embeddings,
    get_Ks_transformed,
)
from einops import rearrange


def _quantize_fp8_linears(model):
    """W8A8 E4M3 dynamic quant on DiT block GEMMs (self-attn qkvo, cross-attn,
    FFN). Kept in BF16: cam_* layers (they carry the camera/action
    conditioning), AdaLN/modulation, embeddings, and the output head."""
    from torchao.quantization import quantize_
    try:
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig
        from torchao.quantization.granularity import PerTensor
        # PerTensor, not PerRow: torchao 0.18 PerRow rejects FP32 activations
        # ("Only bf16 and fp16 high precision output types...") and some call
        # sites feed FP32 (validated on the PRO 6000 box, 07-16 handoff).
        # set_inductor_config=False: TorchAO would otherwise switch on global
        # coordinate-descent tuning (see configure_inductor below).
        config = Float8DynamicActivationFloat8WeightConfig(
            granularity=PerTensor(), set_inductor_config=False)
    except ImportError:  # older torchao API
        from torchao.quantization import float8_dynamic_activation_float8_weight
        config = float8_dynamic_activation_float8_weight(set_inductor_config=False)

    def _filter(module, fqn):
        if not isinstance(module, torch.nn.Linear):
            return False
        return ('.self_attn.' in fqn or '.cross_attn.' in fqn or '.ffn.' in fqn)

    quantize_(model, config, filter_fn=_filter)
    n = sum('.self_attn.' in n or '.cross_attn.' in n or '.ffn.' in n
            for n, m in model.named_modules() if hasattr(m, 'weight'))
    logging.info(f"FP8 W8A8 (E4M3) applied to {n} block linears")
    return model


PREPARED_DIT_FORMAT = 1


def configure_inductor():
    """Pin the Inductor settings compiled graphs (and their cache keys) use.

    TorchAO's quantize_ used to call recommended_inductor_config_setter(),
    which turns on coordinate-descent tuning globally. That tuning is not
    served from the warm cache: on 2026-09-23 it re-compiled and benchmarked
    122 Triton kernels on every start (129.6 s of a 446 s warm start). The
    prepared-DiT path never calls quantize_, so without pinning, the two load
    paths would also compile under different configs and miss each other's
    cache. The remaining settings keep what TorchAO applied before.
    LINGBOT_COORDINATE_DESCENT=1 restores the tuning for experiments.
    """
    import torch._inductor.config as inductor_config

    tune = os.getenv("LINGBOT_COORDINATE_DESCENT") == "1"
    inductor_config.coordinate_descent_tuning = tune
    inductor_config.coordinate_descent_check_all_directions = tune
    inductor_config.force_fuse_int_mm_with_mul = True
    inductor_config.fx_graph_cache = True
    inductor_config.triton.unique_kernel_names = True
    torch.set_float32_matmul_precision("high")
    logging.info("inductor config pinned (coordinate_descent_tuning=%s)", tune)


def prepared_dit_versions():
    """Library versions a prepared FP8 checkpoint is only valid for."""

    import torchao
    return {"format": PREPARED_DIT_FORMAT, "torch": torch.__version__,
            "torchao": torchao.__version__}


def _load_prepared_dit(path, checkpoint_dir, subfolder, local_attn_size,
                       sink_size, device):
    """Load a DiT already converted to BF16 + FP8 block linears.

    The released checkpoint is FP32 (~74 GB): every start read all of it,
    cast to BF16 and quantized. `scripts/prepare_fp8_dit.py` does that once
    and saves the result (~16 GB). Parameters are created empty (meta) and
    assigned straight from the file onto the GPU; non-parameter tensors built
    in __init__ (RoPE `freqs`) are still computed normally because
    init_empty_weights only intercepts parameters.

    Returns None (caller falls back to the full load) when the file was made
    with different torch/torchao versions.
    """

    import json
    from accelerate import init_empty_weights

    manifest_path = os.path.splitext(path)[0] + ".json"
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    expected = prepared_dit_versions()
    found = {k: manifest.get(k) for k in expected}
    if found != expected:
        logging.warning("prepared DiT %s was made for %s, runtime is %s; "
                        "using the full checkpoint", path, found, expected)
        return None
    # Same lookup as from_pretrained: <dir>/<subfolder>/config.json, else the
    # root config.json the release ships.
    config = WanModelFast.load_config(checkpoint_dir, subfolder=subfolder)
    with init_empty_weights():
        model = WanModelFast.from_config(
            config, local_attn_size=local_attn_size, sink_size=sink_size)
    # Our own artifact, written by prepare_fp8_dit.py from the verified
    # release; TorchAO tensor subclasses need the full unpickler.
    state = torch.load(path, map_location=device, mmap=True, weights_only=False)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval().requires_grad_(False)
    logging.info("loaded prepared FP8 DiT from %s", path)
    return model


def _patch_torchao_compile_dispatch():
    """Avoid a PyTorch 2.13 nightly Dynamo polyfill failure for TorchAO.

    TorchAO's common ``__torch_function__`` dispatcher uses ``func in table``.
    Inside a large sequence-parallel compiled graph, Dynamo lowers that test
    through an ``__eq__`` polyfill which cannot trace builtin function objects.
    Torch function tables are keyed by function identity, so an identity scan
    preserves dispatch semantics without entering the failing equality path.
    """
    from torchao.quantization.quantize_.workflows.float8.float8_tensor import (
        Float8Tensor,
    )
    from torchao.utils import TorchAOBaseTensor

    def _identity_dispatch(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        class_table = getattr(cls, '_TORCH_FN_TABLE', {}).get(cls, {})
        for registered_func, handler in class_table.items():
            if func is registered_func:
                return handler(func, types, args, kwargs)
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    TorchAOBaseTensor.__torch_function__ = classmethod(_identity_dispatch)
    Float8Tensor.__torch_function__ = classmethod(_identity_dispatch)
    logging.info("installed TorchAO identity dispatch for torch.compile")


class _CompiledForward:
    """Stands in for OptimizedModule when only `forward` is compiled.

    Dynamo precompile keys its package by function and rejects an nn.Module
    in PyTorch 2.9.1, so the bound forward is compiled instead. `_orig_mod`
    is the eager module (prefill chunks run on it) and other attributes
    (config, blocks, no_sync, cpu) pass through to it.
    """

    def __init__(self, module, compiled_forward):
        self._orig_mod = module
        self._compiled_forward = compiled_forward

    def __call__(self, *args, **kwargs):
        return self._compiled_forward(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._orig_mod, name)


def _register_float8_empty_like():
    """Let Dynamo's guard pickler copy TorchAO Float8Tensor weights to meta.

    Saving a precompile package pickles the guarded module with every tensor
    as `torch.empty_like(t, device="meta")`; TorchAO 0.15's Float8Tensor has
    no aten.empty_like. This builds the same subclass around empty inner
    tensors (qdata, scale), keeping its quantization attributes.
    """
    try:
        from torchao.quantization.quantize_.workflows.float8.float8_tensor import (
            Float8Tensor,
        )
    except ImportError:
        return
    aten = torch.ops.aten
    if aten.empty_like.default in Float8Tensor._ATEN_OP_TABLE.get(Float8Tensor, {}):
        return

    @Float8Tensor.implements(aten.empty_like.default)
    def _empty_like(func, types, args, kwargs):
        source = args[0]
        kwargs = {k: v for k, v in kwargs.items() if k != 'dtype'}
        names, attributes = source.__tensor_flatten__()
        inner = {name: torch.empty_like(getattr(source, name), **kwargs)
                 for name in names}
        return type(source).__tensor_unflatten__(
            inner, attributes, source.shape, source.stride())


def _skip_installed_dynamo_names():
    """Keep a later trace from reusing a global name the package installed.

    Dynamo names the globals it installs with a per-process counter
    (`__builtins_dict___0`, ...). Installing a package puts the build
    process's names into the module globals, so the first trace after a
    guard miss in this process (a new input shape, say) asserted on
    `__builtins_dict___0` instead of compiling (PyTorch 2.9.1). Start the
    counter past every such name already present.
    """
    import itertools
    import re
    from torch._dynamo import bytecode_transformation

    suffix = re.compile(r'^__\w*?_(\d+)$')
    highest = next(bytecode_transformation._unique_id_counter)
    for module in list(sys.modules.values()):
        for name in list(getattr(module, '__dict__', {})):
            match = suffix.match(name) if isinstance(name, str) else None
            if match:
                highest = max(highest, int(match.group(1)))
    bytecode_transformation._unique_id_counter = itertools.count(highest + 1)


def _prefill_forward(module, *args, **kwargs):
    """DiT forward for prefill chunks (KV cache not yet full).

    A separate code object from WanModelFast.forward so its dynamic-shape
    graph has its own Dynamo cache entries and precompile package instead
    of competing with the static steady-state graphs.
    """
    return module.forward(*args, **kwargs)


def _compile_options(compile_kwargs, dynamic):
    """torch.compile options for the DiT: the mode's options plus a guard
    filter. torch.compile takes either a mode or options, so the mode's
    options are spelled out.

    Guards on the module's own attributes (every parameter: ~2,700 tensor
    and FP8 subclass guards per graph) made rebuilding a precompile
    package's guards the slowest part of loading it. The weights never
    change after loading; the per-call state (latents, timesteps, KV caches,
    kv_plan) is passed as arguments and keeps its guards.
    """
    from torch._inductor import list_mode_options

    options = dict(list_mode_options(
        compile_kwargs.get('mode') or 'default', dynamic))
    options['guard_filter_fn'] = torch.compiler.skip_guard_on_all_nn_modules_unsafe
    return options


def _compile_dit_fn(fn, compile_kwargs, dynamic, autocast_dtype, label):
    """torch.compile `fn` with Dynamo precompile (PyTorch 2.9).

    With caching_precompile on, torch.compile looks for a saved package
    (bytecode + guards + bundled AOTAutograd/Inductor output) under
    $TORCHINDUCTOR_CACHE_DIR/dynamo and installs it, so the ~60 s Dynamo
    trace is skipped. The package is refused after a torch/Python version
    change or an edit to any traced source; compilation then runs as usual.
    save_precompiled() writes the package after warmup.

    The package's guards are rebuilt while torch.compile runs, and tensor
    guards take the thread's dispatch-key state from that moment. Every DiT
    call runs under bf16 CUDA autocast, so the guards are rebuilt under the
    same autocast; built outside it, every entry failed on the AutocastCUDA
    key and Dynamo traced again (2026-09-23).

    Returns (compiled_fn, number_of_graphs_installed_from_the_package).
    """
    from torch import _dynamo as torch_dynamo
    from torch._C._dynamo.eval_frame import _debug_get_precompile_entries
    from torch._dynamo.package import CompilePackage, DynamoCache

    _register_float8_empty_like()
    torch_dynamo.config.caching_precompile = True
    found = os.path.isdir(os.path.join(
        DynamoCache.path_prefix, CompilePackage.source_id_from_fn(fn)))
    with torch.amp.autocast('cuda', dtype=autocast_dtype):
        compiled = torch.compile(fn, options=_compile_options(compile_kwargs, dynamic),
                                 dynamic=dynamic)
    graphs = len(_debug_get_precompile_entries(fn.__code__))
    if graphs:
        _skip_installed_dynamo_names()
    logging.info("dynamo precompile (%s): %s", label,
                 f"package loaded ({graphs} graphs)" if graphs
                 else "package rejected, tracing" if found
                 else "no package, tracing")
    return compiled, graphs


def _precompiled_forward(model, compile_kwargs, autocast_dtype):
    """The steady-state DiT forward through _compile_dit_fn."""
    compiled, graphs = _compile_dit_fn(
        model.forward, compile_kwargs, compile_kwargs.get('dynamic'),
        autocast_dtype, "steady")
    wrapper = _CompiledForward(model, compiled)
    wrapper.precompiled_graphs = graphs
    return wrapper


def save_precompiled():
    """Write this process's Dynamo precompile packages into the cache dir.

    Returns the package directory, or None when nothing was compiled with
    precompile on. Call after warmup so every steady-state graph is in it.
    """
    from torch._dynamo.package import DynamoCache
    from torch._dynamo.precompile_context import PrecompileContext

    result = PrecompileContext.serialize()
    if result is None:
        return None
    PrecompileContext.populate_caches(PrecompileContext.deserialize(result[0]))
    return DynamoCache.path_prefix


class WanI2VCausal:

    def __init__(
        self,
        config,
        checkpoint_dir,
        device_id=0,
        rank=0,
        t5_fsdp=False,
        dit_fsdp=False,
        use_sp=False,
        t5_cpu=False,
        init_on_cpu=True,
        convert_model_dtype=False,
        pipe_dtype=torch.bfloat16,
        local_attn_size=-1,
        sink_size=0,
        infer_mode="causal_fast",
        fp8_linear=False,
        compile_model=False,
        use_taehv=False,
        taehv_ckpt=None,
        prepared_dit=None,
    ):
        r"""
        Initializes the image-to-video generation model components.

        Args:
            infer_mode (`str`, *optional*, defaults to "causal_fast"):
                Inference mode. "causal_fast" uses the distilled few-step
                model (config.fast_checkpoint) with KV-cache windowing
                (local_attn_size / sink_size). "causal_pretrain" uses the
                pretrained causal model (config.causal_checkpoint) with
                40-step CFG sampling.
            config (EasyDict):
                Object containing model parameters initialized from config.py
            checkpoint_dir (`str`):
                Path to directory containing model checkpoints
            device_id (`int`,  *optional*, defaults to 0):
                Id of target GPU device
            rank (`int`,  *optional*, defaults to 0):
                Process rank for distributed training
            t5_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for T5 model
            dit_fsdp (`bool`, *optional*, defaults to False):
                Enable FSDP sharding for DiT model
            use_sp (`bool`, *optional*, defaults to False):
                Enable distribution strategy of sequence parallel.
            t5_cpu (`bool`, *optional*, defaults to False):
                Whether to place T5 model on CPU. Only works without t5_fsdp.
            init_on_cpu (`bool`, *optional*, defaults to True):
                Enable initializing Transformer Model on CPU. Only works without FSDP or USP.
            convert_model_dtype (`bool`, *optional*, defaults to False):
                Convert DiT model parameters dtype to 'config.param_dtype'.
                Only works without FSDP.
        """
        assert infer_mode in ("causal_fast", "causal_pretrain"), \
            f"Unsupported infer_mode: {infer_mode}"
        self.infer_mode = infer_mode
        # Compiled prefill forward (LINGBOT_COMPILE_PREFILL=1); None runs
        # prefill chunks on the eager module.
        self.prefill_model = None
        # After seal_compiled_graphs() a DiT call whose guards match no
        # compiled graph runs eagerly instead of compiling mid-session.
        self._compile_sealed = False
        self.unsealed_calls = 0

        self.device = torch.device(f"cuda:{device_id}")
        self.config = config
        self.rank = rank
        self.t5_cpu = t5_cpu
        self.init_on_cpu = init_on_cpu

        self.num_train_timesteps = config.num_train_timesteps
        self.boundary = config.boundary
        self.param_dtype = config.param_dtype
        self.pipe_dtype = pipe_dtype
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size

        if t5_fsdp or dit_fsdp or use_sp:
            self.init_on_cpu = False

        shard_fn = partial(shard_model, device_id=device_id)
        self.text_encoder = T5EncoderModel(
            text_len=config.text_len,
            dtype=config.t5_dtype,
            device=torch.device('cpu'),
            checkpoint_path=os.path.join(checkpoint_dir, config.t5_checkpoint),
            tokenizer_path=os.path.join(checkpoint_dir, config.t5_tokenizer),
            shard_fn=shard_fn if t5_fsdp else None,
        )

        self.vae_stride = config.vae_stride
        self.patch_size = config.patch_size
        self.vae = Wan2_1_VAE(
            vae_pth=os.path.join(checkpoint_dir, config.vae_checkpoint),
            device=self.device)

        # LightTAE (TAEHV) tiny-decoder lever: swaps the heavy Wan VAE
        # decode for the distilled lighttae decoder (lossy — quality must
        # be A/B'd). Encode keeps the full VAE so conditioning latents stay
        # on-distribution.
        if use_taehv:
            self.vae_decoder = LightTAEDecoder(
                ckpt_path=taehv_ckpt or
                os.path.join(checkpoint_dir, 'lighttaew2_1.pth'),
                mean=self.vae.mean,
                std=self.vae.std,
                device=self.device)
        else:
            self.vae_decoder = self.vae

        prepared = None
        if prepared_dit and fp8_linear and self.infer_mode == "causal_fast":
            if use_sp or dit_fsdp or convert_model_dtype:
                raise ValueError("prepared_dit supports single-GPU BF16/FP8 only")
            prepared = _load_prepared_dit(
                prepared_dit, checkpoint_dir, config.fast_checkpoint,
                self.local_attn_size, self.sink_size, self.device)

        if prepared is not None:
            self.model = prepared
        elif self.infer_mode == "causal_fast":
            logging.info(f"Creating WanModelFast from {checkpoint_dir}")
            self.model = WanModelFast.from_pretrained(
                checkpoint_dir,
                subfolder=config.fast_checkpoint,
                torch_dtype=torch.bfloat16,
                local_attn_size=self.local_attn_size,
                sink_size=self.sink_size)
        else:
            logging.info(f"Creating WanModelCausal from {checkpoint_dir}")
            self.model = WanModelCausal.from_pretrained(
                checkpoint_dir,
                subfolder=config.causal_checkpoint,
                torch_dtype=torch.bfloat16)

        if prepared is None:
            self.model = self._configure_model(
                model=self.model,
                use_sp=use_sp,
                dit_fsdp=dit_fsdp,
                shard_fn=shard_fn,
                convert_model_dtype=convert_model_dtype).to(self.device)

        if fp8_linear and prepared is None:
            self.model = _quantize_fp8_linears(self.model)
        if compile_model:
            configure_inductor()
            if fp8_linear:
                _patch_torchao_compile_dispatch()
            # NB: `import torch._dynamo` here would shadow the module-level
            # `torch` as a function local for this whole __init__ (compile-
            # time scoping) — `from` form binds only the submodule name.
            from torch import _dynamo as torch_dynamo
            # Headroom over the default 8: the rollout needs the steady-state
            # graphs compiled even if a few stray geometries sneak in first.
            for attr in ('recompile_limit', 'cache_size_limit'):
                if hasattr(torch_dynamo.config, attr):
                    setattr(torch_dynamo.config, attr, 64)
            # no-cudagraphs: the in-place KV-cache writes and .fill_() index
            # updates are not cudagraph-safe; manual graphs are a later step.
            # LINGBOT_COMPILE_MODE=default + LINGBOT_COMPILE_STATIC=1 is the
            # combo validated on the PRO 6000 box (max-autotune hit an
            # Inductor scheduler KeyError there, 07-16).
            compile_kwargs = dict(
                mode=os.getenv('LINGBOT_COMPILE_MODE',
                               'max-autotune-no-cudagraphs'),
                dynamic=(False if os.getenv('LINGBOT_COMPILE_STATIC') == '1'
                         else None))
            precompile = (os.getenv('LINGBOT_PRECOMPILE') == '1'
                          and os.getenv('LINGBOT_COMPILE_REGIONAL') != '1')
            if os.getenv('LINGBOT_COMPILE_REGIONAL') == '1':
                # Regional compilation: the 40 WanAttentionBlocks share one
                # code object and receive identically shaped kwargs (no block
                # index), so Dynamo traces one block and every block reuses
                # it. Cuts tracing/compile/cache-load at startup; the thin
                # embed/head code around the blocks runs eagerly.
                for block in self.model.blocks:
                    block.compile(**compile_kwargs)
                logging.info("regional compile: %d blocks", len(self.model.blocks))
            elif precompile:
                self.model = _precompiled_forward(
                    self.model, compile_kwargs, self.param_dtype)
            else:
                self.model = torch.compile(self.model, **compile_kwargs)
            if (os.getenv('LINGBOT_COMPILE_PREFILL') == '1'
                    and os.getenv('LINGBOT_COMPILE_REGIONAL') != '1'
                    and self.local_attn_size > -1):
                # Prefill chunks (KV cache still filling) each attend to a
                # different KV length. Eager they took 1.3-1.8 s per chunk,
                # CPU-bound on ~50k kernel launches (2026-09-23 profile).
                # Automatic dynamic shapes (dynamic=None): tensors stay
                # static and only the KV write offsets, the one thing that
                # changes between prefill chunks, turn symbolic after the
                # first change, so one graph covers the rest. dynamic=True
                # made every size symbolic, and the model's
                # torch.tensor([sizes]) nodes then broke the AOTAutograd
                # cache the precompile package needs.
                eager = getattr(self.model, '_orig_mod', self.model)
                if precompile:
                    fn, graphs = _compile_dit_fn(
                        _prefill_forward, compile_kwargs, None,
                        self.param_dtype, "prefill")
                    self.model.precompiled_graphs = (
                        self.model.precompiled_graphs if graphs else 0)
                else:
                    fn = torch.compile(
                        _prefill_forward, dynamic=None,
                        options=_compile_options(compile_kwargs, None))
                self.prefill_model = partial(fn, eager)

        self.scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=self.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False)

        if use_sp:
            self.sp_size = get_world_size()
        else:
            self.sp_size = 1

        self.sample_neg_prompt = config.sample_neg_prompt

        # T5 prompt-embedding cache. Same-prompt re-encodes hit this dict
        # instead of re-running the umt5-xxl encoder (~360 ms/call).
        # Keyed by sha256(prompt.utf8); value is the list returned by
        # T5EncoderModel.__call__ (already device-resident). Unbounded;
        # callers can clear via `pipe.clear_text_cache()` if needed.
        self._t5_cache: dict[str, list] = {}

        # Reset per generate() and flipped True after the first DiT forward.
        # Passed into model.forward as `cross_attn_first_call` to skip the
        # crossattn_cache["is_init"].item() sync inside WanCrossAttention.
        self._cross_attn_initialized: bool = False

    def seal_compiled_graphs(self):
        """Never compile again: unmatched calls run eagerly and are logged.

        A compile during play stalls the session for minutes (2026-09-26: a
        VLM-confirmed prompt_keep_recent transition hit an uncompiled graph
        variant and froze play for over two minutes). Call after warmup.
        """
        self._compile_sealed = True

    def _run_dit(self, model, **kwargs):
        eager = getattr(self.model, '_orig_mod', self.model)
        if not self._compile_sealed or model is eager:
            return model(**kwargs)
        try:
            with torch.compiler.set_stance("fail_on_recompile"):
                return model(**kwargs)
        except RuntimeError as exc:
            if "Detected recompile" not in str(exc):
                raise
            # Raised on frame entry, before any of the frame ran, so the KV
            # cache is untouched and the eager call below sees the same state.
            self.unsealed_calls += 1
            if self.unsealed_calls <= 5:
                logging.warning("compiled DiT has no graph for this call; ran "
                                "it eagerly instead of compiling (%d so far): %s",
                                self.unsealed_calls, exc)
        return eager(**kwargs)

    def clear_text_cache(self):
        """Drop all cached T5 prompt embeddings. Frees ~4 MB per entry."""
        self._t5_cache.clear()

    def prewarm(
        self,
        img,
        max_area: int = 480 * 832,
        frame_num: int = 81,
        chunk_size: int = 3,
        text_seq_len: int = 512,
    ):
        """Opt-in pre-warm. Run one dummy DiT forward at the same shape a
        subsequent generate() call will use, so CUDA kernels are autotuned,
        FSDP all-gathers happen, and Ulysses all-to-alls handshake — all
        outside the timed generate() window.

        Without this call, the first generate() pays a ~7s warmup tax in
        chunk 0 (CUDA lazy init, kernel autotuning, NCCL handshake). On
        8xH100 at 480*832/81 frames, calling prewarm() before the first
        generate() reduces generate()'s wall-clock by ~6.5s (~30%) with
        bit-identical output.

        Idempotent: subsequent calls on the same pipe are no-ops.
        Shape-keyed: if generate() is later invoked with a different shape,
        the autotuner will warm those kernels on demand in chunk 0 (no
        incorrect output, just the tax re-paid once).

        Args:
            img: PIL image or torch tensor — used only for its h/w to match
                generate()'s lat_h/lat_w derivation.
            max_area, frame_num, chunk_size: shape parameters; must match
                the subsequent generate() call to be effective.
            text_seq_len: T5 sequence length (defaults to config.text_len).

        Caller pattern:
            pipe = WanI2VCausal(...)
            pipe.prewarm(img, max_area=..., frame_num=...)
            # start your timer here
            video = pipe.generate(prompt, img, ...)
        """
        if self.infer_mode != "causal_fast":
            logging.info("prewarm is only supported for infer_mode='causal_fast'; skipping.")
            return
        if getattr(self, "_warmed", False):
            return

        cfg = self.config

        # Match generate()'s shape derivation exactly.
        F = frame_num
        h, w = (img.shape[1], img.shape[2]) if hasattr(img, 'shape') else (img.size[1], img.size[0])
        w, h = aligned_output_size(
            w, h, max_area,
            width_alignment=cfg.vae_stride[2] * cfg.patch_size[2],
            height_alignment=cfg.vae_stride[1] * cfg.patch_size[1],
        )
        lat_h, lat_w = h // cfg.vae_stride[1], w // cfg.vae_stride[2]
        lat_f = (F - 1) // cfg.vae_stride[0] + 1
        lat_f = int(lat_f - (lat_f % chunk_size))

        frame_seqlen = (lat_h * lat_w) // (cfg.patch_size[1] * cfg.patch_size[2])
        max_seq_len = chunk_size * frame_seqlen
        head_dim = cfg.dim // cfg.num_heads
        local_num_heads = cfg.num_heads // self.sp_size

        if self.local_attn_size > -1:
            kv_size = frame_seqlen * self.local_attn_size
        else:
            kv_size = frame_seqlen * lat_f

        transformer_dtype = self.pipe_dtype
        # generate() folds the VAE spatial stride into the Plücker channel
        # dim via rearrange 'f (h s1) (w s2) c -> (f h w) (c s1 s2)' with
        # s1=s2=vae_stride[1]=8, so control_dim=6 → 6 * 8 * 8 = 384.
        plucker_channels = 6 * cfg.vae_stride[1] * cfg.vae_stride[2]
        # T5 (umt5-xxl) hidden size; cross-attn projects t5_hidden → cfg.dim.
        t5_hidden = 4096

        warmup_self_kv = self._initialize_self_kv_cache(
            num_layers=cfg.num_layers,
            shape=[1, kv_size, local_num_heads, head_dim],
            dtype=transformer_dtype,
            device=self.device)
        warmup_cross_kv = self._initialize_crossattn_cache(
            num_layers=cfg.num_layers,
            shape=[1, text_seq_len, cfg.num_heads, head_dim],
            dtype=transformer_dtype,
            device=self.device)

        # `y` is concat([msk_4ch, vae_latent_16ch]) → 20 channels; combined
        # with latent's 16 ch at patch-embed concat, the DiT sees 36 ch in.
        dummy_latent = torch.zeros(
            16, chunk_size, lat_h, lat_w,
            device=self.device, dtype=torch.float32)
        dummy_y = torch.zeros(
            20, chunk_size, lat_h, lat_w,
            device=self.device, dtype=transformer_dtype)
        dummy_c2ws = torch.zeros(
            1, plucker_channels, chunk_size, lat_h, lat_w,
            device=self.device, dtype=self.param_dtype)
        dummy_context = torch.zeros(
            text_seq_len, t5_hidden,
            device=self.device, dtype=self.param_dtype)
        dummy_t = torch.tensor(
            [500.0], device=self.device, dtype=torch.float32)

        @contextmanager
        def _noop_no_sync():
            yield
        no_sync_model = getattr(self.model, 'no_sync', _noop_no_sync)

        if dist.is_initialized():
            torch.cuda.synchronize()
            dist.barrier()
        t0 = time.perf_counter()

        # Warm the same graph-stable kwargs shape the real rollout uses
        # (chunk-0 geometry; the steady-state eviction geometry still
        # compiles on first hit during the rollout).
        if self.sp_size == 1:
            plan, _, _ = plan_kv_write(
                0, 0, 0, max_seq_len, kv_size,
                self.sink_size * frame_seqlen, self.local_attn_size)
            plan_kwargs = {
                'kv_plan': plan,
                'rope_start': torch.zeros(
                    (), dtype=torch.long, device=self.device),
            }
        else:
            plan_kwargs = {}

        # Windowed sessions warm up chunk-0 (prefill) geometry, which the
        # rollout runs eagerly (see _denoise_chunk.model_for_forward) — use
        # the eager module so the compiled model's recompile budget stays
        # reserved for the steady-state graph.
        warm_model = (getattr(self.model, '_orig_mod', self.model)
                      if self.local_attn_size > -1 else self.model)
        with torch.amp.autocast('cuda', dtype=self.param_dtype), \
             torch.no_grad(), \
             no_sync_model():
            _ = warm_model(
                x=[dummy_latent],
                t=dummy_t,
                context=[dummy_context],
                seq_len=max_seq_len,
                y=[dummy_y],
                dit_cond_dict={"c2ws_plucker_emb": (dummy_c2ws,)},
                kv_cache=warmup_self_kv,
                crossattn_cache=warmup_cross_kv,
                current_start=0,
                max_attention_size=kv_size,
                frame_seqlen=frame_seqlen,
                **plan_kwargs,
            )

        if dist.is_initialized():
            torch.cuda.synchronize()
            dist.barrier()

        if (not dist.is_initialized()) or dist.get_rank() == 0:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            logging.info(f"WanI2VCausal.prewarm: {dt_ms:.0f} ms")

        del (warmup_self_kv, warmup_cross_kv, dummy_latent, dummy_y,
             dummy_c2ws, dummy_context, dummy_t)
        torch.cuda.empty_cache()
        self._warmed = True

    def _configure_model(self, model, use_sp, dit_fsdp, shard_fn,
                         convert_model_dtype):
        """
        Configures a model object. This includes setting evaluation modes,
        applying distributed parallel strategy, and handling device placement.

        Args:
            model (torch.nn.Module):
                The model instance to configure.
            use_sp (`bool`):
                Enable distribution strategy of sequence parallel.
            dit_fsdp (`bool`):
                Enable FSDP sharding for DiT model.
            shard_fn (callable):
                The function to apply FSDP sharding.
            convert_model_dtype (`bool`):
                Convert DiT model parameters dtype to 'config.param_dtype'.
                Only works without FSDP.

        Returns:
            torch.nn.Module:
                The configured model.
        """
        model.eval().requires_grad_(False)

        if use_sp:
            for block in model.blocks:
                block.self_attn.forward = types.MethodType(
                    sp_attn_forward_causal, block.self_attn)
            model.forward = types.MethodType(sp_dit_forward_causal, model)

        if dist.is_initialized():
            dist.barrier()

        if dit_fsdp:
            model = shard_fn(model)
        else:
            if convert_model_dtype:
                model.to(self.param_dtype)
            if not self.init_on_cpu:
                model.to(self.device)

        return model

    def _convert_flow_pred_to_x0(self, flow_pred: torch.Tensor, xt: torch.Tensor, timestep: torch.Tensor, scheduler) -> torch.Tensor:
        """
        Convert flow matching's prediction to x0 prediction.
        flow_pred: the prediction with shape [B, C, F, H, W]
        xt: the input noisy data with shape [B, C, F, H, W]
        timestep: the timestep with shape [B]

        pred = noise - x0
        x_t = (1-sigma_t) * x0 + sigma_t * noise
        we have x0 = x_t - sigma_t * pred
        """
        # use higher precision for calculations
        original_dtype = flow_pred.dtype
        flow_pred, xt, sigmas, timesteps = map(
            lambda x: x.double().to(flow_pred.device), [flow_pred, xt, scheduler.sigmas, scheduler.timesteps]
        )
        timestep_id = torch.argmin((timesteps - timestep).abs())
        sigma_t = sigmas[timestep_id].reshape(-1, 1, 1, 1)
        x0_pred = xt - sigma_t * flow_pred

        return x0_pred.to(original_dtype)

    def _encode_prompt(self, input_prompt, offload_model=True):
        """T5-encode a prompt with per-pipe caching. Bit-identical reuse:
        a cache hit returns the same tensor object as the prior call."""
        cache_key = hashlib.sha256(input_prompt.encode('utf-8')).hexdigest()
        if cache_key in self._t5_cache:
            return self._t5_cache[cache_key]
        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context = self.text_encoder([input_prompt], self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context = self.text_encoder([input_prompt], torch.device('cpu'))
            context = [t.to(self.device) for t in context]
        self._t5_cache[cache_key] = context
        return context

    def _plucker_from_relposes(self, c2ws_rel, Ks, h, w, lat_f, lat_h, lat_w):
        """Build the [1, C, lat_f, lat_h, lat_w] Plücker conditioning tensor
        from framewise-relative c2w poses (on device) and per-frame
        intrinsics. Folds the VAE spatial stride into the channel dim so it
        lines up with the DiT patch embed. Shared by the offline rollout and
        the interactive session (there fed one chunk at a time)."""
        emb = get_plucker_embeddings(c2ws_rel, Ks, h, w)
        emb = rearrange(
            emb,
            'f (h c1) (w c2) c -> (f h w) (c c1 c2)',
            c1=int(h // lat_h),
            c2=int(w // lat_w),
        )
        emb = emb[None, ...]  # [b, f*h*w, c]
        return rearrange(
            emb, 'b (f h w) c -> b c f h w',
            f=lat_f, h=lat_h, w=lat_w).to(self.param_dtype)

    def _denoise_chunk(self, current_latent, kwargs, timesteps, seed_g,
                       skip_cache_update, offload_model,
                       kv_state=None, chunk_token_start=0, x0_fn=None):
        """Few-step distilled denoise of one latent chunk, plus the optional
        clean-x0 KV-cache re-forward. Advances the self/cross KV caches in
        `kwargs` in place; returns the chunk's x0 latent. This is THE causal
        rollout step — the offline loop and the interactive session both call
        it, so the diffusion math lives in exactly one place.

        kv_state ([global_end, local_end] list, single-GPU only): enables the
        graph-stable path — each DiT forward gets a Python-int KV write plan
        (plan_kv_write) instead of doing per-layer .item() syncs, and
        kwargs['current_start'] must then be 0 (the real chunk offset comes
        in via chunk_token_start; a varying int arg would recompile the
        graph). Mutated in place across chunks.

        x0_fn, if given, maps the chunk's clean x0 before it is cached and
        returned (the session latent guard)."""
        if offload_model:
            torch.cuda.empty_cache()

        # The camera modulation is the same for every forward of this chunk;
        # evaluate it once (WanModelFast.camera_modulation). Single GPU only:
        # the sequence-parallel forward splits the tokens itself.
        cond = kwargs.get('dit_cond_dict')
        eager = getattr(self.model, '_orig_mod', self.model)
        if (self.sp_size == 1 and cond and "c2ws_plucker_emb" in cond
                and hasattr(eager, 'camera_modulation')):
            kwargs = dict(kwargs, dit_cond_dict={
                "cam_mod": eager.camera_modulation(cond["c2ws_plucker_emb"])})

        if kv_state is not None:
            num_new = current_latent.shape[1] * kwargs['frame_seqlen']
            kv_size = kwargs['kv_cache'][0]['k'].shape[1]
            sink_tokens = self.sink_size * kwargs['frame_seqlen']

        def next_plan():
            if kv_state is None:
                return {}
            plan, kv_state[0], kv_state[1] = plan_kv_write(
                kv_state[0], kv_state[1], chunk_token_start, num_new,
                kv_size, sink_tokens, self.local_attn_size)
            return {'kv_plan': plan}

        def model_for_forward():
            # Prefill chunks (cache not yet full) each have a distinct
            # write/attention geometry — compiling them burns ~3 min of
            # Inductor time apiece and blows the recompile limit before the
            # steady-state graph (the one that runs forever) ever compiles.
            # They run once per session, so route them to the eager module
            # and let torch.compile see only the constant steady geometry.
            if (kv_state is not None and self.local_attn_size > -1
                    and kv_state[1] < kv_size):
                if self.prefill_model is not None:
                    return self.prefill_model
                return getattr(self.model, '_orig_mod', self.model)
            return self.model

        for timestep_idx in range(len(timesteps)):
            latent_model_input = [current_latent.to(self.device)]
            current_timestep = [timesteps[timestep_idx]]
            timestep = torch.stack(current_timestep).to(self.device)

            model = model_for_forward()  # before next_plan() advances state
            noise_pred = self._run_dit(
                model,
                x=latent_model_input, t=timestep,
                cross_attn_first_call=not self._cross_attn_initialized,
                **next_plan(), **kwargs)[0]
            self._cross_attn_initialized = True

            if offload_model:
                torch.cuda.empty_cache()

            x0 = self._convert_flow_pred_to_x0(
                flow_pred=noise_pred,
                xt=current_latent,
                timestep=current_timestep[0],
                scheduler=self.scheduler,
            )

            if timestep_idx < len(timesteps) - 1:
                next_timestep = timesteps[timestep_idx + 1]
                current_latent = self.scheduler.add_noise(
                    x0,
                    torch.randn(x0.shape, generator=seed_g,
                                device=x0.device, dtype=x0.dtype),
                    next_timestep)
            else:
                # note return x0
                break

        # Update kv cache with clean-x0 KV. skip_cache_update drops this
        # extra forward (~-20% compute); the cache then keeps the KV written
        # by the last denoise forward (input at the lowest-noise timestep) —
        # quality must be A/B'd, error compounds across the autoregressive
        # rollout.
        if x0_fn is not None:
            x0 = x0_fn(x0)
        if not skip_cache_update:
            context_timestep = [timesteps[-1] * 0.0]
            timestep = torch.stack(context_timestep).to(self.device)
            model = model_for_forward()  # before next_plan() advances state
            self._run_dit(model, x=[x0], t=timestep,
                          cross_attn_first_call=False,
                          **next_plan(), **kwargs)
        return x0


    def generate(self,
                 input_prompt,
                 img,
                 action_path,
                 chunk_size=3,
                 max_area=480 * 832,
                 frame_num=81,
                 timesteps_index=[0, 250, 500, 750],
                 shift=5.0,
                 seed=-1,
                 offload_model=True,
                 max_sequence_length=512,
                 max_attention_size=None,
                 skip_cache_update=False,
                 decode_per_chunk=False,):
        r"""
        Generates video frames from input image and text prompt.

        Dispatches to the mode-specific implementation according to
        `self.infer_mode`:
            - "causal_fast": distilled few-step sampling (`_generate_causal_fast`)
            - "causal_pretrain": 40-step CFG sampling (`_generate_causal_pretrain`)
        """
        gen_fn = (self._generate_causal_fast
                  if self.infer_mode == "causal_fast"
                  else self._generate_causal_pretrain)
        return gen_fn(
            input_prompt,
            img,
            action_path,
            chunk_size=chunk_size,
            max_area=max_area,
            frame_num=frame_num,
            timesteps_index=timesteps_index,
            shift=shift,
            seed=seed,
            offload_model=offload_model,
            max_sequence_length=max_sequence_length,
            max_attention_size=max_attention_size,
            skip_cache_update=skip_cache_update,
            decode_per_chunk=decode_per_chunk)

    def _generate_causal_fast(self,
                              input_prompt,
                              img,
                              action_path,
                              chunk_size=3,
                              max_area=480 * 832,
                              frame_num=81,
                              timesteps_index=[0, 179, 358, 679],
                              shift=5.0,
                              seed=-1,
                              offload_model=True,
                              max_sequence_length=512,
                              max_attention_size=None,
                              skip_cache_update=False,
                              decode_per_chunk=False,):
        r"""
        Generates video frames from input image and text prompt using diffusion process.

        Args:
            input_prompt (`str`):
                Text prompt for content generation.
            img (PIL.Image.Image):
                Input image tensor. Shape: [3, H, W]
            max_area (`int`, *optional*, defaults to 720*1280):
                Maximum pixel area for latent space calculation. Controls video resolution scaling
            frame_num (`int`, *optional*, defaults to 81):
                How many frames to sample from a video. The number should be 4n+1
            shift (`float`, *optional*, defaults to 5.0):
                Noise schedule shift parameter. Affects temporal dynamics
                [NOTE]: If you want to generate a 480p video, it is recommended to set the shift value to 3.0.
            sample_solver (`str`, *optional*, defaults to 'unipc'):
                Solver used to sample the video.
            sampling_steps (`int`, *optional*, defaults to 40):
                Number of diffusion sampling steps. Higher values improve quality but slow generation
            seed (`int`, *optional*, defaults to -1):
                Random seed for noise generation. If -1, use random seed
            offload_model (`bool`, *optional*, defaults to True):
                If True, offloads models to CPU during generation to save VRAM

        Returns:
            torch.Tensor:
                Generated video frames tensor. Dimensions: (C, N H, W) where:
                - C: Color channels (3 for RGB)
                - N: Number of frames (81)
                - H: Frame height (from max_area)
                - W: Frame width from max_area)
        """

        if input_prompt is not None and isinstance(input_prompt, str):
            batch_size = 1
        elif input_prompt is not None and isinstance(input_prompt, list):
            batch_size = len(input_prompt)
        else:
            batch_size = 1

        assert action_path is not None, "action_path is required"
        c2ws = np.load(os.path.join(action_path, "poses.npy")) # opencv coordinate
        len_c2ws = ((len(c2ws) - 1) // 4) * 4 + 1
        frame_num = ((frame_num - 1) // 4) * 4 + 1
        frame_num = min(frame_num, len_c2ws)
        c2ws = c2ws[:frame_num]

        # preprocess
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device)

        F = frame_num
        h, w = img.shape[1:]
        w, h = aligned_output_size(
            w, h, max_area,
            width_alignment=self.vae_stride[2] * self.patch_size[2],
            height_alignment=self.vae_stride[1] * self.patch_size[1],
        )
        lat_h, lat_w = h // self.vae_stride[1], w // self.vae_stride[2]
        lat_f = (F - 1) // self.vae_stride[0] + 1
        lat_f = int(lat_f - (lat_f % chunk_size))
        F = (lat_f - 1) * 4 + 1
        max_seq_len = chunk_size * lat_h * lat_w // (
            self.patch_size[1] * self.patch_size[2])
        max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size
        # Reset per-generate state: cross-attn K/V cache will be freshly
        # initialized below; the first DiT forward must compute and store.
        self._cross_attn_initialized = False

        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)
        noise = torch.randn(
            16,
            lat_f,
            lat_h,
            lat_w,
            dtype=torch.float32,
            generator=seed_g,
            device=self.device)

        msk = torch.ones(1, F, lat_h, lat_w, device=self.device)
        msk[:, 1:] = 0
        msk = torch.concat([
            torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]
        ],
                           dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]

        # 2. Prepare timesteps
        self.scheduler.set_timesteps(self.num_train_timesteps, shift=shift)
        timesteps = self.scheduler.timesteps[timesteps_index]

        # preprocess
        context = self._encode_prompt(input_prompt, offload_model)

        Ks = torch.from_numpy(np.load(os.path.join(action_path, "intrinsics.npy"))).float()

        # The provided intrinsics are for original image size (480p). We need to transform them according to the new image size (h, w).
        Ks = get_Ks_transformed(Ks,
                                height_org=480,
                                width_org=832,
                                height_resize=h,
                                width_resize=w,
                                height_final=h,
                                width_final=w)
        Ks = Ks[0]

        len_c2ws = len(c2ws)
        len_c2ws_ = int((len_c2ws - 1) // 4) + 1
        len_c2ws_ = int(len_c2ws_ - (len_c2ws_ % chunk_size))
        c2ws_infer = interpolate_camera_poses(
            src_indices=np.linspace(0, len_c2ws - 1, len_c2ws),
            src_rot_mat=c2ws[:, :3, :3],
            src_trans_vec=c2ws[:, :3, 3],
            tgt_indices=np.linspace(0, len_c2ws - 1, len_c2ws_),
        )
        c2ws_infer = compute_relative_poses(c2ws_infer, framewise=True)
        Ks = Ks.repeat(len(c2ws_infer), 1)

        c2ws_infer = c2ws_infer.to(self.device)
        Ks = Ks.to(self.device)
        wasd_action = None
        c2ws_plucker_emb = self._plucker_from_relposes(
            c2ws_infer, Ks, h, w, lat_f, lat_h, lat_w)
        if wasd_action is not None:
            wasd_action_tensor = wasd_action[:, None, None, :].repeat(1, h, w, 1) # [f, h, w, 3]
            wasd_action_tensor = rearrange(
                wasd_action_tensor,
                'f (h c1) (w c2) c -> (f h w) (c c1 c2)',
                c1=int(h // lat_h),
                c2=int(w // lat_w),
            )
            wasd_action_tensor = wasd_action_tensor[None, ...] # [b, f*h*w, c]
            wasd_action_tensor = rearrange(wasd_action_tensor, 'b (f h w) c -> b c f h w', f=lat_f, h=lat_h, w=lat_w).to(self.param_dtype)
            c2ws_plucker_emb = torch.cat([c2ws_plucker_emb, wasd_action_tensor], dim=1)

        y = self.vae.encode([
            torch.concat([
                torch.nn.functional.interpolate(
                    img[None].cpu(), size=(h, w), mode='bicubic').transpose(
                        0, 1),
                torch.zeros(3, F - 1, h, w)
            ],
                         dim=1).to(self.device)
        ])[0]
        y = torch.concat([msk, y])

        @contextmanager
        def noop_no_sync():
            yield

        no_sync_model = getattr(self.model, 'no_sync', noop_no_sync)

        # Initialize KV cache to all zeros
        model_args = self.model.config
        transformer_dtype = self.pipe_dtype
        frame_seqlen = int(noise.shape[-2] * noise.shape[-1]// 4)
        if self.local_attn_size > -1:
            kv_size = frame_seqlen * self.local_attn_size
        else:
            kv_size = frame_seqlen * lat_f
        head_dim = model_args.dim // model_args.num_heads
        local_num_heads = model_args.num_heads // self.sp_size
        self_kv_shape = [batch_size, kv_size, local_num_heads, head_dim]
        self_kv_cache = self._initialize_self_kv_cache(num_layers=model_args.num_layers,
                                                       shape=self_kv_shape,
                                                       dtype=transformer_dtype,
                                                       device=self.device)
        cross_kv_shape = [batch_size, max_sequence_length, model_args.num_heads, head_dim]
        cross_kv_cache = self._initialize_crossattn_cache(num_layers=model_args.num_layers,
                                                          shape=cross_kv_shape,
                                                          dtype=transformer_dtype,
                                                          device=self.device)
        # evaluation mode
        with (
                torch.amp.autocast('cuda', dtype=self.param_dtype),
                torch.no_grad(),
                no_sync_model(),
        ):
            # sample videos
            latent = noise
            latents_chunk = latent.split(chunk_size, dim=1) # [c, f, h, w]
            condition_chunk = y.split(chunk_size, dim=1)
            c2ws_plucker_emb_chunk = c2ws_plucker_emb.split(chunk_size, dim=2)
            num_inference_chunk = len(latents_chunk)
            pred_latent_chunks = []
            chunk_events = []
            decode_events = []
            # Graph-stable path (single GPU): KV bookkeeping as Python ints
            # + RoPE offset as a reused 0-dim tensor, so torch.compile keeps
            # one graph across chunks. SP keeps the legacy in-model path.
            use_plan = self.sp_size == 1
            kv_state = [0, 0] if use_plan else None
            rope_start_t = (self._mark_static(
                torch.zeros((), dtype=torch.long, device=self.device))
                if use_plan else None)
            for chunk_id in tqdm(range(num_inference_chunk)):
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                current_latent = latents_chunk[chunk_id]
                current_condition = condition_chunk[chunk_id]
                current_c2ws_plucker_emb = c2ws_plucker_emb_chunk[chunk_id]

                dit_cond_dict = {
                    "c2ws_plucker_emb": current_c2ws_plucker_emb.chunk(1, dim=0),
                }

                token_start = chunk_id * chunk_size * frame_seqlen
                kwargs = {
                    'context': [context[0]],
                    'seq_len': max_seq_len,
                    'y': [current_condition],
                    'dit_cond_dict': dit_cond_dict,
                    'kv_cache': self_kv_cache,
                    'crossattn_cache': cross_kv_cache,
                    'current_start': 0 if use_plan else token_start,
                    'max_attention_size': kv_size if max_attention_size is None else max_attention_size,
                    'frame_seqlen': frame_seqlen,
                }
                if use_plan:
                    rope_start_t.fill_(chunk_id * chunk_size)
                    kwargs['rope_start'] = rope_start_t

                x0 = self._denoise_chunk(
                    current_latent, kwargs, timesteps, seed_g,
                    skip_cache_update, offload_model,
                    kv_state=kv_state, chunk_token_start=token_start)
                pred_latent_chunks.append(x0)

                ev_end.record()
                chunk_events.append((ev_start, ev_end))

                # ponytail: independent per-chunk decode, measurement only —
                # no causal-VAE streaming state across chunk boundaries, and
                # the result is discarded (final one-pass decode below is
                # unchanged). Real streaming decode lands with the
                # interactive session (Phase 1).
                if decode_per_chunk and self.rank == 0:
                    dv_start = torch.cuda.Event(enable_timing=True)
                    dv_end = torch.cuda.Event(enable_timing=True)
                    dv_start.record()
                    self.vae_decoder.decode([x0])
                    dv_end.record()
                    decode_events.append((dv_start, dv_end))

            torch.cuda.synchronize()
            chunk_ms = [s.elapsed_time(e) for s, e in chunk_events]
            if self.rank == 0 and len(chunk_ms) > 1:
                steady = chunk_ms[1:]  # chunk 0 pays warmup/autotune tax
                avg = sum(steady) / len(steady)
                logging.info(
                    f"chunk_avg_ms={avg:.0f} (n={len(steady)}, "
                    f"chunk0={chunk_ms[0]:.0f}ms) "
                    f"implied_fps={chunk_size * 4 * 1000 / avg:.1f}")
                if len(decode_events) > 1:
                    decode_ms = [
                        s.elapsed_time(e) for s, e in decode_events]
                    d_avg = sum(decode_ms[1:]) / len(decode_ms[1:])
                    total = avg + d_avg
                    logging.info(
                        f"decode_avg_ms={d_avg:.0f} "
                        f"total_chunk_ms={total:.0f} "
                        f"implied_fps_with_decode="
                        f"{chunk_size * 4 * 1000 / total:.1f}")

            pred_latent_chunks = torch.cat(pred_latent_chunks, dim=1)

            if offload_model:
                self.model.cpu()
                torch.cuda.empty_cache()

            if self.rank == 0:
                videos = self.vae_decoder.decode([pred_latent_chunks])

        # del noise, latent, x0
        # del sample_scheduler
        if offload_model:
            gc.collect()
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        return videos[0] if self.rank == 0 else None

    # ------------------------------------------------------------------ #
    # Interactive session (Phase 1): drive the same causal_fast rollout   #
    # chunk-by-chunk from LIVE input instead of a whole action file.      #
    # The WebRTC server (Phase 2) owns the input→pose integration and     #
    # calls begin_causal_session / session_step / session_update_prompt.  #
    # ------------------------------------------------------------------ #
    def begin_causal_session(self,
                             input_prompt,
                             img,
                             intrinsics,
                             chunk_size=4,
                             max_area=480 * 832,
                             timesteps_index=(0, 250, 500, 750),
                             shift=5.0,
                             seed=-1,
                             offload_model=False,
                             max_sequence_length=512,
                             max_attention_size=None,
                             skip_cache_update=False):
        """Open a live rollout. Returns a session (SimpleNamespace) holding the
        KV caches, scheduler timesteps, and image/text conditioning. Drive it
        with session_step(session, plucker_chunk); swap the world prompt with
        session_update_prompt. infer_mode must be 'causal_fast'.

        `intrinsics`: fx,fy,cx,cy for the 480x832 reference frame — np array of
        shape [.,4] or [4] (same file the offline path loads as intrinsics.npy).
        """
        assert self.infer_mode == "causal_fast", \
            "interactive session requires infer_mode='causal_fast'"

        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device)
        h, w = img.shape[1:]
        w, h = aligned_output_size(
            w, h, max_area,
            width_alignment=self.vae_stride[2] * self.patch_size[2],
            height_alignment=self.vae_stride[1] * self.patch_size[1],
        )
        lat_h, lat_w = h // self.vae_stride[1], w // self.vae_stride[2]
        frame_seqlen = (lat_h * lat_w) // (self.patch_size[1] * self.patch_size[2])
        max_seq_len = int(math.ceil(
            chunk_size * frame_seqlen / self.sp_size)) * self.sp_size

        self._cross_attn_initialized = False
        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)

        self.scheduler.set_timesteps(self.num_train_timesteps, shift=shift)
        timesteps = self.scheduler.timesteps[list(timesteps_index)]

        # Keep one stable context tensor for the lifetime of the session.
        # Replacing this object on every prompt switch creates compile guards;
        # session_update_prompt copies cached T5 output into this buffer.
        encoded_context = self._encode_prompt(input_prompt, offload_model)
        context_buffer = encoded_context[0].new_zeros(
            (int(self.config.text_len), encoded_context[0].size(1)))
        context_buffer[:encoded_context[0].size(0)].copy_(encoded_context[0])
        context = [self._mark_static(context_buffer)]

        Ks = torch.as_tensor(np.asarray(intrinsics), dtype=torch.float32)
        if Ks.ndim == 1:
            Ks = Ks[None, :]
        Ks = get_Ks_transformed(Ks, height_org=480, width_org=832,
                                height_resize=h, width_resize=w,
                                height_final=h, width_final=w)[0:1].to(self.device)

        # Conditioning + noise horizon, mirroring the offline 81-frame
        # rollout bitwise. The old y_empty=zeros shortcut assumed the model
        # ignores the latent channels wherever mask=0 — measurably false:
        # same-seed parity showed MAE 42 vs offline with high-frequency
        # artifacts compounding over the rollout (07-19). Offline conditions
        # chunks >= 1 on the causal-VAE latent of BLACK frames (which is
        # neither zero nor time-constant — the image transient decays through
        # it), so the session pre-encodes the same horizon and, past it,
        # reuses the last (settled) chunk. Noise for the horizon is drawn in
        # the same single randn call offline uses — same generator stream,
        # same values.
        hor_lat = (81 - 1) // self.vae_stride[0] + 1
        hor_lat = int(hor_lat - (hor_lat % chunk_size))
        f_hor = (hor_lat - 1) * 4 + 1
        noise_hor = torch.randn(
            16, hor_lat, lat_h, lat_w,
            dtype=torch.float32, generator=seed_g, device=self.device)
        lat_hor = self.vae.encode([
            torch.concat([
                torch.nn.functional.interpolate(
                    img[None].cpu(), size=(h, w), mode='bicubic').transpose(0, 1),
                torch.zeros(3, f_hor - 1, h, w),
            ], dim=1).to(self.device)
        ])[0]
        msk_first = torch.zeros(4, chunk_size, lat_h, lat_w, device=self.device)
        msk_first[:, 0] = 1.0
        y_first = torch.concat([msk_first, lat_hor[:, :chunk_size]])
        msk_zero = torch.zeros(4, chunk_size, lat_h, lat_w, device=self.device)
        y_chunks = [
            torch.concat([msk_zero, lat_hor[:, i:i + chunk_size]])
            for i in range(chunk_size, hor_lat, chunk_size)
        ]

        model_args = self.model.config
        head_dim = model_args.dim // model_args.num_heads
        local_num_heads = model_args.num_heads // self.sp_size
        if self.local_attn_size > -1:
            kv_size = frame_seqlen * self.local_attn_size
        else:
            # ponytail: unbounded rollout needs a bounded window. With
            # local_attn_size=-1 the cache would grow without limit — require
            # a positive local_attn_size for interactive sessions.
            raise ValueError(
                "interactive session needs local_attn_size > -1 (bounded "
                "KV window); pass e.g. --local_attn_size 18")
        self_kv_cache = self._initialize_self_kv_cache(
            num_layers=model_args.num_layers,
            shape=[1, kv_size, local_num_heads, head_dim],
            dtype=self.pipe_dtype, device=self.device)
        cross_kv_cache = self._initialize_crossattn_cache(
            num_layers=model_args.num_layers,
            shape=[1, max_sequence_length, model_args.num_heads, head_dim],
            dtype=self.pipe_dtype, device=self.device)

        return types.SimpleNamespace(
            context=context, timesteps=timesteps, seed_g=seed_g,
            self_kv_cache=self_kv_cache, cross_kv_cache=cross_kv_cache,
            y_first=y_first, y_chunks=y_chunks, noise_hor=noise_hor,
            hor_lat=hor_lat, Ks=Ks,
            lat_h=lat_h, lat_w=lat_w, h=h, w=w, chunk_size=chunk_size,
            frame_seqlen=frame_seqlen, kv_size=kv_size, max_seq_len=max_seq_len,
            max_attention_size=max_attention_size,
            skip_cache_update=skip_cache_update, offload_model=offload_model,
            chunk_id=0,
            # graph-stable path state (see _denoise_chunk): int KV
            # bookkeeping + reused RoPE offset tensor, single GPU only.
            kv_state=[0, 0] if self.sp_size == 1 else None,
            rope_start_t=(self._mark_static(
                torch.zeros((), dtype=torch.long, device=self.device))
                if self.sp_size == 1 else None),
            # Frames subtracted from absolute time for RoPE (see
            # _session_rope_start) and the absolute frame whose K/V sink
            # slot 0 holds (see _session_sink_moved).
            rope_base=0, sink_frame=0,
            # Latent guard (see _session_guard_latent): per-chunk channel
            # stats of recent x0 latents and the sink chunks' reference.
            latent_stats={}, latent_ref=None,
            latent_ref_chunks=range(0, (max(self.sink_size, 1) - 1) // chunk_size + 1),
            latent_guard=(float(os.getenv('LINGBOT_LATENT_GUARD_MEAN', '0.35')),
                          float(os.getenv('LINGBOT_LATENT_GUARD_STD', '1.25')))
            if os.getenv('LINGBOT_LATENT_GUARD', '1') == '1' else None,
            latent_track=(int(os.getenv('LINGBOT_LATENT_GUARD_TRACK_CHUNKS', '24')),
                          float(os.getenv('LINGBOT_LATENT_GUARD_TRACK_RATE', '0.25'))),
            latent_track_until=0,
            pending_image_condition=None)

    def session_plucker(self, session, c2ws_rel):
        """Build one chunk's Plücker conditioning from framewise-relative c2w
        poses (Tensor [chunk_size, 4, 4], on any device). The server produces
        these from live WASD/mouse via its pose integrator + a fixed
        translation scale calibrated on the GPU box."""
        c2ws_rel = c2ws_rel.to(self.device)
        return self._plucker_from_relposes(
            c2ws_rel, session.Ks, session.h, session.w,
            session.chunk_size, session.lat_h, session.lat_w)

    def session_prepare_prompt(self, session, input_prompt):
        """T5-encode and cache one authored prompt before live rollout.

        Story controllers call this during session setup so a later switch
        only performs a device-local copy into the graph-stable context
        buffer. The returned cache entry must not be mutated by callers.
        """
        encoded = self._encode_prompt(input_prompt, session.offload_model)
        target = session.context[0]
        if (len(encoded) != 1
                or encoded[0].ndim != 2
                or encoded[0].size(0) > target.size(0)
                or encoded[0].size(1) != target.size(1)
                or encoded[0].dtype != target.dtype
                or encoded[0].device != target.device):
            raise ValueError(
                "prepared prompt context is incompatible with the session: "
                f"{[tuple(item.shape) for item in encoded]} vs "
                f"{[tuple(item.shape) for item in session.context]}"
            )
        return encoded

    def session_apply_prepared_prompt(self, session, encoded):
        """Apply a previously encoded prompt without running T5 mid-rollout."""
        target = session.context[0]
        if (len(encoded) != 1
                or encoded[0].ndim != 2
                or encoded[0].size(0) > target.size(0)
                or encoded[0].size(1) != target.size(1)
                or encoded[0].dtype != target.dtype
                or encoded[0].device != target.device):
            raise ValueError("prepared prompt context is incompatible with the session")
        target.zero_()
        target[:encoded[0].size(0)].copy_(encoded[0])
        self._cross_attn_initialized = False

    def session_update_prompt(self, session, input_prompt):
        """Swap the world prompt while preserving context tensor identity."""
        encoded = self.session_prepare_prompt(session, input_prompt)
        self.session_apply_prepared_prompt(session, encoded)

    @staticmethod
    def _validate_session_image_condition(session, condition):
        reference = session.y_first
        if tuple(condition.shape) != tuple(reference.shape):
            raise ValueError(
                f"image condition shape {tuple(condition.shape)} != "
                f"{tuple(reference.shape)}"
            )
        if condition.dtype != reference.dtype:
            raise ValueError(
                f"image condition dtype {condition.dtype} != {reference.dtype}"
            )
        if condition.device != reference.device:
            raise ValueError(
                f"image condition device {condition.device} != {reference.device}"
            )

    def session_prepare_image_anchor(self, session, image):
        """Pre-encode a one-shot I2V condition before streaming starts.

        Full Wan VAE encoding is forbidden after chunk 0 because it can
        disturb causal feature-cache state. Story controllers prepare every
        authored anchor at bind time, then queue one at a transition boundary.
        """
        if session.chunk_id != 0:
            raise RuntimeError(
                "image anchors must be prepared before the first session step"
            )
        from PIL import Image, ImageOps

        resized = ImageOps.fit(
            image,
            (session.w, session.h),
            method=Image.Resampling.BICUBIC,
            centering=(0.5, 0.5),
        )
        image_tensor = TF.to_tensor(resized).sub_(0.5).div_(0.5)
        pixels = (session.chunk_size - 1) * self.vae_stride[0] + 1
        pixel_video = torch.concat([
            image_tensor.unsqueeze(1),
            torch.zeros(3, pixels - 1, session.h, session.w),
        ], dim=1).to(session.y_first.device)
        latent = self.vae.encode([pixel_video])[0]
        pattern = torch.zeros(
            session.chunk_size,
            dtype=session.y_first.dtype,
            device=session.y_first.device,
        )
        pattern[0] = 1
        mask = pattern.view(1, session.chunk_size, 1, 1).expand(
            4, session.chunk_size, session.lat_h, session.lat_w).clone()
        condition = torch.concat([mask, latent]).to(
            dtype=session.y_first.dtype,
            device=session.y_first.device,
        )
        self._validate_session_image_condition(session, condition)
        return condition

    # Rows in the model's RoPE frequency table (rope_params(1024, ...)).
    ROPE_TABLE_FRAMES = 1024

    def _session_sink_moved(self, session, frame, scene_change=False):
        """Sink slot 0 now holds the K/V of absolute latent frame `frame`.

        The latent guard's reference becomes the chunks the sink holds. A
        scene change that kept the old scene's recent chunks keeps the old
        reference but lets it track the new scene for a while instead (see
        _session_guard_latent).
        """
        cs = session.chunk_size
        session.sink_frame = frame
        if scene_change and session.latent_ref is not None:
            session.latent_track_until = session.chunk_id + session.latent_track[0]
            return
        session.latent_ref = None
        session.latent_track_until = 0
        session.latent_ref_chunks = range(
            frame // cs, (frame + max(self.sink_size, 1) - 1) // cs + 1)

    def _session_guard_latent(self, session, x0):
        """Keep a chunk's latent channel statistics near the sink's.

        Long rollouts drift the same way every time (still camera or
        walking, FP8 or BF16, any seed): a few latent channels' means walk
        off by more than one standard deviation and contrast grows, which
        decodes as saturated purple skies and banded water after ~25 chunks
        (2026-09-26, H100). Clean memory is what the sink holds, so its
        chunks' per-channel mean/std are the reference: a chunk whose
        channel mean leaves ref_mean +- mean_band * ref_std, or whose std
        exceeds std_band * ref_std, is moved back to the band edge before
        it is cached and decoded. Anything inside the band is untouched, and
        the reference follows every sink move (see _session_sink_moved), so
        committed scene changes carry their own statistics.
        """
        x = x0.float()
        mean = x.mean(dim=(1, 2, 3))
        std = x.std(dim=(1, 2, 3))
        target = None
        if (session.latent_guard is not None and session.latent_ref is not None
                and session.chunk_id not in session.latent_ref_chunks):
            mean_band, std_band = session.latent_guard
            ref_mean, ref_std = session.latent_ref
            target = (torch.minimum(
                          torch.maximum(mean, ref_mean - mean_band * ref_std),
                          ref_mean + mean_band * ref_std),
                      torch.minimum(std, ref_std * std_band))
        # References are built from what gets cached, i.e. after the guard.
        cached = target or (mean, std)
        session.latent_stats[session.chunk_id] = cached
        for old in [c for c in session.latent_stats
                    if c < session.chunk_id - 16]:
            del session.latent_stats[old]
        chunks = session.latent_ref_chunks
        if (session.latent_ref is None and len(chunks)
                and all(c in session.latent_stats for c in chunks)):
            session.latent_ref = tuple(
                torch.stack([session.latent_stats[c][i] for c in chunks]).mean(0)
                for i in (0, 1))
        elif session.latent_ref is not None and session.chunk_id < session.latent_track_until:
            # After a committed scene change the reference follows what is
            # cached, at most rate * band per chunk, so the new scene can
            # form; the guard freezes it again once the window closes.
            rate = session.latent_track[1]
            session.latent_ref = tuple(
                ref + rate * (value - ref)
                for ref, value in zip(session.latent_ref, cached))
        if target is None:
            return x0
        shape = (-1, 1, 1, 1)
        x = ((x - mean.view(shape)) * (target[1] / std).view(shape)
             + target[0].view(shape))
        return x.to(x0.dtype)

    @torch.no_grad()
    def _session_rope_start(self, session):
        """RoPE start frame for the next chunk (single-GPU plan path).

        The model's temporal RoPE table has ROPE_TABLE_FRAMES rows and
        absolute time grows by chunk_size every chunk, so at chunk_size 3 a
        session would index past it at chunk ~341 (about 10 minutes of play)
        and fail with a device-side assert. Before that, time is rebased:
        every cached key's time pairs are rotated back by the same number of
        frames and the query starts hor_lat frames in. RoPE attention only
        depends on relative positions, so the rollout continues as before
        (up to one bf16 rounding of the cached keys).
        """
        cs = session.chunk_size
        frame = session.chunk_id * cs
        if frame - session.rope_base + cs > self.ROPE_TABLE_FRAMES:
            freqs = getattr(self.model, '_orig_mod', self.model).freqs_real
            pairs = 2 * rope_time_pairs(session.self_kv_cache[0]['k'].shape[-1])
            shift = frame - session.rope_base - session.hor_lat
            local_end = int(session.kv_state[1])
            for layer in session.self_kv_cache:
                k = layer['k'][:, :local_end]
                k[..., :pairs].copy_(rope_time_shifted(k, freqs, -shift))
            session.rope_base += shift
            logging.info("RoPE time rebased by %d frames at chunk %d",
                         shift, session.chunk_id)
        return frame - session.rope_base

    def session_reset_visual_kv(self, session):
        """Clear valid visual history while preserving absolute AR/RoPE time."""
        tokens_per_chunk = session.chunk_size * session.frame_seqlen
        current_start = session.chunk_id * tokens_per_chunk
        if session.kv_state is not None:
            old_global, old_local = session.kv_state
            if old_global != current_start:
                raise RuntimeError(
                    f"cache logical time {old_global} != {current_start}"
                )
            session.kv_state[:] = [current_start, 0]
            self._session_sink_moved(session, session.chunk_id * session.chunk_size)
        else:
            first = session.self_kv_cache[0]
            old_global = int(first['global_end_index'].item())
            old_local = int(first['local_end_index'].item())
            if old_global != current_start:
                raise RuntimeError(
                    f"cache logical time {old_global} != {current_start}"
                )
            for layer in session.self_kv_cache:
                indices = (
                    int(layer['global_end_index'].item()),
                    int(layer['local_end_index'].item()),
                )
                if indices != (old_global, old_local):
                    raise RuntimeError("self-KV layer indices diverged")
                layer['global_end_index'].fill_(current_start)
                layer['local_end_index'].fill_(0)
        return {
            'old_global_end': old_global,
            'old_local_tokens': old_local,
            'new_global_end': current_start,
            'new_local_tokens': 0,
        }

    def session_keep_recent_visual_kv(self, session, keep_chunks=3,
                                      keep_latent_reference=False):
        """Keep only recent visual K/V without resetting absolute time.

        This is the normal continuity transition primitive.  Unlike an image
        anchor it never injects a destination frame, and unlike a full reset it
        preserves the immediately preceding camera and scene geometry.  Older
        scene identity is removed so the new prompt can take effect without a
        long-lived start-scene sink pulling the rollout backwards.

        The latent guard's reference tracks the new scene for a while (a
        scene change) unless keep_latent_reference: memory-pressure
        compactions inside one scene keep the scene's reference as it is, or
        each one would let the guard's band ratchet along with the drift it
        is meant to stop.
        """
        from wan.modules.causal_ops import plan_recent_kv_compaction

        if session.chunk_id < keep_chunks:
            raise ValueError(
                f"session has {session.chunk_id} completed chunks, cannot keep "
                f"{keep_chunks}"
            )
        tokens_per_chunk = session.chunk_size * session.frame_seqlen
        expected_global_end = session.chunk_id * tokens_per_chunk
        if session.kv_state is not None:
            old_global_end = int(session.kv_state[0])
            old_local_end = int(session.kv_state[1])
        else:
            first = session.self_kv_cache[0]
            old_global_end = int(first['global_end_index'].item())
            old_local_end = int(first['local_end_index'].item())
        if old_global_end != expected_global_end:
            raise RuntimeError(
                f"cache logical time {old_global_end} != {expected_global_end}"
            )
        src_start, src_end, keep_tokens = plan_recent_kv_compaction(
            old_local_end,
            tokens_per_chunk,
            keep_chunks,
        )
        with torch.no_grad():
            for layer in session.self_kv_cache:
                if session.kv_state is None:
                    indices = (
                        int(layer['global_end_index'].item()),
                        int(layer['local_end_index'].item()),
                    )
                    if indices != (old_global_end, old_local_end):
                        raise RuntimeError("self-KV layer indices diverged")
                layer['k'][:, :keep_tokens].copy_(
                    layer['k'][:, src_start:src_end].clone()
                )
                layer['v'][:, :keep_tokens].copy_(
                    layer['v'][:, src_start:src_end].clone()
                )
                if session.kv_state is None:
                    layer['global_end_index'].fill_(expected_global_end)
                    layer['local_end_index'].fill_(keep_tokens)
        if session.kv_state is not None:
            session.kv_state[:] = [expected_global_end, keep_tokens]
            reference = (session.latent_ref, session.latent_ref_chunks,
                         session.latent_track_until)
            self._session_sink_moved(
                session, (session.chunk_id - keep_chunks) * session.chunk_size,
                scene_change=not keep_latent_reference)
            if keep_latent_reference:
                (session.latent_ref, session.latent_ref_chunks,
                 session.latent_track_until) = reference
        return {
            'old_global_end': old_global_end,
            'old_local_tokens': old_local_end,
            'kept_chunks': keep_chunks,
            'kept_tokens': keep_tokens,
            'dropped_tokens': old_local_end - keep_tokens,
            'new_global_end': expected_global_end,
            'new_local_tokens': keep_tokens,
        }

    def session_reanchor_sink(self, session):
        """Refill the pinned sink slots with the newest visual K/V.

        For transitions that keep the visual KV (prompt_only /
        anchor_keep_kv) the sink otherwise replays the start scene for the
        whole rollout. Call once the destination scene has generated at
        least sink_size latent frames. Returns a log dict, or None while
        there is not yet enough post-sink history — retry at the next
        chunk boundary.
        """
        sink_tokens = self.sink_size * session.frame_seqlen
        if session.kv_state is not None:
            local_end = int(session.kv_state[1])
        else:
            local_end = int(session.self_kv_cache[0]['local_end_index'].item())
            for layer in session.self_kv_cache:
                if int(layer['local_end_index'].item()) != local_end:
                    raise RuntimeError("self-KV layer indices diverged")
        span = plan_sink_reanchor(local_end, sink_tokens)
        if span is None:
            return None
        src_start, src_end = span
        with torch.no_grad():
            for layer in session.self_kv_cache:
                layer['k'][:, :sink_tokens].copy_(layer['k'][:, src_start:src_end])
                layer['v'][:, :sink_tokens].copy_(layer['v'][:, src_start:src_end])
        if session.kv_state is not None:
            self._session_sink_moved(
                session, session.chunk_id * session.chunk_size - self.sink_size)
        return {
            'sink_tokens': sink_tokens,
            'src_start': src_start,
            'src_end': src_end,
            'local_end': local_end,
        }

    def session_queue_image_anchor(
            self, session, condition, reset_visual_kv=False):
        """Queue one prepared anchor for exactly the next session_step."""
        if session.chunk_id == 0:
            raise ValueError("mid-rollout anchors cannot replace the initial image")
        if session.pending_image_condition is not None:
            raise RuntimeError("an image anchor is already pending")
        self._validate_session_image_condition(session, condition)
        reset = (self.session_reset_visual_kv(session)
                 if reset_visual_kv else None)
        if (not reset_visual_kv and session.kv_state is not None
                and session.latent_ref is not None):
            # A new scene arrives on top of the old memory: let the latent
            # guard's reference follow it (see _session_guard_latent).
            session.latent_track_until = (session.chunk_id
                                          + session.latent_track[0])
        session.pending_image_condition = condition
        return reset

    @torch.no_grad()
    def session_step(self, session, plucker_chunk):
        """Advance the rollout by one chunk given this chunk's Plücker
        conditioning. Returns decoded frames as a uint8 CPU tensor
        [T, H, W, 3] (T = chunk_size*4 for chunk 0's leading frame + ...;
        streaming-decoded so concatenating steps == a one-shot decode)."""
        cs = session.chunk_size
        lat_i = session.chunk_id * cs
        if lat_i + cs <= session.hor_lat:
            # Inside the pre-drawn horizon: bitwise-identical to offline.
            # Materialize each horizon slice with storage_offset=0 so the
            # first post-horizon noise tensor keeps the compiled input layout.
            noise = session.noise_hor[:, lat_i:lat_i + cs].clone()
        else:
            noise = torch.randn(16, cs, session.lat_h, session.lat_w,
                                dtype=torch.float32, generator=session.seed_g,
                                device=self.device)
        if session.pending_image_condition is not None:
            y = session.pending_image_condition
            # Consume before the GPU call. A failed session_step is fatal to
            # this live session and must not accidentally inject twice.
            session.pending_image_condition = None
        elif session.chunk_id == 0:
            y = session.y_first
        else:
            # Past the horizon, reuse the last (settled) black-latent chunk.
            y = session.y_chunks[min(session.chunk_id,
                                     len(session.y_chunks)) - 1]
        use_plan = session.kv_state is not None
        token_start = session.chunk_id * cs * session.frame_seqlen
        kwargs = {
            'context': [session.context[0]],
            'seq_len': session.max_seq_len,
            'y': [y],
            'dit_cond_dict': {"c2ws_plucker_emb": plucker_chunk.chunk(1, dim=0)},
            'kv_cache': session.self_kv_cache,
            'crossattn_cache': session.cross_kv_cache,
            'current_start': 0 if use_plan else token_start,
            'max_attention_size': (session.kv_size
                                   if session.max_attention_size is None
                                   else session.max_attention_size),
            'frame_seqlen': session.frame_seqlen,
        }
        if use_plan:
            session.rope_start_t.fill_(self._session_rope_start(session))
            kwargs['rope_start'] = session.rope_start_t
        with torch.amp.autocast('cuda', dtype=self.param_dtype):
            x0 = self._denoise_chunk(
                noise, kwargs, session.timesteps, session.seed_g,
                session.skip_cache_update, session.offload_model,
                kv_state=session.kv_state, chunk_token_start=token_start,
                x0_fn=(lambda x0: self._session_guard_latent(session, x0))
                if use_plan else None)
            frames = self.vae_decoder.decode_stream(
                [x0], reset=(session.chunk_id == 0))[0]  # [3, T, h, w] in [-1,1]
        session.chunk_id += 1
        frames = ((frames + 1.0) / 2.0 * 255.0).clamp_(0, 255).byte()
        return frames.permute(1, 2, 3, 0).contiguous().cpu()  # [T, H, W, 3]

    def _generate_causal_pretrain(self,
                                  input_prompt,
                                  img,
                                  action_path,
                                  chunk_size=3,
                                  max_area=480 * 832,
                                  frame_num=81,
                                  timesteps_index=None,
                                  shift=5.0,
                                  seed=-1,
                                  offload_model=True,
                                  max_sequence_length=512,
                                  max_attention_size=None,
                                  skip_cache_update=False,
                                  decode_per_chunk=False,):
        r"""
        Generates video frames with the pretrained causal model using
        40-step CFG sampling per chunk. `timesteps_index`,
        `skip_cache_update` and `decode_per_chunk` are unused in this mode
        (kept for signature compatibility with `generate`).
        """
        guide_scale = 5.0
        n_prompt = "画面突变，色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

        if input_prompt is not None and isinstance(input_prompt, list):
            batch_size = len(input_prompt)
        else:
            batch_size = 1

        if action_path is not None:
            c2ws = np.load(os.path.join(action_path, "poses.npy"))  # opencv coordinate
            len_c2ws = ((len(c2ws) - 1) // 4) * 4 + 1
            frame_num = ((frame_num - 1) // 4) * 4 + 1
            frame_num = min(frame_num, len_c2ws)
            c2ws = c2ws[:frame_num]

        # preprocess
        img = TF.to_tensor(img).sub_(0.5).div_(0.5).to(self.device)

        F = frame_num
        h, w = img.shape[1:]
        w, h = aligned_output_size(
            w, h, max_area,
            width_alignment=self.vae_stride[2] * self.patch_size[2],
            height_alignment=self.vae_stride[1] * self.patch_size[1],
        )
        lat_h, lat_w = h // self.vae_stride[1], w // self.vae_stride[2]
        lat_f = (F - 1) // self.vae_stride[0] + 1
        lat_f = int(lat_f - (lat_f % chunk_size))
        F = (lat_f - 1) * 4 + 1
        max_seq_len = chunk_size * lat_h * lat_w // (
            self.patch_size[1] * self.patch_size[2])
        max_seq_len = int(math.ceil(max_seq_len / self.sp_size)) * self.sp_size
        seed = seed if seed >= 0 else random.randint(0, sys.maxsize)
        seed_g = torch.Generator(device=self.device)
        seed_g.manual_seed(seed)
        noise = torch.randn(
            16, lat_f, lat_h, lat_w,
            dtype=torch.float32, generator=seed_g, device=self.device)

        msk = torch.ones(1, F, lat_h, lat_w, device=self.device)
        msk[:, 1:] = 0
        msk = torch.concat([
            torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]
        ], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]

        # 2. Prepare timesteps (scheduler object created once, state reset per chunk)
        sample_scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=self.num_train_timesteps, shift=1, use_dynamic_shifting=False)

        # preprocess text: cond + uncond
        if not self.t5_cpu:
            self.text_encoder.model.to(self.device)
            context      = self.text_encoder([input_prompt], self.device)
            context_null = self.text_encoder([n_prompt],     self.device)
            if offload_model:
                self.text_encoder.model.cpu()
        else:
            context      = self.text_encoder([input_prompt], torch.device('cpu'))
            context_null = self.text_encoder([n_prompt],     torch.device('cpu'))
            context      = [t.to(self.device) for t in context]
            context_null = [t.to(self.device) for t in context_null]

        # cam preparation (only if action_path is provided)
        c2ws_plucker_emb = None
        if action_path is not None:
            Ks = torch.from_numpy(np.load(os.path.join(action_path, "intrinsics.npy"))).float()
            Ks = get_Ks_transformed(Ks,
                                    height_org=480, width_org=832,
                                    height_resize=h, width_resize=w,
                                    height_final=h, width_final=w)
            Ks = Ks[0]

            len_c2ws = len(c2ws)
            len_c2ws_ = int((len_c2ws - 1) // 4) + 1
            len_c2ws_ = int(len_c2ws_ - (len_c2ws_ % chunk_size))
            c2ws_infer = interpolate_camera_poses(
                src_indices=np.linspace(0, len_c2ws - 1, len_c2ws),
                src_rot_mat=c2ws[:, :3, :3],
                src_trans_vec=c2ws[:, :3, 3],
                tgt_indices=np.linspace(0, len_c2ws - 1, len_c2ws_),
            )
            c2ws_infer = compute_relative_poses(c2ws_infer, framewise=True)
            Ks = Ks.repeat(len(c2ws_infer), 1)

            c2ws_infer = c2ws_infer.to(self.device)
            Ks = Ks.to(self.device)
            c2ws_plucker_emb = get_plucker_embeddings(c2ws_infer, Ks, h, w)
            c2ws_plucker_emb = rearrange(
                c2ws_plucker_emb,
                'f (h c1) (w c2) c -> (f h w) (c c1 c2)',
                c1=int(h // lat_h), c2=int(w // lat_w),
            )
            c2ws_plucker_emb = c2ws_plucker_emb[None, ...]  # [b, f*h*w, c]
            c2ws_plucker_emb = rearrange(
                c2ws_plucker_emb, 'b (f h w) c -> b c f h w',
                f=lat_f, h=lat_h, w=lat_w,
            ).to(self.param_dtype)

        y = self.vae.encode([
            torch.concat(
                [
                    torch.nn.functional.interpolate(img[None].cpu(), size=(h, w), mode='bicubic').transpose(0, 1),
                    torch.zeros(3, F - 1, h, w)
                ],
                dim=1,
            ).to(self.device)
        ])[0]
        y = torch.concat([msk, y])

        @contextmanager
        def noop_no_sync():
            yield

        no_sync_model = getattr(self.model, 'no_sync', noop_no_sync)

        model_args = self.model.config
        transformer_dtype = self.pipe_dtype
        frame_seqlen = int(noise.shape[-2] * noise.shape[-1] // 4)
        kv_size = frame_seqlen * lat_f
        head_dim = model_args.dim // model_args.num_heads
        local_num_heads = model_args.num_heads // self.sp_size
        self_kv_shape = [batch_size, kv_size, local_num_heads, head_dim]
        cross_kv_shape = [batch_size, max_sequence_length, model_args.num_heads, head_dim]

        # CFG requires separate caches for the cond / uncond streams.
        self_kv_cache_cond = self._initialize_self_kv_cache(
            num_layers=model_args.num_layers,
            shape=self_kv_shape,
            dtype=transformer_dtype,
            device=self.device)
        self_kv_cache_uncond = self._initialize_self_kv_cache(
            num_layers=model_args.num_layers,
            shape=self_kv_shape,
            dtype=transformer_dtype,
            device=self.device)
        cross_kv_cache_cond = self._initialize_crossattn_cache_pretrain(
            num_layers=model_args.num_layers,
            shape=cross_kv_shape,
            dtype=transformer_dtype,
            device=self.device)
        cross_kv_cache_uncond = self._initialize_crossattn_cache_pretrain(
            num_layers=model_args.num_layers,
            shape=cross_kv_shape,
            dtype=transformer_dtype,
            device=self.device)

        with (
                torch.amp.autocast('cuda', dtype=self.param_dtype),
                torch.no_grad(),
                no_sync_model(),
        ):
            latent = noise
            latents_chunk = latent.split(chunk_size, dim=1)          # [c, f, h, w]
            condition_chunk = y.split(chunk_size, dim=1)
            c2ws_plucker_emb_chunk = c2ws_plucker_emb.split(chunk_size, dim=2)
            num_inference_chunk = len(latents_chunk)
            pred_latent_chunks = []

            for chunk_id in tqdm(range(num_inference_chunk)):
                # Reset the multi-step scheduler state for each chunk
                sample_scheduler.set_timesteps(40, device=self.device, shift=shift)
                timesteps = sample_scheduler.timesteps

                current_latent = latents_chunk[chunk_id]
                current_condition = condition_chunk[chunk_id]
                current_c2ws_plucker_emb = c2ws_plucker_emb_chunk[chunk_id]
                dit_cond_dict = {
                    "c2ws_plucker_emb": current_c2ws_plucker_emb.chunk(1, dim=0),
                }

                common = {
                    'seq_len': max_seq_len,
                    'y': [current_condition],
                    'dit_cond_dict': dit_cond_dict,          # camera condition is kept for uncond as well
                    'current_start': chunk_id * chunk_size * frame_seqlen,
                    'max_attention_size': kv_size if max_attention_size is None else max_attention_size,
                }
                kwargs_cond = {
                    **common,
                    'context': [context[0]],
                    'kv_cache': self_kv_cache_cond,
                    'crossattn_cache': cross_kv_cache_cond,
                }
                kwargs_uncond = {
                    **common,
                    'context': context_null,
                    'kv_cache': self_kv_cache_uncond,
                    'crossattn_cache': cross_kv_cache_uncond,
                }

                if offload_model:
                    torch.cuda.empty_cache()

                for timestep_idx in tqdm(range(len(timesteps)), desc=f"infer chunk {chunk_id}"):
                    latent_model_input = [current_latent.to(self.device)]
                    t = timesteps[timestep_idx]
                    timestep = torch.stack([t]).to(self.device)

                    noise_pred_cond = self.model(
                        x=latent_model_input, t=timestep, **kwargs_cond)[0]
                    noise_pred_uncond = self.model(
                        x=latent_model_input, t=timestep, **kwargs_uncond)[0]
                    noise_pred = noise_pred_uncond + guide_scale * (
                        noise_pred_cond - noise_pred_uncond)

                    if offload_model:
                        torch.cuda.empty_cache()

                    temp_x0 = sample_scheduler.step(
                        noise_pred.unsqueeze(0), t,
                        current_latent.unsqueeze(0),
                        return_dict=False, generator=seed_g)[0]
                    current_latent = temp_x0.squeeze(0)

                    del latent_model_input, timestep

                pred_latent_chunks.append(current_latent)

                # Update both self KV caches with the clean latent (once for cond, once for uncond)
                timestep0 = torch.stack([timesteps[-1] * 0.0]).to(self.device)
                self.model(x=[current_latent], t=timestep0, **kwargs_cond)
                self.model(x=[current_latent], t=timestep0, **kwargs_uncond)

            pred_latent_chunks = torch.cat(pred_latent_chunks, dim=1)

            if offload_model:
                self.model.cpu()
                torch.cuda.empty_cache()

            if self.rank == 0:
                videos = self.vae_decoder.decode([pred_latent_chunks])

        if offload_model:
            gc.collect()
            torch.cuda.synchronize()
        if dist.is_initialized():
            dist.barrier()

        return videos[0] if self.rank == 0 else None

    @staticmethod
    def _mark_static(t):
        """CUDA-graph enabler: a stable buffer address lets inductor's
        cudagraph trees (mode='reduce-overhead') treat the cache as a static
        mutated input instead of skipping capture. No-op elsewhere."""
        try:
            from torch import _dynamo as torch_dynamo
            torch_dynamo.mark_static_address(t)
        except (ImportError, AttributeError):
            pass
        return t

    def _initialize_self_kv_cache(self, num_layers, shape, dtype, device):
        """
        Initialize a Per-GPU KV cache for the SelfAttn.
        """
        mark = self._mark_static
        self_kv_cache = []
        for _ in range(num_layers):
            self_kv_cache.append({
                'k': mark(torch.zeros(shape, dtype=dtype, device=device)),
                'v': mark(torch.zeros(shape, dtype=dtype, device=device)),
                'global_end_index': mark(torch.tensor([0], dtype=torch.long, device=device)),
                'local_end_index': mark(torch.tensor([0], dtype=torch.long, device=device))
            })

        return self_kv_cache


    def _initialize_crossattn_cache(self, num_layers, shape, dtype, device):
        """
        Initialize a per-GPU cross-attention cache.
        """
        mark = self._mark_static
        crossattn_cache = []
        for _ in range(num_layers):
            crossattn_cache.append({
                'k': mark(torch.zeros(shape, dtype=dtype, device=device)),
                'v': mark(torch.zeros(shape, dtype=dtype, device=device)),
                'is_init': mark(torch.tensor(0, dtype=torch.int32, device=device)),
            })

        return crossattn_cache

    def _initialize_crossattn_cache_pretrain(self, num_layers, shape, dtype, device):
        """
        Initialize a per-GPU cross-attention cache for the pretrained causal
        model, which expects `is_init` to be a plain Python bool.
        """
        crossattn_cache = []
        for _ in range(num_layers):
            crossattn_cache.append({
                'k': torch.zeros(shape, dtype=dtype, device=device),
                'v': torch.zeros(shape, dtype=dtype, device=device),
                'is_init': False,
            })

        return crossattn_cache
