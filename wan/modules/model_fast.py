"""Some of the functions are borrowed from SelfForcing (https://github.com/guandeh17/Self-Forcing)."""
import math
from einops import rearrange

import torch
import torch.nn as nn
import torch.nn.functional as torch_F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from wan.modules.attention import attention
from wan.modules.model import (
    WanRMSNorm,
    WanLayerNorm,
    WanSelfAttention,
    rope_params,
    sinusoidal_embedding_1d
)

from .attention import flash_attention
from .causal_ops import causal_rope_apply_real


class CausalWanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_attn_size = local_attn_size
        self.sink_size = sink_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        kv_cache=None,
        current_start=0,
        max_attention_size=1_000_000,
        frame_seqlen=None,
        seq_lens_int=None,
        kv_plan=None,
        rope_start=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            grid_sizes: List of (F, H, W) Python-int tuples ([B, 3] tensor
                accepted for backward compat).
            freqs(Tensor): Rope freqs as a real view, shape
                [1024, C / num_heads / 2, 2] (torch.view_as_real of the
                legacy complex freqs).
            frame_seqlen(int, optional): Pre-computed H*W/(patch_h*patch_w). If
                provided, skips a `.item()` sync on `grid_sizes`.
            seq_lens_int(int, optional): Accepted for signature parity with
                the SP path (sp_attn_forward_causal). Unused here.
            kv_plan(dict, optional): Pipeline-computed KV write plan (see
                causal_ops.plan_kv_write). Removes all .item() syncs from
                the cache bookkeeping. NB: the cache's global/local_end_index
                tensors are NOT maintained on this path — once a cache is
                driven with kv_plan, every forward on it must pass one.
            rope_start(Tensor, optional): 0-dim long tensor temporal RoPE
                offset. Content changes per chunk while the storage stays
                put, so the compiled graph is reused instead of recompiled.
        """
        del seq_lens_int
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        if frame_seqlen is None:
            frame_seqlen = (
                math.prod(grid_sizes[0][1:]) if isinstance(grid_sizes, list)
                else math.prod(grid_sizes[0][1:]).item())
        if rope_start is not None:
            start_frame = rope_start
        else:
            start_frame = current_start // frame_seqlen
        roped_query = causal_rope_apply_real(
            q, grid_sizes, freqs, start_frame=start_frame).type_as(v)
        roped_key = causal_rope_apply_real(
            k, grid_sizes, freqs, start_frame=start_frame).type_as(v)
        sink_tokens = self.sink_size * frame_seqlen
        # If we are using local attention and the current KV cache size is larger than the local attention size, we need to truncate the KV cache
        kv_cache_size = kv_cache["k"].shape[1]
        num_new_tokens = roped_query.shape[1]
        if kv_plan is not None:
            # Pipeline-supplied write plan: same tensor ops as the legacy
            # branches below, with all indices as plain Python ints.
            ls, le = kv_plan['start'], kv_plan['end']
            if kv_plan['rolled'] > 0:
                sk, ev, ro = kv_plan['sink'], kv_plan['evicted'], kv_plan['rolled']
                kv_cache["k"][:, sk:sk + ro] = \
                    kv_cache["k"][:, sk + ev:sk + ev + ro].clone()
                kv_cache["v"][:, sk:sk + ro] = \
                    kv_cache["v"][:, sk + ev:sk + ev + ro].clone()
            kv_cache["k"][:, ls:le] = roped_key
            kv_cache["v"][:, ls:le] = v
            local_end_index = le
        else:
            current_end = current_start + num_new_tokens
            if self.local_attn_size == -1:
                # Fast path (no eviction possible — cache is global). Both
                # indices start at 0 and advance identically every forward, so
                # local_end_index == current_end and local_start_index ==
                # current_start. All Python ints — no .item() syncs.
                local_end_index = current_end
                local_start_index = current_start
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v
            elif (current_end > kv_cache["global_end_index"].item()) and (
                    num_new_tokens + kv_cache["local_end_index"].item() > kv_cache_size):
                # Calculate the number of new tokens added in this step
                # Shift existing cache content left to discard oldest tokens
                # Clone the source slice to avoid overlapping memory error
                num_evicted_tokens = num_new_tokens + kv_cache["local_end_index"].item() - kv_cache_size
                num_rolled_tokens = kv_cache["local_end_index"].item() - num_evicted_tokens - sink_tokens
                kv_cache["k"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["k"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                kv_cache["v"][:, sink_tokens:sink_tokens + num_rolled_tokens] = \
                    kv_cache["v"][:, sink_tokens + num_evicted_tokens:sink_tokens + num_evicted_tokens + num_rolled_tokens].clone()
                # Insert the new keys/values at the end
                local_end_index = kv_cache["local_end_index"].item() + current_end - \
                    kv_cache["global_end_index"].item() - num_evicted_tokens
                local_start_index = local_end_index - num_new_tokens
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v
            else:
                # Assign new keys/values directly up to current_end
                local_end_index = kv_cache["local_end_index"].item() + current_end - kv_cache["global_end_index"].item()
                local_start_index = local_end_index - num_new_tokens
                kv_cache["k"][:, local_start_index:local_end_index] = roped_key
                kv_cache["v"][:, local_start_index:local_end_index] = v

        k_cache = kv_cache["k"][:, max(0, local_end_index - max_attention_size):local_end_index]
        v_cache = kv_cache["v"][:, max(0, local_end_index - max_attention_size):local_end_index]
        x = attention(roped_query, k_cache, v_cache)

        if kv_plan is None:
            # Legacy bookkeeping; the kv_plan path tracks this state in the
            # pipeline instead (filling with a per-chunk Python int here
            # would bake it into the compiled graph as a guard).
            kv_cache["global_end_index"].fill_(current_end)
            kv_cache["local_end_index"].fill_(local_end_index)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, crossattn_cache=None,
                cross_attn_first_call=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            cross_attn_first_call(bool, optional): If provided, used as the
                "first call this generation" gate instead of reading
                crossattn_cache["is_init"].item() (which forces a CPU↔GPU
                sync). Caller (pipeline) tracks this as a Python bool.
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)

        if crossattn_cache is not None:
            if cross_attn_first_call is None:
                is_first = crossattn_cache["is_init"].item() == 0
            else:
                is_first = cross_attn_first_call
            if is_first:
                crossattn_cache["is_init"].fill_(1)
                k = self.norm_k(self.k(context)).view(b, -1, n, d)
                v = self.v(context).view(b, -1, n, d)
                crossattn_cache["k"].copy_(k)
                crossattn_cache["v"].copy_(v)
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)

        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class CausalWanAttentionBlock(nn.Module):

    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = CausalWanSelfAttention(dim=dim,
                                                num_heads=num_heads,
                                                local_attn_size=local_attn_size,
                                                sink_size=sink_size,
                                                qk_norm=qk_norm,
                                                eps=eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

        self.cam_injector_layer1 = nn.Linear(dim, dim)
        self.cam_injector_layer2 = nn.Linear(dim, dim)
        self.cam_scale_layer = nn.Linear(dim, dim)
        self.cam_shift_layer = nn.Linear(dim, dim)

    def camera_modulation(self, c2ws_plucker_emb):
        """(cam_scale, cam_shift) from the model-level camera embedding."""
        c2ws_hidden_states = self.cam_injector_layer2(torch_F.silu(self.cam_injector_layer1(c2ws_plucker_emb)))
        c2ws_hidden_states = c2ws_hidden_states + c2ws_plucker_emb
        return self.cam_scale_layer(c2ws_hidden_states), self.cam_shift_layer(c2ws_hidden_states)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        dit_cond_dict=None,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        max_attention_size=1_000_000,
        frame_seqlen=None,
        cross_attn_first_call=None,
        seq_lens_int=None,
        kv_plan=None,
        rope_start=None,
        cam_mod=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, F, 6, C]
            grid_sizes: List of (F, H, W) int tuples (or [B, 3] tensor)
            freqs(Tensor): Rope freqs real view, shape [1024, C / num_heads / 2, 2]
        """
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e).chunk(6, dim=2)
        assert e[0].dtype == torch.float32
        # self-attention. kv_plan/rope_start are only forwarded when set so
        # the SP monkey-patch (sp_attn_forward_causal), which predates these
        # kwargs, keeps working.
        extra = ({'kv_plan': kv_plan, 'rope_start': rope_start}
                 if kv_plan is not None or rope_start is not None else {})
        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1].squeeze(2)) + e[0].squeeze(2),
            seq_lens, grid_sizes, freqs, kv_cache, current_start, max_attention_size,
            frame_seqlen=frame_seqlen, seq_lens_int=seq_lens_int, **extra)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            x = x + y * e[2].squeeze(2)

        # cam injection: precomputed [2, B, L, C] (cam_mod, see
        # WanModelFast.camera_modulation) or from c2ws_plucker_emb
        if cam_mod is not None:
            x = (1.0 + cam_mod[0]) * x + cam_mod[1]
        elif dit_cond_dict is not None and "c2ws_plucker_emb" in dit_cond_dict:
            cam_scale, cam_shift = self.camera_modulation(dit_cond_dict["c2ws_plucker_emb"])
            x = (1.0 + cam_scale) * x + cam_shift

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e, crossattn_cache=None,
                           cross_attn_first_call=None):
            x = x + self.cross_attn(self.norm3(x), context, context_lens,
                                    crossattn_cache=crossattn_cache,
                                    cross_attn_first_call=cross_attn_first_call)
            y = self.ffn(
                self.norm2(x).float() * (1 + e[4].squeeze(2)) + e[3].squeeze(2))
            with torch.amp.autocast('cuda', dtype=torch.float32):
                x = x + y * e[5].squeeze(2)
            return x

        x = cross_attn_ffn(x, context, context_lens, e, crossattn_cache,
                           cross_attn_first_call=cross_attn_first_call)
        return x


class CausalHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, L1, C]
        """
        assert e.dtype == torch.float32
        with torch.amp.autocast('cuda', dtype=torch.float32):
            e = (self.modulation.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2)
            x = (
                self.head(
                    self.norm(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2)))
        return x


class WanModelFast(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim'
    ]
    _no_split_modules = ['WanAttentionBlock']

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 local_attn_size=-1,
                 sink_size=0,
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            local_attn_size (`int`, *optional*, defaults to -1):
                Window size for temporal local attention (-1 indicates global attention)
            sink_size (`int`, *optional*, defaults to 0):
                Size of the attention sink, we keep the first `sink_size` frames unchanged when rolling the KV cache
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.local_attn_size = local_attn_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        control_dim = 6

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)

        self.patch_embedding_wancamctrl = nn.Linear(
            control_dim * 64 * patch_size[0] * patch_size[1] * patch_size[2], dim)
        self.c2ws_hidden_states_layer1 = nn.Linear(dim, dim)
        self.c2ws_hidden_states_layer2 = nn.Linear(dim, dim)

        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        self.blocks = nn.ModuleList([
            CausalWanAttentionBlock(dim, ffn_dim, num_heads,
                                    local_attn_size, sink_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])

        # head
        self.head = CausalHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)
        # Real [1024, d/2, 2] view for the graph-stable RoPE — keeps complex
        # tensors out of the compiled forward (self.freqs stays for the SP
        # path, whose own rope copy multiplies in complex128).
        self.freqs_real = torch.view_as_real(self.freqs)

        # initialize weights
        self.init_weights()

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        y=None,
        dit_cond_dict=None,
        kv_cache=None,
        crossattn_cache=None,
        current_start=0,
        max_attention_size=1_000_000,
        frame_seqlen=None,
        cross_attn_first_call=None,
        kv_plan=None,
        rope_start=None,
    ):
        r"""
        Run the diffusion model with kv caching.
        See Algorithm 2 of CausVid paper https://arxiv.org/abs/2412.07772 for details.
        This function will be run for num_frame times.
        Process the latent frames one by one (1560 tokens each)

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x
            dit_cond_dict (`dict`, *optional*, defaults to None):
                Dictionary of conditioning signals. May contain key ``c2ws_plucker_emb``
                with camera Plucker embeddings of shape [B, C, F, H, W] for camera control.
            kv_cache (`list[dict]`, *optional*, defaults to None):
                Per-layer self-attention KV cache. Each dict contains keys ``k``, ``v``
                (Tensor of shape [B, kv_size, num_heads, head_dim]), ``global_end_index``,
                and ``local_end_index`` (scalar Tensors tracking cache position).
            crossattn_cache (`list[dict]`, *optional*, defaults to None):
                Per-layer cross-attention KV cache. Each dict contains keys ``k``, ``v``
                (Tensor of shape [B, text_len, num_heads, head_dim]) and ``is_init`` (bool).
            current_start (`int`, *optional*, defaults to 0):
                Token offset of the current chunk in the full sequence. Used to index
                into the KV cache and compute positional embeddings correctly.
            max_attention_size (`int`, *optional*, defaults to 1_000_000):
                Maximum number of KV tokens each query can attend to. Limits the
                effective context window of self-attention to control memory usage.
            kv_plan (`dict`, *optional*, defaults to None):
                Pipeline-computed KV write plan (causal_ops.plan_kv_write) —
                identical for every layer, so one per forward. Removes the
                per-layer .item() syncs; see CausalWanSelfAttention.forward.
            rope_start (`Tensor`, *optional*, defaults to None):
                0-dim long tensor RoPE temporal offset (replaces the
                current_start-derived Python int so the compiled graph is
                chunk-independent).

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """

        if self.model_type == 'i2v':
            assert y is not None

        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)
        if self.freqs_real.device != device:
            self.freqs_real = self.freqs_real.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings. Grid sizes / seq lens stay Python ints (they come from
        # static shapes) — the old CPU-tensor round trip forced
        # __index__/.tolist() graph breaks under torch.compile.
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = [tuple(int(s) for s in u.shape[2:]) for u in x]
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens_vals = [u.size(1) for u in x]
        assert max(seq_lens_vals) <= seq_len
        s_val = seq_lens_vals[0]
        seq_lens = torch.tensor(seq_lens_vals, dtype=torch.long)
        x = torch.cat(x)

        # time embeddings
        if t.dim() == 1:
            t = t.expand(t.size(0), s_val)
        with torch.amp.autocast('cuda', dtype=torch.float32):
            bt = t.size(0)
            t = t.flatten()
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim,
                                        t).unflatten(0, (bt, s_val)).float())
            e0 = self.time_projection(e).unflatten(2, (6, self.dim))
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        # cam
        cam_mod = None
        if dit_cond_dict is not None and "cam_mod" in dit_cond_dict:
            cam_mod = dit_cond_dict["cam_mod"]
        elif dit_cond_dict is not None and "c2ws_plucker_emb" in dit_cond_dict:
            dit_cond_dict = dict(dit_cond_dict)
            dit_cond_dict["c2ws_plucker_emb"] = self.camera_embedding(
                dit_cond_dict["c2ws_plucker_emb"])

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs_real,
            context=context,
            context_lens=context_lens,
            dit_cond_dict=dit_cond_dict,
            max_attention_size=max_attention_size,
            frame_seqlen=frame_seqlen,
            cross_attn_first_call=cross_attn_first_call,
            kv_plan=kv_plan,
            rope_start=rope_start)

        for block_index, block in enumerate(self.blocks):
            kwargs.update(
                {
                    "kv_cache": kv_cache[block_index],
                    "crossattn_cache": crossattn_cache[block_index],
                    "current_start": current_start,
                    "cam_mod": None if cam_mod is None else cam_mod[block_index],
                }
            )
            x = block(x, **kwargs)

        # head
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)

        return [u.float() for u in x]

    def camera_embedding(self, c2ws_plucker_emb):
        """Patchified Plücker inputs (list of [1, C, F, H, W]) -> [1, L, dim]."""
        c2ws_plucker_emb = [
            rearrange(
                i,
                '1 c (f c1) (h c2) (w c3) -> 1 (f h w) (c c1 c2 c3)',
                c1=self.patch_size[0],
                c2=self.patch_size[1],
                c3=self.patch_size[2],
            ) for i in c2ws_plucker_emb
        ]
        c2ws_plucker_emb = torch.cat(
            c2ws_plucker_emb, dim=1)  # [1, (L1+...+Ln), C]
        c2ws_plucker_emb = self.patch_embedding_wancamctrl(c2ws_plucker_emb)
        c2ws_hidden_states = self.c2ws_hidden_states_layer2(
            torch_F.silu(self.c2ws_hidden_states_layer1(c2ws_plucker_emb)))
        return c2ws_plucker_emb + c2ws_hidden_states

    def camera_modulation(self, c2ws_plucker_emb):
        """Every block's camera (scale, shift): a list of [2, 1, L, dim].

        They depend only on the camera input, which is the same for all
        denoise steps and the KV-update forward of a chunk. Passed back as
        dit_cond_dict={"cam_mod": ...}, they replace four bf16 linears per
        block per forward (~210 ms of a 1.68 s chunk_size-3 chunk, H100)
        with one evaluation per chunk. Call under the forward's autocast.

        One tensor per block, not one stacked tensor: sliced inside the
        compiled graph, every block's offset became a constant and Inductor
        emitted per-block copies of the kernels the 40 blocks otherwise
        share (2,280 instead of ~1,170 kernels; the precompile package
        loaded in ~170 s instead of ~50 s).
        """
        emb = self.camera_embedding(c2ws_plucker_emb)
        return [torch.stack(block.camera_modulation(emb)) for block in self.blocks]


    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        if torch.is_tensor(grid_sizes):  # SP path still passes a tensor
            grid_sizes = grid_sizes.tolist()
        out = []
        for u, v in zip(x, grid_sizes):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
