# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified from NVIDIA FlashDreams as a decode-only port:
#   https://github.com/NVIDIA/flashdreams
#   flashdreams/flashdreams/recipes/taehv/impl.py (+ checkpoint remap)
# Trimmed for this repo: eager-only (no CUDA-graph wrapper, no
# torch.compile glue), wan2.1 lighttae variant hardcoded, plus a
# LightTAEDecoder wrapper matching Wan2_1_VAE's decode/decode_stream.
"""Streaming causal TAEHV (Tiny AutoEncoder) decoder — LightTAE for Wan2.1."""

import torch
import torch.nn as nn

__all__ = ['TAEHV', 'LightTAEDecoder']

LIGHTTAE_URL = ('https://huggingface.co/lightx2v/Autoencoders/'
                'resolve/main/lighttaew2_1.pth')


def _conv(n_in, n_out, **kwargs):
    return nn.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class Clamp(nn.Module):
    """Soft saturating clamp ``tanh(x/3) * 3``."""

    def forward(self, x):
        return torch.tanh(x / 3) * 3


class MemBlock(nn.Module):
    """Residual block with a 1-frame temporal-left memory slot.

    Concatenates ``x`` with a 1-step time-shifted copy along channels, runs
    a 3-conv stack, and adds the skip projection. ``cache_step`` snapshots
    the last input frame so the next chunk sees it as ``past``.
    """

    def __init__(self, n_in, n_out):
        super().__init__()
        act = nn.ReLU(inplace=True)
        self.conv = nn.Sequential(
            _conv(n_in * 2, n_out), act, _conv(n_out, n_out), act,
            _conv(n_out, n_out))
        self.skip = (
            nn.Conv2d(n_in, n_out, 1, bias=False)
            if n_in != n_out else nn.Identity())
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, past):
        return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))

    def cache_step(self, x, state, batch):
        """Streaming forward: prepend the previous chunk's last frame as
        left context, then save this chunk's last frame into ``state``.
        ``state[id(self)]`` is pre-allocated by Decoder.initialize_state."""
        key = id(self)
        bt, c, h, w = x.shape
        t = bt // batch
        x5 = x.view(batch, t, c, h, w)
        past = torch.cat([state[key], x5[:, :-1]], dim=1)
        out = self.forward(x, past.reshape(bt, c, h, w))
        state[key].copy_(x5[:, -1:])
        return out


class TGrow(nn.Module):
    """Temporal upsample by ``stride`` (channel-expand + reshape; stateless)."""

    def __init__(self, n_f, stride):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x):
        _NT, C, H, W = x.shape
        return self.conv(x).reshape(-1, C, H, W)


class Decoder(nn.Module):
    """TAEHV decoder body (wan2.1 layout: 16ch latent -> 3ch frames).

    Layer indices must match the lighttae checkpoint keys
    (``decoder.<idx>.*``), so the Sequential layout is fixed.
    """

    N_F = (256, 128, 64, 64)

    def __init__(self):
        super().__init__()
        n_f = self.N_F
        act = nn.ReLU(inplace=True)
        self.blocks = nn.Sequential(
            Clamp(),
            _conv(16, n_f[0]), act,
            MemBlock(n_f[0], n_f[0]),
            MemBlock(n_f[0], n_f[0]),
            MemBlock(n_f[0], n_f[0]),
            nn.Upsample(scale_factor=2),
            TGrow(n_f[0], 1),
            _conv(n_f[0], n_f[1], bias=False),
            MemBlock(n_f[1], n_f[1]),
            MemBlock(n_f[1], n_f[1]),
            MemBlock(n_f[1], n_f[1]),
            nn.Upsample(scale_factor=2),
            TGrow(n_f[1], 2),
            _conv(n_f[1], n_f[2], bias=False),
            MemBlock(n_f[2], n_f[2]),
            MemBlock(n_f[2], n_f[2]),
            MemBlock(n_f[2], n_f[2]),
            nn.Upsample(scale_factor=2),
            TGrow(n_f[2], 2),
            _conv(n_f[2], n_f[3], bias=False), act,
            _conv(n_f[3], 3))

    def forward(self, z, state, batch):
        b, t, c, h, w = z.shape
        x = z.reshape(b * t, c, h, w)
        for blk in self.blocks:
            if isinstance(blk, MemBlock):
                x = blk.cache_step(x, state, batch)
            else:
                x = blk(x)
        bt, c_out, h_out, w_out = x.shape
        return x.reshape(b, bt // b, c_out, h_out, w_out)

    @torch.no_grad()
    def initialize_state(self, z_shape, dtype, device, state):
        """Populate ``state`` with one zero ``[B, 1, C, H, W]`` slot per
        MemBlock (walks the stack with a synthetic zero input to derive
        shapes). Zero ``past`` on the first chunk is bit-equivalent to the
        legacy zero-pad path, so first-chunk outputs are unchanged."""
        batch, t, c_z, h_z, w_z = z_shape
        x = torch.zeros(batch * t, c_z, h_z, w_z, dtype=dtype, device=device)
        for blk in self.blocks:
            if isinstance(blk, MemBlock):
                bt_x, c_x, h_x, w_x = x.shape
                state[id(blk)] = torch.zeros(
                    batch, 1, c_x, h_x, w_x, dtype=dtype, device=device)
                past = state[id(blk)].expand(-1, bt_x // batch, -1, -1,
                                             -1).reshape(bt_x, c_x, h_x, w_x)
                x = blk.forward(x, past)
            else:
                x = blk(x)


def _remap_lighttae_state_dict(sd):
    """lighttae ckpt remap: ``decoder.<i>.*`` -> ``decoder.blocks.<i>.*``,
    and clip TGrow ``conv.weight`` rows stored for stride 2 down to the
    stride the model was built with (idx 7 in the lighttae weights)."""
    out = {}
    for k, v in sd.items():
        if k.startswith('decoder.') and not k.startswith('decoder.blocks.'):
            k = k.replace('decoder.', 'decoder.blocks.', 1)
        out[k] = v
    n_f = Decoder.N_F
    for idx, expected in ((7, n_f[0]), (13, n_f[1] * 2), (19, n_f[2] * 2)):
        key = f'decoder.blocks.{idx}.conv.weight'
        if key in out and out[key].shape[0] > expected:
            out[key] = out[key][-expected:]
    return out


class TAEHV(nn.Module):
    """TAEHV streaming decode-only network (wan2.1 / lighttae variant).

    ``decode`` consumes ``[B, T, C_z, H, W]`` raw (un-normalized) Wan
    latents and returns ``[B, T_out, 3, H*8, W*8]`` in [0, 1]. Pass the
    same ``cache`` dict across calls for streaming decode; the first call
    trims the leading ``frames_to_trim`` frames (causal warmup), so chunked
    streaming matches a single full decode frame-for-frame.
    """

    # 2 temporal upsample stages -> 2**2 - 1 warmup frames trimmed.
    frames_to_trim = 3

    def __init__(self, checkpoint_path=None):
        super().__init__()
        if checkpoint_path is not None:
            with torch.device('meta'):
                self.decoder = Decoder()
            try:
                sd = torch.load(
                    checkpoint_path, map_location='cpu', weights_only=True)
            except FileNotFoundError:
                raise FileNotFoundError(
                    f'LightTAE checkpoint not found at {checkpoint_path}. '
                    f'Download it with: wget -P <ckpt_dir> {LIGHTTAE_URL}')
            # strict=False drops the encoder weights in the checkpoint.
            self.load_state_dict(
                _remap_lighttae_state_dict(sd), strict=False, assign=True)
        else:
            self.decoder = Decoder()  # random init (tests only)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def decode(self, z, cache):
        first = not cache
        if first:
            self.decoder.initialize_state(
                tuple(z.shape), z.dtype, z.device, cache)
        x = self.decoder(z, cache, z.shape[0]).clamp_(0, 1)
        return x[:, self.frames_to_trim:] if first else x


class LightTAEDecoder:
    """Drop-in for Wan2_1_VAE's ``decode``/``decode_stream`` backed by the
    LightTAE tiny decoder. Encode is not provided — conditioning latents
    must keep coming from the full Wan VAE.

    Input latents are in the pipeline's normalized space; LightTAE was
    trained on raw VAE latents, so this wrapper un-normalizes with the same
    mean/std the Wan VAE uses (pass ``vae.mean`` / ``vae.std``).
    """

    def __init__(self, ckpt_path, mean, std, dtype=torch.bfloat16,
                 device='cuda'):
        self.dtype = dtype
        self.device = device
        self.mean = mean.to(device=device, dtype=dtype).view(-1, 1, 1, 1)
        self.std = std.to(device=device, dtype=dtype).view(-1, 1, 1, 1)
        self.taehv = TAEHV(ckpt_path).to(device=device, dtype=dtype)
        self._stream_cache = {}

    def _decode(self, u, cache):
        # [C, T, H, W] normalized -> [1, T, C, H, W] raw latent.
        z = u.to(device=self.device, dtype=self.dtype)
        z = (z * self.std + self.mean).permute(1, 0, 2, 3).unsqueeze(0)
        x = self.taehv.decode(z, cache)  # [1, T', 3, H, W] in [0, 1]
        # -> [3, T', H, W] in [-1, 1], matching Wan2_1_VAE.decode output.
        return x.squeeze(0).permute(1, 0, 2, 3).float().mul_(2).sub_(1)

    def decode(self, zs):
        return [self._decode(u, {}) for u in zs]

    def decode_stream(self, zs, reset=False):
        # ponytail: one shared stream state, same single-video limitation as
        # Wan2_1_VAE.decode_stream (call sites always pass one latent).
        assert len(zs) == 1, 'decode_stream handles one latent stream'
        if reset:
            self._stream_cache = {}
        return [self._decode(zs[0], self._stream_cache)]
