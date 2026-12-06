"""Graph-stable helpers for the causal_fast single-GPU path.

Pure torch/int logic with no heavy deps (flash-attn, diffusers), so it is
CPU-testable (test_kv_plan.py). Two things live here:

- causal_rope_apply_real: RoPE with real-pair float64 math (bit-identical
  to the legacy complex128 path) and a tensor temporal offset, so
  torch.compile traces it without graph breaks and reuses one graph
  across chunks.
- plan_kv_write: CausalWanSelfAttention's KV-cache write bookkeeping as
  pure Python-int math. It is identical across all DiT layers, so the
  pipeline computes it once per forward and passes it in — replacing the
  per-layer .item() syncs that used to break the compiled graph.
"""

import torch


def causal_rope_apply_real(x, grid_sizes, freqs_real, start_frame=0):
    """RoPE for the causal path (real-pair math).

    Args:
        x: [B, L, n, d] query/key.
        grid_sizes: list of (f, h, w) Python-int tuples, or a [B, 3]
            tensor for backward compat (one .tolist(), CPU tensor only).
        freqs_real: [N, d/2, 2] float64 — torch.view_as_real of the
            legacy complex freqs.
        start_frame: temporal offset; Python int or 0-dim long tensor.
            The tensor form keeps the compiled graph reusable across
            chunks (the offset is data, not a specialization guard).
    """
    if torch.is_tensor(grid_sizes):
        grid_sizes = grid_sizes.tolist()
    n, c = x.size(2), x.size(3) // 2
    freqs_real = freqs_real.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes):
        seq_len = f * h * w
        idx = torch.arange(f, device=x.device) + start_frame
        fr = torch.cat([
            freqs_real[0].index_select(0, idx).view(f, 1, 1, -1, 2).expand(
                f, h, w, -1, -1),
            freqs_real[1][:h].view(1, h, 1, -1, 2).expand(f, h, w, -1, -1),
            freqs_real[2][:w].view(1, 1, w, -1, 2).expand(f, h, w, -1, -1),
        ], dim=-2).reshape(seq_len, 1, -1, 2)

        x_i = x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        cos, sin = fr[..., 0], fr[..., 1]
        xr, xj = x_i[..., 0], x_i[..., 1]
        # (xr + i·xj)(cos + i·sin) kept as real pairs — the exact ops
        # complex128 mul performs, so results are bitwise identical.
        out = torch.stack(
            (xr * cos - xj * sin, xr * sin + xj * cos), dim=-1).flatten(2)
        output.append(torch.cat([out, x[i, seq_len:]]))
    return torch.stack(output).type_as(x)



def rope_time_pairs(head_dim):
    """Number of leading (real, imag) pairs per head that carry time RoPE."""
    c = head_dim // 2
    return c - 2 * (c // 3)


def rope_time_shifted(k, freqs_real, delta, head_dim=None):
    """Temporal-RoPE part of RoPE'd keys moved by ``delta`` latent frames.

    RoPE is a per-pair rotation, so a key cached at frame p becomes the key
    at frame p + delta by rotating its time pairs by delta * theta; the
    height/width pairs are untouched. Returns only the time slice
    ``k[..., :2 * rope_time_pairs(d)]`` (in k's dtype) for the caller to
    copy back; k may already be that slice when ``head_dim`` is given.
    Negative deltas rotate backwards.
    """
    ct = rope_time_pairs(head_dim or k.shape[-1])
    rot = freqs_real[abs(int(delta)), :ct].to(device=k.device, dtype=torch.float32)
    cos, sin = rot[:, 0], rot[:, 1]
    if delta < 0:
        sin = -sin
    t = k[..., :2 * ct].float().unflatten(-1, (ct, 2))
    xr, xj = t[..., 0], t[..., 1]
    return torch.stack((xr * cos - xj * sin, xr * sin + xj * cos),
                       dim=-1).flatten(-2).to(k.dtype)

def plan_kv_write(global_end, local_end, current_start, num_new_tokens,
                  kv_cache_size, sink_tokens, local_attn_size):
    """One DiT forward's KV-cache write plan, in Python ints.

    Mirrors the legacy tensor bookkeeping branch-for-branch
    (test_kv_plan.py locks the equivalence). Every forward advances the
    state — including same-chunk denoise steps (which overwrite the same
    slot) and the t=0 cache re-forward.

    Returns:
        (plan, new_global_end, new_local_end). plan keys: 'start'/'end'
        (write slice), 'evicted'/'rolled'/'sink' (left-shift geometry;
        rolled == 0 means no eviction).
    """
    current_end = current_start + num_new_tokens
    if local_attn_size == -1:
        plan = {'start': current_start, 'end': current_end,
                'evicted': 0, 'rolled': 0, 'sink': sink_tokens}
        return plan, current_end, current_end
    if current_end > global_end and num_new_tokens + local_end > kv_cache_size:
        evicted = num_new_tokens + local_end - kv_cache_size
        rolled = local_end - evicted - sink_tokens
        new_local_end = local_end + current_end - global_end - evicted
        plan = {'start': new_local_end - num_new_tokens, 'end': new_local_end,
                'evicted': evicted, 'rolled': rolled, 'sink': sink_tokens}
    else:
        new_local_end = local_end + current_end - global_end
        plan = {'start': new_local_end - num_new_tokens, 'end': new_local_end,
                'evicted': 0, 'rolled': 0, 'sink': sink_tokens}
    return plan, current_end, new_local_end


def plan_sink_reanchor(local_end, sink_tokens):
    """Source slice for refreshing the pinned sink slots, in Python ints.

    Sink slots [0, sink_tokens) are written during prefill and never touched
    again (plan_kv_write only rolls the region after them), so every later
    chunk keeps attending to the first scene's K/V. After a committed scene
    change, copying the newest sink_tokens of K/V over the sink slots makes
    the pinned long-term memory hold the destination scene instead. Keys are
    cached RoPE'd at their true absolute positions, so the copy stays
    positionally consistent regardless of the slot it lives in.

    Returns (src_start, src_end) into the KV cache, or None while the cache
    does not yet hold sink_tokens of post-sink history (copying earlier
    would read the old sink back into itself).
    """
    if sink_tokens <= 0:
        return None
    src_start = local_end - sink_tokens
    if src_start < sink_tokens:
        return None
    return src_start, local_end


def plan_recent_kv_compaction(local_end, tokens_per_chunk, keep_chunks):
    """Plan a continuity-preserving visual KV compaction.

    A scene transition does not need to choose between retaining the complete
    source scene and deleting all visual history.  Keeping the newest complete
    chunks preserves the camera/geometry at the boundary while dropping the
    older scene identity that otherwise leaks back through the bounded cache.

    Returns ``(src_start, src_end, keep_tokens)``.  The caller copies this
    source span to cache slot zero and keeps the absolute ``global_end``/RoPE
    time unchanged.
    """
    for value, name in (
        (local_end, "local_end"),
        (tokens_per_chunk, "tokens_per_chunk"),
        (keep_chunks, "keep_chunks"),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
    if local_end < 0:
        raise ValueError("local_end must be non-negative")
    if tokens_per_chunk <= 0:
        raise ValueError("tokens_per_chunk must be positive")
    if keep_chunks <= 0:
        raise ValueError("keep_chunks must be positive")
    keep_tokens = tokens_per_chunk * keep_chunks
    if local_end < keep_tokens:
        raise ValueError(
            f"cache has {local_end} local tokens, cannot keep {keep_tokens}"
        )
    return local_end - keep_tokens, local_end, keep_tokens
