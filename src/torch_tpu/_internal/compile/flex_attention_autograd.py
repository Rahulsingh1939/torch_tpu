# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Autograd for a flex_attention forward kernel by recomputing query rows.

`attention(...)` wraps any forward kernel that returns `(out, lse)`. The
backward recomputes attention for a bounded number of query rows at a time
with plain tensor ops and differentiates it, so it yields dq, dk, dv and the
gradients of tensors that `score_mod` captures (for example learned ALiBi
slopes or a relative position bias table), at O(rows * kv_len) memory.

Masking follows the forward kernel: a score is kept if its block is listed in
the BlockMask and `mask_mod` is True. A query that sees no key gets a zero
output and zero gradients.

The module depends only on `torch`, so it also runs on CPU.
"""

from collections.abc import Callable, Sequence

import torch
from torch.nn.attention import flex_attention as fa

# Upper bound on the scores held at once: rows * batch * heads * kv_len.
_MAX_SCORES_PER_CHUNK = 1 << 26


def captured_grad_tensors(
    score_mod: Callable[..., torch.Tensor] | None,
    device: torch.device,
) -> list[torch.Tensor]:
  """Returns the leaf tensors requiring grad that `score_mod` depends on.

  Runs `score_mod` once on scalars and walks the autograd graph of the result,
  which finds every tensor it reads however it captures them (closure, module
  attribute, global).
  """
  if score_mod is None:
    return []
  zero_i = torch.zeros((), dtype=torch.int32, device=device)
  with torch.enable_grad():
    probe = score_mod(
        torch.zeros((), dtype=torch.float32, device=device),
        zero_i,
        zero_i,
        zero_i,
        zero_i,
    )
  if not isinstance(probe, torch.Tensor) or probe.grad_fn is None:
    return []
  leaves, seen, stack = [], set(), [probe.grad_fn]
  while stack:
    node = stack.pop()
    if node is None or node in seen:
      continue
    seen.add(node)
    variable = getattr(node, "variable", None)
    if variable is not None:
      leaves.append(variable)
    stack.extend(next_node for next_node, _ in node.next_functions)
  return leaves


def _rows_per_chunk(batch: int, heads: int, q_len: int, kv_len: int) -> int:
  rows = max(1, _MAX_SCORES_PER_CHUNK // max(1, batch * heads * kv_len))
  return min(q_len, rows)


def _listed_blocks(block_mask: fa.BlockMask) -> torch.Tensor:
  """Returns bool [B, H, q_blocks, kv_blocks]: blocks the kernel visits."""
  return block_mask.to_dense().to(torch.bool)


def attention_rows(
    q_rows: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    row_start: int,
    listed: torch.Tensor,
    block_size: tuple[int, int],
    mask_mod: Callable[..., torch.Tensor] | None,
    score_mod: Callable[..., torch.Tensor] | None,
    scale: float,
) -> torch.Tensor:
  """Differentiable attention of query rows `row_start + arange(rows)`.

  Args:
    q_rows: [B, Hq, rows, D].
    key: [B, Hkv, S, D], with Hkv dividing Hq.
    value: [B, Hkv, S, Dv].
    row_start: Index of the first query row.
    listed: bool [Bm, Hm, q_blocks, kv_blocks] from `_listed_blocks`.
    block_size: The BlockMask's (Q_BLOCK_SIZE, KV_BLOCK_SIZE).
    mask_mod: `(b, h, q_idx, kv_idx) -> bool`, or None.
    score_mod: `(score, b, h, q_idx, kv_idx) -> score`, or None.
    scale: Softmax scale.

  Returns:
    [B, Hq, rows, Dv] in q_rows' dtype.
  """
  batch, heads, rows, _ = q_rows.shape
  kv_len = key.shape[-2]
  groups = heads // key.shape[1]
  key = key.repeat_interleave(groups, dim=1)
  value = value.repeat_interleave(groups, dim=1)
  dev = q_rows.device
  b = torch.arange(batch, device=dev, dtype=torch.int32).view(-1, 1, 1, 1)
  h = torch.arange(heads, device=dev, dtype=torch.int32).view(1, -1, 1, 1)
  q_idx = torch.arange(
      row_start, row_start + rows, device=dev, dtype=torch.int32
  ).view(1, 1, -1, 1)
  kv_idx = torch.arange(kv_len, device=dev, dtype=torch.int32).view(
      1, 1, 1, -1
  )

  scores = (
      torch.einsum("bhqd,bhkd->bhqk", q_rows.float(), key.float()) * scale
  )
  if score_mod is not None:
    scores = score_mod(scores, b, h, q_idx, kv_idx).float()
  q_block, kv_block = block_size
  q_blocks = (q_idx // q_block).view(-1)
  kv_blocks = (kv_idx // kv_block).view(-1)
  keep = listed[:, :, q_blocks][..., kv_blocks]
  if mask_mod is not None:
    keep = keep & mask_mod(b, h, q_idx, kv_idx)
  keep = keep.broadcast_to(scores.shape)

  # Softmax over the kept scores; rows with no kept score give zeros, not NaN.
  scores = scores.masked_fill(~keep, float("-inf"))
  row_max = scores.amax(dim=-1, keepdim=True).detach()
  row_max = torch.where(torch.isfinite(row_max), row_max, 0.0)
  probs = torch.exp(scores - row_max).masked_fill(~keep, 0.0)
  tiny = torch.finfo(torch.float32).tiny
  denom = probs.sum(dim=-1, keepdim=True).clamp_min(tiny)
  out = torch.einsum("bhqk,bhkd->bhqd", probs / denom, value.float())
  return out.to(q_rows.dtype)


def recompute_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad_out: torch.Tensor,
    block_mask: fa.BlockMask,
    score_mod: Callable[..., torch.Tensor] | None,
    scale: float,
    buffers: Sequence[torch.Tensor] = (),
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor | None]
]:
  """Returns (dq, dk, dv, d_buffers) by recomputing chunks of query rows."""
  batch, heads, q_len, _ = query.shape
  kv_len = key.shape[-2]
  mask_mod = block_mask.mask_mod
  if mask_mod is fa.noop_mask:
    mask_mod = None
  listed = _listed_blocks(block_mask).to(query.device)
  rows = _rows_per_chunk(batch, heads, q_len, kv_len)

  k_leaf = key.detach().requires_grad_(True)
  v_leaf = value.detach().requires_grad_(True)
  dq_chunks = []
  dk = torch.zeros_like(key, dtype=torch.float32)
  dv = torch.zeros_like(value, dtype=torch.float32)
  d_buffers: list[torch.Tensor | None] = [None] * len(buffers)
  for start in range(0, q_len, rows):
    stop = min(start + rows, q_len)
    q_rows = query[:, :, start:stop].detach().requires_grad_(True)
    with torch.enable_grad():
      out = attention_rows(
          q_rows, k_leaf, v_leaf, start, listed, block_mask.BLOCK_SIZE,
          mask_mod, score_mod, scale,
      )
      grads = torch.autograd.grad(
          out,
          [q_rows, k_leaf, v_leaf, *buffers],
          grad_out[:, :, start:stop],
          allow_unused=True,
          # Captured tensors may be outputs of other layers whose graph the
          # outer backward still needs.
          retain_graph=bool(buffers),
      )
    dq_chunks.append(grads[0])
    dk += grads[1].float()
    dv += grads[2].float()
    for i, grad in enumerate(grads[3:]):
      if grad is not None:
        d_buffers[i] = grad if d_buffers[i] is None else d_buffers[i] + grad
  return (
      torch.cat(dq_chunks, dim=2),
      dk.to(key.dtype),
      dv.to(value.dtype),
      d_buffers,
  )


class _FlexAttentionFn(torch.autograd.Function):
  """Forward kernel with a recomputing backward."""

  @staticmethod
  def forward(ctx, forward_fn, block_mask, score_mod, scale, query, key,
              value, *buffers):
    out, lse = forward_fn(query, key, value)
    ctx.save_for_backward(query, key, value, *buffers)
    ctx.block_mask = block_mask
    ctx.score_mod = score_mod
    ctx.scale = scale
    ctx.mark_non_differentiable(lse)
    return out, lse

  @staticmethod
  @torch.autograd.function.once_differentiable
  def backward(ctx, grad_out, grad_lse):  # pyrefly: ignore[bad-override]
    del grad_lse  # lse is non-differentiable.
    query, key, value, *buffers = ctx.saved_tensors
    dq, dk, dv, d_buffers = recompute_backward(
        query, key, value, grad_out, ctx.block_mask, ctx.score_mod,
        ctx.scale, buffers,
    )
    return (None, None, None, None, dq, dk, dv, *d_buffers)


def attention(
    forward_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: fa.BlockMask,
    score_mod: Callable[..., torch.Tensor] | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Runs `forward_fn(query, key, value) -> (out, lse)` with autograd.

  Gradients flow to query, key, value and every tensor requiring grad that
  `score_mod` reads. `lse` is returned unchanged and is not differentiable.
  """
  needs_grad = torch.is_grad_enabled() and (
      query.requires_grad or key.requires_grad or value.requires_grad
  )
  buffers = captured_grad_tensors(score_mod, query.device) if (
      torch.is_grad_enabled()
  ) else []
  if not needs_grad and not buffers:
    with torch.no_grad():
      return forward_fn(query, key, value)
  return _FlexAttentionFn.apply(
      forward_fn, block_mask, score_mod, scale, query, key, value, *buffers
  )
