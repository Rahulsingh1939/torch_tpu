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

"""Chooses the TPU kernel for a flex_attention call.

The tiers, cheapest first:

* `Route.SDPA`: no score_mod and no LSE requested. Causal, full, equal-length
  documents, or an additive bias, through scaled_dot_product_attention.
* `Route.SPLASH`: sliding window, documents, and logit soft-capping, through
  the SplashAttention Pallas kernel, which skips masked blocks structurally.
* `Route.KILN`: any other pointwise score_mod or mask_mod, through the Kiln
  flex_attention kernel, which splices the mods into its tiles.
* `Route.UPSTREAM`: everything else, through PyTorch's reference path.

A route is only chosen when its kernel reproduces the call exactly; the
decision is made from the mods' values, see `flex_pattern`.

The module depends only on `torch`, so it also runs on CPU.
"""

import dataclasses
import enum
import importlib.util

import torch
from torch.nn.attention import flex_attention as fa
from torch_tpu._internal.compile import flex_pattern

MaskKind = flex_pattern.MaskKind
ScoreKind = flex_pattern.ScoreKind

# SplashAttention tiles sequences in multiples of this many tokens.
_SPLASH_ALIGNMENT = 128
_KERNEL_DTYPES = (torch.bfloat16, torch.float32)


class Route(enum.Enum):
  SDPA = "sdpa"
  SPLASH = "splash"
  KILN = "kiln"
  UPSTREAM = "upstream"


@dataclasses.dataclass(frozen=True)
class Plan:
  """A routing decision.

  Attributes:
    route: The kernel to use.
    is_causal: For SPLASH: whether to apply a causal mask.
    local_window_size: For SPLASH: keys before the query that it sees, in
      SplashAttention's convention (the query itself not counted).
    soft_cap: For SPLASH: the logit soft-cap, or None.
    segment_ids: For SPLASH: whether to pass document ids.
  """

  route: Route
  is_causal: bool = False
  local_window_size: int | None = None
  soft_cap: float | None = None
  segment_ids: bool = False


@dataclasses.dataclass(frozen=True)
class Call:
  """The properties of a flex_attention call that decide its route."""

  dtype: torch.dtype
  q_len: int
  kv_len: int
  q_heads: int
  kv_heads: int
  enable_gqa: bool
  has_score_mod: bool
  need_lse: bool
  need_max_scores: bool
  splash_available: bool
  # True if the mask is equal-length documents that SDPA attends by folding
  # them into the batch.
  equal_documents: bool
  # True if the BlockMask lists exactly the blocks where mask_mod is True for
  # some entry, so a kernel that ignores the block lists stays exact.
  blocks_match_mask: bool
  # The BlockMask's sizes divide the sequence lengths (a Kiln requirement).
  blocks_divide_lengths: bool


def choose(call: Call, mask: flex_pattern.MaskPattern,
           score: flex_pattern.ScorePattern) -> Plan:
  """Returns the plan for `call`, whose mods have the given patterns."""
  if call.dtype not in _KERNEL_DTYPES or call.need_max_scores:
    return Plan(Route.UPSTREAM)
  if call.kv_heads == 0 or call.q_heads % call.kv_heads:
    return Plan(Route.UPSTREAM)
  if call.q_heads != call.kv_heads and not call.enable_gqa:
    return Plan(Route.UPSTREAM)  # Upstream raises the right error.

  splash = _splash_plan(call, mask, score)
  if not call.has_score_mod and not call.need_lse:
    if splash is not None and mask.kind in (
        MaskKind.SLIDING_WINDOW, MaskKind.DOCUMENT
    ) and not call.equal_documents:
      return splash
    return Plan(Route.SDPA)
  if splash is not None and score.kind is ScoreKind.SOFT_CAP:
    return splash
  if call.blocks_divide_lengths:
    return Plan(Route.KILN)
  return Plan(Route.UPSTREAM)


def _splash_plan(call: Call, mask: flex_pattern.MaskPattern,
                 score: flex_pattern.ScorePattern) -> Plan | None:
  """Returns a SPLASH plan if SplashAttention computes `call` exactly."""
  if not call.splash_available or call.need_lse or not call.blocks_match_mask:
    return None
  if call.q_len != call.kv_len or call.q_len % _SPLASH_ALIGNMENT:
    return None
  if score.kind not in (ScoreKind.NONE, ScoreKind.SOFT_CAP):
    return None
  soft_cap = score.cap if score.kind is ScoreKind.SOFT_CAP else None
  kind, window = mask.kind, mask.window
  segment_ids = kind is MaskKind.DOCUMENT
  if segment_ids:
    kind = mask.inner
  if kind is MaskKind.FULL:
    return Plan(Route.SPLASH, soft_cap=soft_cap, segment_ids=segment_ids)
  if kind is MaskKind.CAUSAL:
    return Plan(
        Route.SPLASH, is_causal=True, soft_cap=soft_cap,
        segment_ids=segment_ids,
    )
  if kind is MaskKind.SLIDING_WINDOW:
    return Plan(
        Route.SPLASH, is_causal=True, local_window_size=window - 1,
        soft_cap=soft_cap, segment_ids=segment_ids,
    )
  return None


def splash_available() -> bool:
  """True if JAX, which SplashAttention needs, is installed."""
  return importlib.util.find_spec("jax") is not None


def blocks_match_mask(
    block_mask: fa.BlockMask,
    mask_mod,
    q_len: int,
    kv_len: int,
    device: torch.device,
) -> bool:
  """True if `block_mask` lists exactly the blocks with a True mask entry.

  Only batch 0 and head 0 are examined; call this for a BlockMask with one
  batch and head entry.
  """
  q_block, kv_block = block_mask.BLOCK_SIZE
  if q_len % q_block or kv_len % kv_block:
    return False
  listed = block_mask.to_dense()[0, 0].to(device=device, dtype=torch.bool)
  if listed.shape != (q_len // q_block, kv_len // kv_block):
    return False
  rows = q_block * max(1, 1024 // q_block)
  kv_idx = torch.arange(kv_len, dtype=torch.int32, device=device)[None, :]
  zero = torch.zeros((), dtype=torch.int32, device=device)
  with torch.no_grad():
    for start in range(0, q_len, rows):
      stop = min(start + rows, q_len)
      q_idx = torch.arange(start, stop, dtype=torch.int32, device=device)
      mask = mask_mod(zero, zero, q_idx[:, None], kv_idx)
      mask = torch.broadcast_to(mask, (stop - start, kv_len)).to(torch.bool)
      any_true = mask.reshape(
          (stop - start) // q_block, q_block, kv_len // kv_block, kv_block
      ).any(dim=3).any(dim=1)
      if not torch.equal(any_true, listed[start // q_block:stop // q_block]):
        return False
  return True
