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

"""Classifies flex_attention `mask_mod` and `score_mod` callables.

A kernel with a structural fast path (SplashAttention's `CausalMask`,
`LocalMask`, `SegmentIds`, logit soft-cap) is faster than one that splices an
arbitrary callable. This module decides which pattern a callable implements by
evaluating it, so it recognizes the pattern however the user wrote it (for
example `q_idx >= kv_idx` and `kv_idx <= q_idx`).

A pattern is only reported when it reproduces the callable exactly on the
sequence lengths given (masks) or on random probes (score mods). Anything else
is `MaskKind.ARBITRARY` / `ScoreKind.ARBITRARY`, which the caller must lower
with the general kernel.

The module depends only on `torch`, so it also runs on CPU tensors.
"""

import dataclasses
import enum
from collections.abc import Callable

import torch

# Rows of the mask evaluated at once, which bounds the temporary memory to
# `_ROWS_PER_CHUNK * kv_len` booleans instead of `q_len * kv_len`.
_ROWS_PER_CHUNK = 1024
_NUM_SCORE_PROBES = 64
# Large enough to saturate tanh for any realistic cap, small enough for f32.
_SATURATING_SCORE = 1.0e6


class MaskKind(enum.Enum):
  """The structure of a flex_attention mask_mod."""

  FULL = "full"  # Every query sees every key.
  CAUSAL = "causal"  # q_idx >= kv_idx.
  SLIDING_WINDOW = "sliding_window"  # Causal, and q_idx - kv_idx < window.
  DOCUMENT = "document"  # Same document id, optionally causal or windowed.
  ARBITRARY = "arbitrary"


@dataclasses.dataclass(frozen=True)
class MaskPattern:
  """A recognized mask_mod.

  Attributes:
    kind: The recognized structure.
    window: For SLIDING_WINDOW, and for DOCUMENT with `inner` SLIDING_WINDOW:
      the number of keys a query sees, itself included.
    segment_ids: For DOCUMENT, int32 [q_len] document id of each token.
    inner: For DOCUMENT, how tokens of one document see each other (FULL,
      CAUSAL or SLIDING_WINDOW).
  """

  kind: MaskKind
  window: int | None = None
  segment_ids: torch.Tensor | None = None
  inner: MaskKind | None = None


class ScoreKind(enum.Enum):
  """The structure of a flex_attention score_mod."""

  NONE = "none"
  SOFT_CAP = "soft_cap"  # cap * tanh(score / cap).
  ALIBI = "alibi"  # score + slope[h] * (q_idx - kv_idx).
  ARBITRARY = "arbitrary"


@dataclasses.dataclass(frozen=True)
class ScorePattern:
  """A recognized score_mod.

  Attributes:
    kind: The recognized structure.
    cap: For SOFT_CAP, the cap.
    slopes: For ALIBI, f32 [num_heads]; the bias is `slopes[h] * (q - kv)`, so
      a conventional ALiBi (penalty growing with distance) has negative slopes.
  """

  kind: ScoreKind
  cap: float | None = None
  slopes: torch.Tensor | None = None


def _call_mask_mod(
    mask_mod: Callable[..., torch.Tensor],
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
) -> torch.Tensor:
  """Evaluates `mask_mod` for batch 0, head 0 over broadcast q/kv indices."""
  zero = torch.zeros((), dtype=torch.int32, device=q_idx.device)
  out = mask_mod(zero, zero, q_idx, kv_idx)
  shape = torch.broadcast_shapes(q_idx.shape, kv_idx.shape)
  return torch.broadcast_to(out, shape)


def _matches(
    mask_mod: Callable[..., torch.Tensor],
    expected: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    q_len: int,
    kv_len: int,
    device: torch.device,
) -> bool:
  """True if `mask_mod` equals `expected` at every (q_idx, kv_idx)."""
  kv_idx = torch.arange(kv_len, dtype=torch.int32, device=device)[None, :]
  for start in range(0, q_len, _ROWS_PER_CHUNK):
    stop = min(start + _ROWS_PER_CHUNK, q_len)
    q_idx = torch.arange(start, stop, dtype=torch.int32, device=device)[:, None]
    actual = _call_mask_mod(mask_mod, q_idx, kv_idx)
    if not torch.equal(actual.to(torch.bool), expected(q_idx, kv_idx)):
      return False
  return True


def _inner_mask(
    kind: MaskKind, window: int | None
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
  if kind is MaskKind.FULL:
    return lambda q, kv: torch.ones(
        torch.broadcast_shapes(q.shape, kv.shape),
        dtype=torch.bool,
        device=q.device,
    )
  if kind is MaskKind.CAUSAL:
    return lambda q, kv: q >= kv
  assert window is not None
  return lambda q, kv: (q >= kv) & (q - kv < window)


def _segment_ids(
    mask_mod: Callable[..., torch.Tensor], q_len: int, device: torch.device
) -> torch.Tensor | None:
  """Derives document ids from whether token i sees token i - 1.

  Token i starts a document when it cannot see token i - 1. This holds for
  documents that are full, causal or windowed, as long as each document has
  more than one token in a window of at least two.
  """
  if q_len < 2:
    return None
  i = torch.arange(1, q_len, dtype=torch.int32, device=device)
  sees_previous = _call_mask_mod(mask_mod, i, i - 1).to(torch.bool)
  starts = torch.cat([torch.zeros(1, dtype=torch.int32, device=device),
                      (~sees_previous).to(torch.int32)])
  return torch.cumsum(starts, dim=0).to(torch.int32)


def classify_mask_mod(
    mask_mod: Callable[..., torch.Tensor],
    q_len: int,
    kv_len: int,
    device: torch.device | str = "cpu",
) -> MaskPattern:
  """Returns the structure of `mask_mod` over a [q_len, kv_len] grid.

  Only the mask of batch 0, head 0 is examined, so call this only when the
  BlockMask has a single batch and head entry.

  Args:
    mask_mod: `(b, h, q_idx, kv_idx) -> bool`, as in flex_attention.
    q_len: Query length.
    kv_len: Key/value length.
    device: Device to evaluate on; use the device of the attention inputs when
      `mask_mod` captures device tensors.

  Returns:
    The pattern, or `MaskKind.ARBITRARY` if none matches exactly or `mask_mod`
    cannot be evaluated on broadcast index tensors.
  """
  device = torch.device(device)
  arbitrary = MaskPattern(MaskKind.ARBITRARY)
  try:
    with torch.no_grad():
      for kind in (MaskKind.FULL, MaskKind.CAUSAL):
        if _matches(mask_mod, _inner_mask(kind, None), q_len, kv_len, device):
          return MaskPattern(kind)

      window = _causal_window(mask_mod, q_len, kv_len, device)
      if window is not None:
        return MaskPattern(MaskKind.SLIDING_WINDOW, window=window)

      if q_len != kv_len:
        return arbitrary
      ids = _segment_ids(mask_mod, q_len, device)
      if ids is None or int(ids[-1]) == 0:
        return arbitrary
      same_doc = lambda q, kv: ids[q.long()] == ids[kv.long()]
      for kind, window in _document_inners(mask_mod, ids, device):
        inner = _inner_mask(kind, window)
        expected = lambda q, kv, inner=inner: same_doc(q, kv) & inner(q, kv)
        if _matches(mask_mod, expected, q_len, kv_len, device):
          return MaskPattern(
              MaskKind.DOCUMENT, window=window, segment_ids=ids, inner=kind
          )
  except Exception:  # pylint: disable=broad-exception-caught
    # A mask_mod with data-dependent Python control flow cannot be evaluated
    # on index tensors; the general kernel handles it.
    return arbitrary
  return arbitrary


def _causal_window(
    mask_mod: Callable[..., torch.Tensor],
    q_len: int,
    kv_len: int,
    device: torch.device,
) -> int | None:
  """Returns W if `mask_mod` is `q >= kv and q - kv < W` for some W < kv_len."""
  last = torch.tensor([[q_len - 1]], dtype=torch.int32, device=device)
  kv_idx = torch.arange(kv_len, dtype=torch.int32, device=device)[None, :]
  row = _call_mask_mod(mask_mod, last, kv_idx).to(torch.bool)
  window = int(row.sum())
  if window < 1 or window >= min(q_len, kv_len):
    return None
  expected = _inner_mask(MaskKind.SLIDING_WINDOW, window)
  return window if _matches(mask_mod, expected, q_len, kv_len, device) else None


def _document_inners(
    mask_mod: Callable[..., torch.Tensor],
    ids: torch.Tensor,
    device: torch.device,
) -> list[tuple[MaskKind, int | None]]:
  """Yields how tokens within a document may see each other."""
  inners = [(MaskKind.FULL, None), (MaskKind.CAUSAL, None)]
  # The last token of the longest document sees its whole document unless the
  # mask is windowed; its visible count is then the window.
  counts = torch.bincount(ids.long())
  longest = int(counts.argmax())
  last_token = int((ids == longest).nonzero()[-1])
  q_idx = torch.tensor([[last_token]], dtype=torch.int32, device=device)
  kv_idx = torch.arange(ids.numel(), dtype=torch.int32, device=device)[None, :]
  seen = int(_call_mask_mod(mask_mod, q_idx, kv_idx).to(torch.bool).sum())
  if 1 <= seen < int(counts[longest]):
    inners.append((MaskKind.SLIDING_WINDOW, seen))
  return inners


def classify_score_mod(
    score_mod: Callable[..., torch.Tensor] | None,
    num_heads: int,
    q_len: int,
    kv_len: int,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> ScorePattern:
  """Returns the structure of `score_mod`.

  Args:
    score_mod: `(score, b, h, q_idx, kv_idx) -> score`, or None.
    num_heads: Number of query heads, which sizes ALiBi slopes.
    q_len: Query length; bounds the probed q_idx.
    kv_len: Key/value length; bounds the probed kv_idx.
    device: Device to evaluate on.
    seed: Seed of the random probes, so classification is deterministic.

  Returns:
    The pattern, or `ScoreKind.ARBITRARY` if none matches on the probes.
  """
  if score_mod is None:
    return ScorePattern(ScoreKind.NONE)
  device = torch.device(device)
  gen = torch.Generator().manual_seed(seed)
  n = _NUM_SCORE_PROBES
  scores = torch.randn(n, generator=gen).to(device) * 4.0
  def randint(high):
    return torch.randint(0, high, (n,), generator=gen, dtype=torch.int32).to(
        device
    )

  q_idx, kv_idx = randint(q_len), randint(kv_len)
  b_idx = torch.zeros(n, dtype=torch.int32, device=device)

  def call(s, h, q, kv):
    return score_mod(s, b_idx, h, q, kv).to(torch.float32)

  try:
    with torch.no_grad():
      heads = randint(num_heads)
      cap = _fit_soft_cap(call, scores, heads, q_idx, kv_idx, device)
      if cap is not None:
        return ScorePattern(ScoreKind.SOFT_CAP, cap=cap)
      slopes = _fit_alibi(call, scores, num_heads, q_idx, kv_idx, device)
      if slopes is not None:
        return ScorePattern(ScoreKind.ALIBI, slopes=slopes)
  except Exception:  # pylint: disable=broad-exception-caught
    return ScorePattern(ScoreKind.ARBITRARY)
  return ScorePattern(ScoreKind.ARBITRARY)


def _fit_soft_cap(call, scores, heads, q_idx, kv_idx, device) -> float | None:
  """Returns cap if score_mod is `cap * tanh(score / cap)` at every index."""
  n = scores.numel()
  big = torch.full((n,), _SATURATING_SCORE, device=device)
  cap = float(call(big, heads, q_idx, kv_idx)[0])
  if not (cap > 0.0 and torch.isfinite(torch.tensor(cap))):
    return None
  expected = cap * torch.tanh(scores / cap)
  actual = call(scores, heads, q_idx, kv_idx)
  ok = torch.allclose(actual.cpu(), expected.cpu(), rtol=1e-4, atol=1e-5)
  return cap if ok else None


def _fit_alibi(
    call, scores, num_heads, q_idx, kv_idx, device
) -> torch.Tensor | None:
  """Returns per-head slopes if score_mod is `score + slope[h] * (q - kv)`."""
  zero = torch.zeros(1, dtype=torch.float32, device=device)
  one = torch.ones(1, dtype=torch.int32, device=device)
  slopes = []
  for head in range(num_heads):
    h = torch.full((1,), head, dtype=torch.int32, device=device)
    # Bias for q - kv == 1, with score 0.
    slopes.append(float(call(zero, h, one, 0 * one)[0]))
  slopes_t = torch.tensor(slopes, dtype=torch.float32)
  n = scores.numel()
  heads = torch.arange(n, dtype=torch.int32, device=device) % num_heads
  bias = slopes_t.to(device)[heads.long()] * (q_idx - kv_idx).float()
  expected = scores + bias
  actual = call(scores, heads, q_idx, kv_idx)
  ok = torch.allclose(actual.cpu(), expected.cpu(), rtol=1e-4, atol=1e-4)
  return slopes_t if ok else None
