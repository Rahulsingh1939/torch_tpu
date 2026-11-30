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

"""Tests that TPU flex_attention calls reach the right kernel and are exact."""

import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch.nn.attention import flex_attention as fa
from torch_tpu._internal.compile import flex_attention as tpu_flex
from torch_tpu._internal.ops import splash_attention

_SEQ = 512
_DIM = 128
_HEADS = 4
_KV_HEADS = 2
_IDS = torch.repeat_interleave(torch.arange(3), torch.tensor([200, 112, 200]))
_SLOPES = -torch.linspace(0.01, 0.3, _HEADS)


def _causal(b, h, q, kv):
  return q >= kv


def _window(b, h, q, kv):
  return (q >= kv) & (q - kv < 100)


def _soft_cap(s, b, h, q, kv):
  return 20.0 * torch.tanh(s / 20.0)


def _prefix(b, h, q, kv):
  return (kv < 64) | (q >= kv)


def _reference(q, k, v, mask_mod, score_mod):
  """float64 CPU attention; returns (out, natural-log lse)."""
  q, k, v = (t.detach().cpu().double().requires_grad_() for t in (q, k, v))
  groups = q.shape[1] // k.shape[1]
  kk = k.repeat_interleave(groups, 1)
  vv = v.repeat_interleave(groups, 1)
  s = q @ kk.transpose(-1, -2) / math.sqrt(_DIM)
  i32 = dict(dtype=torch.int32)
  b = torch.zeros(1, 1, 1, 1, **i32)
  h = torch.arange(q.shape[1], **i32).view(1, -1, 1, 1)
  qi = torch.arange(_SEQ, **i32).view(1, 1, -1, 1)
  ki = torch.arange(_SEQ, **i32).view(1, 1, 1, -1)
  if score_mod is not None:
    s = score_mod(s, b, h, qi, ki)
  s = s.masked_fill(~mask_mod(b, h, qi, ki), -math.inf)
  return (q, k, v), torch.softmax(s, -1) @ vv, torch.logsumexp(s, -1)


def _cpu_mods(mask_name, score_name):
  ids, slopes = _IDS, _SLOPES
  masks = {
      "causal": _causal,
      "window": _window,
      "documents": lambda b, h, q, kv: (ids[q] == ids[kv]) & (q >= kv),
      "prefix": _prefix,
  }
  scores = {
      None: None,
      "soft_cap": _soft_cap,
      "alibi": lambda s, b, h, q, kv: s + slopes[h] * (q - kv),
  }
  return masks[mask_name], scores[score_name]


def _tpu_mods(mask_name, score_name):
  ids, slopes = _IDS.to("tpu"), _SLOPES.to("tpu")
  masks = {
      "causal": _causal,
      "window": _window,
      "documents": lambda b, h, q, kv: (ids[q] == ids[kv]) & (q >= kv),
      "prefix": _prefix,
  }
  scores = {
      None: None,
      "soft_cap": _soft_cap,
      "alibi": lambda s, b, h, q, kv: s + slopes[h] * (q - kv),
  }
  return masks[mask_name], scores[score_name]


class FlexAttentionRedirectTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    torch.manual_seed(0)
    self.splash = self.enter_context(
        mock.patch.object(
            splash_attention, "splash_sdpa", wraps=splash_attention.splash_sdpa
        )
    )
    self.kiln = self.enter_context(
        mock.patch.object(
            tpu_flex, "flex_attention_fwd", wraps=tpu_flex.flex_attention_fwd
        )
    )

  @parameterized.named_parameters(
      ("window_splash", "window", None, "splash", False),
      ("documents_splash", "documents", None, "splash", False),
      ("soft_cap_splash", "causal", "soft_cap", "splash", False),
      ("alibi_kiln", "causal", "alibi", "kiln", False),
      ("lse_kiln", "prefix", None, "kiln", True),
  )
  def test_route_output_and_gradients(self, mask, score, route, return_lse):
    mask_mod, score_mod = _tpu_mods(mask, score)
    q, k, v = (
        torch.randn(1, h, _SEQ, _DIM, device="tpu", requires_grad=True)
        for h in (_HEADS, _KV_HEADS, _KV_HEADS)
    )
    block_mask = fa.create_block_mask(
        mask_mod, None, None, _SEQ, _SEQ, device="tpu"
    )
    result = fa.flex_attention(
        q, k, v, score_mod=score_mod, block_mask=block_mask, enable_gqa=True,
        return_lse=return_lse,
    )
    out, lse = result if return_lse else (result, None)
    self.assertEqual(self.splash.called, route == "splash")
    self.assertEqual(self.kiln.called, route == "kiln")

    (rq, rk, rv), ref_out, ref_lse = _reference(
        q, k, v, *_cpu_mods(mask, score)
    )
    tol = dict(atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(out.cpu().double(), ref_out, **tol)
    if return_lse:
      torch.testing.assert_close(lse.cpu().double(), ref_lse, **tol)
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, [q, k, v], grad)
    want = torch.autograd.grad(ref_out, [rq, rk, rv], grad.cpu().double())
    for g, w in zip(got, want):
      torch.testing.assert_close(g.cpu().double(), w, **tol)

  def test_learned_alibi_slopes_get_gradients(self):
    slopes = torch.nn.Parameter(_SLOPES.clone().to("tpu"))
    q, k, v = (
        torch.randn(1, h, _SEQ, _DIM, device="tpu")
        for h in (_HEADS, _KV_HEADS, _KV_HEADS)
    )
    block_mask = fa.create_block_mask(_causal, None, None, _SEQ, _SEQ, "tpu")
    out = fa.flex_attention(
        q, k, v, score_mod=lambda s, b, h, qi, kv: s + slopes[h] * (qi - kv),
        block_mask=block_mask, enable_gqa=True,
    )
    out.sum().backward()

    ref_slopes = _SLOPES.clone().double().requires_grad_()
    _, ref_out, _ = _reference(
        q, k, v, _causal, lambda s, b, h, qi, kv: s + ref_slopes[h] * (qi - kv)
    )
    ref_out.sum().backward()
    torch.testing.assert_close(
        slopes.grad.cpu().double(), ref_slopes.grad, atol=2e-3, rtol=2e-3
    )

  @parameterized.named_parameters(
      ("splash", "window", None), ("kiln", "causal", "alibi")
  )
  def test_compiled_matches_eager(self, mask, score):
    mask_mod, score_mod = _tpu_mods(mask, score)
    q, k, v = (
        torch.randn(1, h, _SEQ, _DIM, device="tpu")
        for h in (_HEADS, _KV_HEADS, _KV_HEADS)
    )
    block_mask = fa.create_block_mask(mask_mod, None, None, _SEQ, _SEQ, "tpu")

    def attention(q, k, v):
      return fa.flex_attention(
          q, k, v, score_mod=score_mod, block_mask=block_mask, enable_gqa=True
      )

    torch.testing.assert_close(
        torch.compile(attention, backend="tpu")(q, k, v).cpu(),
        attention(q, k, v).cpu(),
        atol=2e-3,
        rtol=2e-3,
    )


if __name__ == "__main__":
  absltest.main()
