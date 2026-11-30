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

"""Tests the recomputing flex_attention backward on CPU."""

import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch.nn.attention import flex_attention as fa
from torch_tpu._internal.compile import flex_attention_autograd as faa

_SEQ = 256
_DIM = 32


def _causal(b, h, q, kv):
  return q >= kv


def _dense_reference(q, k, v, keep, score_mod, scale):
  """Differentiable dense attention; `keep` is bool [S, S] or broadcastable."""
  heads = q.shape[1]
  k = k.repeat_interleave(heads // k.shape[1], dim=1)
  v = v.repeat_interleave(heads // v.shape[1], dim=1)
  s = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
  if score_mod is not None:
    dev = q.device
    i32 = dict(device=dev, dtype=torch.int32)
    b = torch.arange(q.shape[0], **i32).view(-1, 1, 1, 1)
    h = torch.arange(heads, **i32).view(1, -1, 1, 1)
    qi = torch.arange(s.shape[-2], dtype=torch.int32).view(1, 1, -1, 1)
    ki = torch.arange(s.shape[-1], dtype=torch.int32).view(1, 1, 1, -1)
    s = score_mod(s, b, h, qi, ki)
  s = s.masked_fill(~keep, float("-inf"))
  return torch.einsum("bhqk,bhkd->bhqd", torch.softmax(s, -1), v)


def _upstream_forward(block_mask, score_mod, scale):
  """Forward kernel stand-in: upstream flex_attention (CPU eager)."""

  def forward(q, k, v):
    out, lse = fa.flex_attention(
        q.detach(), k.detach(), v.detach(), score_mod=score_mod,
        block_mask=block_mask, scale=scale, enable_gqa=True, return_lse=True,
    )
    return out, lse

  return forward


def _dense_mask(mask_mod, q_len=_SEQ, kv_len=_SEQ):
  return fa.create_mask(mask_mod, 1, 1, q_len, kv_len, device="cpu")


class FlexAttentionAutogradTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    torch.manual_seed(0)

  def _qkv(self, heads=4, kv_heads=2, q_len=_SEQ, kv_len=_SEQ):
    def rand(h, n):
      return torch.randn(1, h, n, _DIM, dtype=torch.float64).float()

    return (
        rand(heads, q_len).requires_grad_(),
        rand(kv_heads, kv_len).requires_grad_(),
        rand(kv_heads, kv_len).requires_grad_(),
    )

  def _check(self, mask_mod, score_mod=None, params=(), **shapes):
    q, k, v = self._qkv(**shapes)
    scale = _DIM**-0.5
    q_len, kv_len = q.shape[-2], k.shape[-2]
    block_mask = fa.create_block_mask(
        mask_mod, None, None, q_len, kv_len, device="cpu"
    )
    out, lse = faa.attention(
        _upstream_forward(block_mask, score_mod, scale),
        q, k, v, block_mask, score_mod, scale,
    )
    self.assertFalse(lse.requires_grad)
    grad_out = torch.randn_like(out)
    got = torch.autograd.grad(out, [q, k, v, *params], grad_out)

    ref = _dense_reference(
        q, k, v, _dense_mask(mask_mod, q_len, kv_len), score_mod, scale
    )
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    want = torch.autograd.grad(ref, [q, k, v, *params], grad_out)
    for name, g, w in zip(["dq", "dk", "dv", "dparams"], got, want):
      torch.testing.assert_close(g, w, atol=1e-4, rtol=1e-4, msg=name)

  def test_causal_gqa(self):
    self._check(_causal)

  def test_rectangular(self):
    self._check(_causal, q_len=128, kv_len=_SEQ)

  def test_documents_from_captured_ids(self):
    ids = torch.repeat_interleave(
        torch.arange(3), torch.tensor([100, 56, 100])
    )
    self._check(lambda b, h, q, kv: (ids[q] == ids[kv]) & (q >= kv))

  def test_soft_cap(self):
    self._check(_causal, lambda s, b, h, q, kv: 5.0 * torch.tanh(s / 5.0))

  def test_learned_alibi_slopes(self):
    slopes = torch.nn.Parameter(torch.linspace(-0.5, -0.01, 4))
    self._check(
        _causal,
        lambda s, b, h, q, kv: s + slopes[h] * (q - kv),
        params=[slopes],
    )

  def test_learned_relative_position_bias(self):
    table = torch.nn.Parameter(torch.randn(2 * _SEQ - 1) * 0.1)
    self._check(
        fa.noop_mask,
        lambda s, b, h, q, kv: s + table[q - kv + _SEQ - 1],
        params=[table],
    )

  def test_matches_across_chunks(self):
    with mock.patch.object(faa, "_MAX_SCORES_PER_CHUNK", 4 * _SEQ * 24):
      self.assertEqual(faa._rows_per_chunk(1, 4, _SEQ, _SEQ), 24)
      self._check(_causal)

  def test_fully_masked_rows_give_zero_output_and_gradients(self):
    q, k, v = self._qkv()
    listed = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    out = faa.attention_rows(
        q[:, :, :8], k, v, 0, listed, (128, 128),
        lambda b, h, qi, kv: (qi >= 4) & (kv <= qi), None, 1.0,
    )
    self.assertFalse(torch.isnan(out).any())
    torch.testing.assert_close(out[:, :, :4], torch.zeros_like(out[:, :, :4]))
    dq, dk = torch.autograd.grad(out.sum(), [q, k])
    self.assertFalse(torch.isnan(dq).any() or torch.isnan(dk).any())
    torch.testing.assert_close(dq[:, :, :4], torch.zeros_like(dq[:, :, :4]))

  def test_unlisted_blocks_are_masked(self):
    q, k, v = self._qkv(heads=2, kv_heads=2)
    # Lists only the diagonal blocks, although the mask_mod allows everything.
    block_mask = fa.BlockMask.from_kv_blocks(
        kv_num_blocks=torch.ones(1, 1, 2, dtype=torch.int32),
        kv_indices=torch.tensor([[[[0, 1], [1, 0]]]], dtype=torch.int32),
        BLOCK_SIZE=128,
        mask_mod=fa.noop_mask,
        seq_lengths=(_SEQ, _SEQ),
    )
    keep = torch.block_diag(
        torch.ones(128, 128, dtype=torch.bool),
        torch.ones(128, 128, dtype=torch.bool),
    )
    out = faa.attention_rows(
        q, k, v, 0, faa._listed_blocks(block_mask), (128, 128), None, None,
        0.5,
    )
    torch.testing.assert_close(
        out, _dense_reference(q, k, v, keep, None, 0.5), atol=1e-5, rtol=1e-5
    )

  def test_inference_skips_autograd(self):
    q, k, v = (t.detach() for t in self._qkv())
    block_mask = fa.create_block_mask(_causal, None, None, _SEQ, _SEQ, "cpu")
    forward = mock.Mock(return_value=(torch.zeros(1), torch.zeros(1)))
    out, _ = faa.attention(forward, q, k, v, block_mask, None, 1.0)
    forward.assert_called_once()
    self.assertIsNone(out.grad_fn)

  def test_captured_grad_tensors_finds_module_parameters(self):
    class Bias(torch.nn.Module):

      def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.frozen = torch.ones(())

      def score_mod(self, s, b, h, q, kv):
        return s * self.scale + self.frozen

    module = Bias()
    found = faa.captured_grad_tensors(module.score_mod, torch.device("cpu"))
    self.assertLen(found, 1)
    self.assertIs(found[0], module.scale)
    self.assertEqual(
        faa.captured_grad_tensors(lambda s, b, h, q, kv: s * math.pi, "cpu"),
        [],
    )


if __name__ == "__main__":
  absltest.main()
