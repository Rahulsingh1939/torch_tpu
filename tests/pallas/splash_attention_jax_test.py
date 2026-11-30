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

"""Tests the JAX side of splash_sdpa in Pallas interpret mode (no TPU)."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from torch_tpu._internal.ops import splash_attention

_BATCH, _HEADS, _SEQ, _DIM = 1, 2, 256, 128
_BLOCK = 128


def _reference(q, k, v, mask, scale, cap):
  """Dense attention; returns (out, natural-log lse)."""
  s = jnp.einsum("bhqd,bhkd->bhqk", q, k) * scale
  if cap is not None:
    s = cap * jnp.tanh(s / cap)
  s = jnp.where(mask, s, -jnp.inf)
  return jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(s, -1), v), (
      jax.nn.logsumexp(s, -1)
  )


def _causal(window=None):
  q = np.arange(_SEQ)[:, None]
  kv = np.arange(_SEQ)[None, :]
  mask = q >= kv
  if window is not None:
    mask &= q - kv <= window
  return mask


class SplashAttentionJaxTest(parameterized.TestCase):

  def _fns(self, **kwargs):
    return splash_attention._make_splash_attention_fn(
        seq_len=_SEQ,
        n_heads=_HEADS,
        n_kv_heads=_HEADS,
        block_q=_BLOCK,
        block_kv=_BLOCK,
        block_kv_compute=_BLOCK,
        block_q_dkv=_BLOCK,
        block_kv_dkv=_BLOCK,
        block_kv_dkv_compute=_BLOCK,
        interpret=True,
        **kwargs,
    )

  def _inputs(self):
    rng = np.random.default_rng(0)
    return tuple(
        jnp.asarray(
            rng.standard_normal((_BATCH, _HEADS, _SEQ, _DIM)), jnp.float32
        )
        for _ in range(3)
    )

  @parameterized.named_parameters(
      ("causal", None, None),
      ("soft_cap", None, 2.0),
      # LocalMask(window_size=(w, 0)) lets a query see itself and w earlier
      # keys: w + 1 in total.
      ("window", 32, None),
      ("window_soft_cap", 32, 2.0),
  )
  def test_forward_and_backward_match_reference(self, window, cap):
    q, k, v = self._inputs()
    scale = _DIM**-0.5
    fwd, bwd = self._fns(
        scale=scale, local_window_size=window, attn_logits_soft_cap=cap
    )
    mask = _causal(window)
    out, lse = fwd(q, k, v)
    ref_out, ref_lse = _reference(q, k, v, mask, scale, cap)
    np.testing.assert_allclose(out, ref_out, atol=2e-5, rtol=2e-5)
    # Natural-log units, as torch.nn.attention.flex_attention returns.
    np.testing.assert_allclose(lse, ref_lse, atol=2e-5, rtol=2e-5)

    grad_out = jnp.asarray(
        np.random.default_rng(1).standard_normal(out.shape), jnp.float32
    )
    dq, dk, dv = bwd(q, k, v, out, lse, grad_out)
    _, vjp = jax.vjp(
        lambda a, b, c: _reference(a, b, c, mask, scale, cap)[0], q, k, v
    )
    for got, want in zip((dq, dk, dv), vjp(grad_out)):
      np.testing.assert_allclose(got, want, atol=1e-4, rtol=1e-4)

  def test_soft_cap_changes_the_output(self):
    q, k, v = self._inputs()
    q = q * 8.0  # Large logits, so the cap matters.
    capped, _ = self._fns(scale=1.0, attn_logits_soft_cap=1.0)[0](q, k, v)
    uncapped, _ = self._fns(scale=1.0)[0](q, k, v)
    self.assertGreater(float(jnp.abs(capped - uncapped).max()), 1e-2)


if __name__ == "__main__":
  absltest.main()
