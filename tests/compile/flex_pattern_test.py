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

"""Tests for flex_attention mask_mod / score_mod classification (CPU only)."""

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch_tpu._internal.compile import flex_pattern

MaskKind = flex_pattern.MaskKind
ScoreKind = flex_pattern.ScoreKind

_SEQ = 256


def _documents(lengths):
  return torch.repeat_interleave(
      torch.arange(len(lengths), dtype=torch.int32), torch.tensor(lengths)
  )


class ClassifyMaskModTest(parameterized.TestCase):

  def _classify(self, mask_mod, q_len=_SEQ, kv_len=_SEQ):
    return flex_pattern.classify_mask_mod(mask_mod, q_len, kv_len)

  def test_full(self):
    pattern = self._classify(lambda b, h, q, kv: q >= 0)
    self.assertEqual(pattern.kind, MaskKind.FULL)

  @parameterized.named_parameters(
      ("q_ge_kv", lambda b, h, q, kv: q >= kv),
      ("kv_le_q", lambda b, h, q, kv: kv <= q),
      ("not_future", lambda b, h, q, kv: ~(kv > q)),
  )
  def test_causal_however_written(self, mask_mod):
    self.assertEqual(self._classify(mask_mod).kind, MaskKind.CAUSAL)

  def test_causal_rectangular(self):
    pattern = self._classify(lambda b, h, q, kv: q >= kv, 128, 256)
    self.assertEqual(pattern.kind, MaskKind.CAUSAL)

  @parameterized.parameters(1, 8, 64, 255)
  def test_sliding_window(self, window):
    def mask_mod(b, h, q, kv):
      return (q >= kv) & (q - kv < window)

    pattern = self._classify(mask_mod)
    self.assertEqual(pattern.kind, MaskKind.SLIDING_WINDOW)
    self.assertEqual(pattern.window, window)

  def test_window_covering_the_sequence_is_causal(self):
    pattern = self._classify(lambda b, h, q, kv: (q >= kv) & (q - kv < _SEQ))
    self.assertEqual(pattern.kind, MaskKind.CAUSAL)

  def test_non_causal_band_is_arbitrary(self):
    pattern = self._classify(lambda b, h, q, kv: (q - kv).abs() < 8)
    self.assertEqual(pattern.kind, MaskKind.ARBITRARY)

  def test_causal_documents_from_captured_ids(self):
    ids = _documents([100, 56, 100])

    def mask_mod(b, h, q, kv):
      return (ids[q.long()] == ids[kv.long()]) & (q >= kv)

    pattern = self._classify(mask_mod)
    self.assertEqual(pattern.kind, MaskKind.DOCUMENT)
    self.assertEqual(pattern.inner, MaskKind.CAUSAL)
    torch.testing.assert_close(pattern.segment_ids, ids)

  def test_bidirectional_documents(self):
    ids = _documents([64, 128, 64])
    pattern = self._classify(
        lambda b, h, q, kv: ids[q.long()] == ids[kv.long()]
    )
    self.assertEqual(pattern.kind, MaskKind.DOCUMENT)
    self.assertEqual(pattern.inner, MaskKind.FULL)

  def test_windowed_documents(self):
    ids = _documents([128, 128])

    def mask_mod(b, h, q, kv):
      return (ids[q.long()] == ids[kv.long()]) & (q >= kv) & (q - kv < 16)

    pattern = self._classify(mask_mod)
    self.assertEqual(pattern.kind, MaskKind.DOCUMENT)
    self.assertEqual(pattern.inner, MaskKind.SLIDING_WINDOW)
    self.assertEqual(pattern.window, 16)

  def test_prefix_lm_is_arbitrary(self):
    pattern = self._classify(lambda b, h, q, kv: (kv < 32) | (q >= kv))
    self.assertEqual(pattern.kind, MaskKind.ARBITRARY)

  def test_python_control_flow_is_arbitrary(self):
    def mask_mod(b, h, q, kv):
      if q >= kv:  # Raises: ambiguous truth value of an index tensor.
        return q >= kv
      return kv >= 0

    self.assertEqual(self._classify(mask_mod).kind, MaskKind.ARBITRARY)

  def test_matches_dense_mask_across_chunks(self):
    # More rows than one evaluation chunk, so chunk boundaries are covered.
    n = flex_pattern._ROWS_PER_CHUNK * 2 + 64
    pattern = self._classify(lambda b, h, q, kv: q >= kv, n, n)
    self.assertEqual(pattern.kind, MaskKind.CAUSAL)
    # One wrong entry in the last chunk breaks the match.
    flipped = lambda b, h, q, kv: (q >= kv) & ~((q == n - 1) & (kv == 0))
    self.assertNotEqual(self._classify(flipped, n, n).kind, MaskKind.CAUSAL)


class ClassifyScoreModTest(parameterized.TestCase):

  def _classify(self, score_mod, heads=8):
    return flex_pattern.classify_score_mod(score_mod, heads, _SEQ, _SEQ)

  def test_none(self):
    self.assertEqual(self._classify(None).kind, ScoreKind.NONE)

  @parameterized.parameters(20.0, 30.0, 50.0)
  def test_soft_cap(self, cap):
    pattern = self._classify(
        lambda s, b, h, q, kv: cap * torch.tanh(s / cap)
    )
    self.assertEqual(pattern.kind, ScoreKind.SOFT_CAP)
    self.assertAlmostEqual(pattern.cap, cap, places=3)

  def test_alibi(self):
    slopes = -(2.0 ** (-8.0 * (torch.arange(8) + 1) / 8))

    def score_mod(s, b, h, q, kv):
      return s + slopes[h.long()] * (q - kv)

    pattern = self._classify(score_mod)
    self.assertEqual(pattern.kind, ScoreKind.ALIBI)
    torch.testing.assert_close(pattern.slopes, slopes)

  def test_alibi_reading_batch_index(self):
    slopes = -torch.linspace(0.01, 0.5, 8)

    def score_mod(s, b, h, q, kv):
      return s + slopes[h.long()] * (q - kv) + 0 * b

    self.assertEqual(self._classify(score_mod).kind, ScoreKind.ALIBI)

  def test_relative_bias_is_arbitrary(self):
    self.assertEqual(
        self._classify(lambda s, b, h, q, kv: s + (q - kv).abs() * 0.01).kind,
        ScoreKind.ARBITRARY,
    )

  def test_scaled_score_is_arbitrary(self):
    self.assertEqual(
        self._classify(lambda s, b, h, q, kv: s * 2.0).kind,
        ScoreKind.ARBITRARY,
    )

  def test_classification_is_deterministic(self):
    mod = lambda s, b, h, q, kv: 30.0 * torch.tanh(s / 30.0)
    self.assertEqual(self._classify(mod), self._classify(mod))


if __name__ == "__main__":
  absltest.main()
