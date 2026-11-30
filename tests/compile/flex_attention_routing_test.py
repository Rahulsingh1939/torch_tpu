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

"""Tests for choosing the flex_attention kernel (CPU only)."""

import dataclasses

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch.nn.attention import flex_attention as fa
from torch_tpu._internal.compile import flex_attention_routing as routing
from torch_tpu._internal.compile import flex_pattern

Route = routing.Route
MaskKind = flex_pattern.MaskKind
ScoreKind = flex_pattern.ScoreKind
MaskPattern = flex_pattern.MaskPattern
ScorePattern = flex_pattern.ScorePattern

_CALL = routing.Call(
    dtype=torch.bfloat16,
    q_len=1024,
    kv_len=1024,
    q_heads=8,
    kv_heads=2,
    enable_gqa=True,
    has_score_mod=False,
    need_lse=False,
    need_max_scores=False,
    splash_available=True,
    equal_documents=False,
    blocks_match_mask=True,
    blocks_divide_lengths=True,
)
_NONE = ScorePattern(ScoreKind.NONE)
_CAP = ScorePattern(ScoreKind.SOFT_CAP, cap=50.0)
_ALIBI = ScorePattern(ScoreKind.ALIBI, slopes=torch.ones(8))
_CAUSAL = MaskPattern(MaskKind.CAUSAL)
_WINDOW = MaskPattern(MaskKind.SLIDING_WINDOW, window=256)
_DOCS = MaskPattern(
    MaskKind.DOCUMENT, segment_ids=torch.zeros(1024), inner=MaskKind.CAUSAL
)
_ARBITRARY = MaskPattern(MaskKind.ARBITRARY)


def _call(**changes):
  return dataclasses.replace(_CALL, **changes)


class ChooseTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ("causal", _CAUSAL),
      ("full", MaskPattern(MaskKind.FULL)),
      ("arbitrary", _ARBITRARY),
  )
  def test_masks_without_score_mod_use_sdpa(self, mask):
    self.assertEqual(routing.choose(_CALL, mask, _NONE).route, Route.SDPA)

  def test_equal_documents_use_sdpa(self):
    plan = routing.choose(_call(equal_documents=True), _DOCS, _NONE)
    self.assertEqual(plan.route, Route.SDPA)

  def test_sliding_window_uses_splash_with_its_window_convention(self):
    plan = routing.choose(_CALL, _WINDOW, _NONE)
    self.assertEqual(
        plan,
        routing.Plan(Route.SPLASH, is_causal=True, local_window_size=255),
    )

  def test_documents_use_splash_segment_ids(self):
    plan = routing.choose(_CALL, _DOCS, _NONE)
    self.assertEqual(
        plan, routing.Plan(Route.SPLASH, is_causal=True, segment_ids=True)
    )

  def test_bidirectional_windowed_documents(self):
    docs = MaskPattern(
        MaskKind.DOCUMENT, window=64, segment_ids=torch.zeros(1024),
        inner=MaskKind.SLIDING_WINDOW,
    )
    plan = routing.choose(_CALL, docs, _NONE)
    self.assertEqual(plan.local_window_size, 63)
    self.assertTrue(plan.segment_ids)

  @parameterized.named_parameters(
      ("causal", _CAUSAL, True),
      ("full", MaskPattern(MaskKind.FULL), False),
  )
  def test_soft_cap_uses_splash(self, mask, is_causal):
    plan = routing.choose(_call(has_score_mod=True), mask, _CAP)
    self.assertEqual(
        plan, routing.Plan(Route.SPLASH, is_causal=is_causal, soft_cap=50.0)
    )

  @parameterized.named_parameters(
      ("alibi", _CAUSAL, _ALIBI),
      ("soft_cap_with_arbitrary_mask", _ARBITRARY, _CAP),
      ("arbitrary_score", _CAUSAL, ScorePattern(ScoreKind.ARBITRARY)),
  )
  def test_other_score_mods_use_kiln(self, mask, score):
    plan = routing.choose(_call(has_score_mod=True), mask, score)
    self.assertEqual(plan.route, Route.KILN)

  def test_lse_uses_kiln(self):
    plan = routing.choose(_call(need_lse=True), _WINDOW, _NONE)
    self.assertEqual(plan.route, Route.KILN)

  @parameterized.named_parameters(
      ("no_jax", dict(splash_available=False)),
      ("blocks_differ_from_mask", dict(blocks_match_mask=False)),
      ("unaligned", dict(q_len=1000, kv_len=1000)),
      ("cross_attention", dict(kv_len=2048)),
  )
  def test_falls_back_from_splash_to_kiln(self, changes):
    plan = routing.choose(_call(has_score_mod=True, **changes), _CAUSAL, _CAP)
    self.assertEqual(plan.route, Route.KILN)

  def test_falls_back_from_splash_to_sdpa_without_score_mod(self):
    plan = routing.choose(_call(splash_available=False), _WINDOW, _NONE)
    self.assertEqual(plan.route, Route.SDPA)

  @parameterized.named_parameters(
      ("float16", dict(dtype=torch.float16, has_score_mod=True)),
      ("max_scores", dict(need_max_scores=True)),
      ("gqa_not_enabled", dict(enable_gqa=False)),
      ("heads_not_divisible", dict(q_heads=6, kv_heads=4)),
      ("blocks_do_not_divide", dict(has_score_mod=True,
                                    blocks_divide_lengths=False)),
  )
  def test_upstream(self, changes):
    plan = routing.choose(_call(**changes), _ARBITRARY, _ALIBI)
    self.assertEqual(plan.route, Route.UPSTREAM)


class BlocksMatchMaskTest(absltest.TestCase):

  def test_create_block_mask_matches(self):
    def mask_mod(b, h, q, kv):
      return (q >= kv) & (q - kv < 200)

    block_mask = fa.create_block_mask(mask_mod, None, None, 1024, 1024, "cpu")
    self.assertTrue(
        routing.blocks_match_mask(block_mask, mask_mod, 1024, 1024, "cpu")
    )

  def test_dropped_block_does_not_match(self):
    block_mask = fa.BlockMask.from_kv_blocks(
        kv_num_blocks=torch.ones(1, 1, 2, dtype=torch.int32),
        kv_indices=torch.tensor([[[[0, 1], [1, 0]]]], dtype=torch.int32),
        BLOCK_SIZE=128,
        mask_mod=fa.noop_mask,
        seq_lengths=(256, 256),
    )
    self.assertFalse(
        routing.blocks_match_mask(block_mask, fa.noop_mask, 256, 256, "cpu")
    )

  def test_unaligned_lengths_do_not_match(self):
    block_mask = fa.create_block_mask(
        lambda b, h, q, kv: q >= kv, None, None, 1000, 1000, "cpu"
    )
    self.assertFalse(
        routing.blocks_match_mask(
            block_mask, lambda b, h, q, kv: q >= kv, 1000, 1000, "cpu"
        )
    )


if __name__ == "__main__":
  absltest.main()
