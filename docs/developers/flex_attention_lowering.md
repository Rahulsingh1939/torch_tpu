# Lower FlexAttention to TPU kernels

This page describes how TorchTPU runs `torch.nn.attention.flex_attention` on TPU
and what remains to make every FlexAttention variant fast in training. Read it
if you work on the FlexAttention kernels, the `flex_attention` redirect, or
SplashAttention integration.

## Current state

TorchTPU has three FlexAttention code paths. They differ in coverage and speed.

*   **SDPA redirect**
    (`src/torch_tpu/_internal/compile/flex_attention_redirect.py`). Handles the
    case with no `score_mod` and no requested LSE. It detects a causal mask or
    equal-length packed documents by evaluating the `BlockMask`, and calls
    `scaled_dot_product_attention`. Any other mask is passed as a dense additive
    bias, which materializes an S x S tensor.
*   **Kiln kernels** (`csrc/ops/flex_attention/` and
    `src/torch_tpu/_internal/compile/flex_attention.py`). A forward kernel and a
    dK/dV backward kernel that visit only the KV blocks listed in the
    `BlockMask`. They splice `score_mod` and `mask_mod` into the tile as
    StableHLO, so any pointwise callable works. Supported dtypes are `bfloat16`
    and `float32`. Nothing in the public `flex_attention` call reaches these
    kernels yet, only tests do.
*   **Upstream fallback.** Everything else runs PyTorch's eager reference
    implementation, which also materializes S x S scores.

The kernels have these gaps:

*   No dQ kernel, so `flex_attention_bwd` returns only `dk` and `dv`.
*   No gradient through `score_mod`, so a differentiable bias such as a learned
    relative position bias cannot train.
*   No autograd registration. The kernels are not reachable from
    `torch.autograd` or from the `flex_attention` higher-order operator under
    `torch.compile`.
*   Block sizes divide the sequence length. Variable lengths need padding.

## Lowering tiers

Pick the cheapest tier that reproduces the mask and score exactly.

| Tier | Mask and score | Target |
| --- | --- | --- |
| 1 | Full, causal, sliding window, documents, soft-cap | SplashAttention through `torch.tpu.pallas.jax_op` |
| 2 | Any pointwise `score_mod` or `mask_mod` (ALiBi, prefix LM, composed masks) | Kiln kernels |
| 3 | Data-dependent Python control flow | Upstream fallback |

Tier 1 reuses the existing `splash_sdpa` wrapper in
`src/torch_tpu/_internal/ops/splash_attention.py`. It already builds causal and
local masks and accepts segment ids. It needs a soft-cap argument, because it
currently passes `attn_logits_soft_cap=None` to the JAX kernel.

## Classify masks and score mods

`src/torch_tpu/_internal/compile/flex_pattern.py` decides the tier. It
evaluates the callable instead of walking the FX graph, so it recognizes a
pattern however it is written (`q_idx >= kv_idx`, `kv_idx <= q_idx`).

*   `classify_mask_mod` returns `FULL`, `CAUSAL`, `SLIDING_WINDOW`, `DOCUMENT`
    or `ARBITRARY`. It reports a pattern only if it matches the callable at
    every `(q_idx, kv_idx)`, evaluated in chunks of 1,024 rows so that memory
    stays bounded for long sequences. Document ids are recovered from where
    token `i` cannot see token `i - 1`.
*   `classify_score_mod` returns `NONE`, `SOFT_CAP`, `ALIBI` or `ARBITRARY`. It
    fits the parameter (the cap, or one slope per head) and then checks the fit
    on 64 random probes of score, head, query index and key index.

Classification only inspects batch 0 and head 0, so use it only when the
`BlockMask` has a single batch and head entry.

## Numerical conventions

These details decide whether a kernel that compiles also matches PyTorch.

*   **LSE units.** The `flex_attention` operator returns the LSE in log2 units,
    which the Kiln path already matches. SplashAttention returns natural-log
    units, so divide by `ln(2)` after calling it.
*   **Scale.** The Splash kernel does not apply `sm_scale`. Multiply the query
    by the scale before the call, which also keeps `dq` correct.
*   **Mask value.** Use a large finite negative value, never `-inf`. A tile
    that masks every key of a row otherwise produces `NaN`.
*   **Empty rows.** A row with no visible key, such as a document mask combined
    with a window, must return zeros and an LSE of `-inf`. The Kiln tests cover
    this case.
*   **Block sizes.** The default 512-token blocks can be slower than compiled
    SDPA. Choose block sizes per sequence length and benchmark them.
*   **Dynamic shapes.** Pallas kernels registered with `jax_op` do not support
    bounded dynamic shapes. Pad to a multiple of the block size and mask the
    padding.

## Test and benchmark

*   `tests/compile/flex_pattern_test.py` tests the classifier on CPU.
*   `tests/compile/flex_attention_test.py` tests the Kiln kernels on TPU.
*   `examples/flex_attention/flex_attention_benchmark.py` compares forward and
    backward against an fp32 reference and reports tokens per second and MFU
    for causal, sliding window, document, soft-cap, and ALiBi variants on a
    Llama-style GQA block. See its
    [README](../../examples/flex_attention/README.md).

## Remaining work

1.  Route the redirect through the classifier, and send tier 1 patterns to
    `splash_sdpa`. Add soft-cap support to `splash_sdpa`.
2.  Add a dQ kernel next to `_flex_attention_bwd_dkv` and register forward and
    backward with `torch.autograd`, so tier 2 trains.
3.  Differentiate `score_mod` in the dK/dV and dQ kernels.
4.  Lower the `flex_attention` higher-order operator under `torch.compile`
    through the same entry points.
5.  Run the benchmark on TPU and tune block sizes per sequence length.
6.  Remove the FlexAttention limitation from `docs/intro_to_torchtpu.md` when
    steps 1 to 4 land.
