# Lower FlexAttention to TPU kernels

This page describes how TorchTPU runs `torch.nn.attention.flex_attention` on TPU
and what remains to make every variant as fast as a fused kernel. Read it if you
work on the FlexAttention kernels, the `flex_attention` redirect, or the
SplashAttention integration.

## How a call reaches a kernel

`flex_attention_redirect.patch()` replaces `flex_attention` when TorchTPU loads.
For a TPU call it asks `flex_attention_routing.choose` for a route, and uses
the cheapest kernel that reproduces the call exactly:

| Route | When | Kernel |
| --- | --- | --- |
| `SDPA` | No `score_mod`, no LSE requested | Flash attention through `scaled_dot_product_attention` |
| `SPLASH` | Sliding window, documents, or soft-capping, with JAX installed | SplashAttention through `splash_sdpa` |
| `KILN` | Any other `score_mod`, or an LSE request | Kiln forward kernel and a recomputing backward |
| `UPSTREAM` | `float16`, `max_scores`, or invalid head counts | PyTorch's reference path |

The `SDPA` route keeps its existing behavior: causal masks use `is_causal`,
equal-length documents are folded into the batch, and other masks become an
additive bias, which costs S x S memory.

The `SPLASH` route needs `q_len == kv_len`, a length that is a multiple of 128,
and a `BlockMask` that lists exactly the blocks where `mask_mod` is True,
because SplashAttention builds its own block lists.

The `KILN` route needs block sizes that divide the sequence lengths. Under
`torch.compile`, this route runs outside the graph.

## Classify masks and score mods

`flex_pattern` decides the patterns. It evaluates the callable instead of
walking the FX graph, so it recognizes a pattern however it is written
(`q_idx >= kv_idx`, `kv_idx <= q_idx`).

*   `classify_mask_mod` returns `FULL`, `CAUSAL`, `SLIDING_WINDOW`, `DOCUMENT`
    or `ARBITRARY`. It reports a pattern only if it matches the callable at
    every `(q_idx, kv_idx)`, evaluated in chunks of 1,024 rows. Document ids
    come from where token `i` cannot see token `i - 1`.
*   `classify_score_mod` returns `NONE`, `SOFT_CAP`, `ALIBI` or `ARBITRARY`. It
    fits the parameter (the cap, or one slope per head) and then checks the fit
    on 64 random probes.

Classification inspects only batch 0 and head 0, so the redirect uses it only
for a `BlockMask` with one batch and head entry. Results are cached per
`BlockMask` and per `score_mod`. Under `torch.compile`, the routing decision is
a `torch.compiler.assume_constant_result`, so it is made once at trace time.

## Backward of the Kiln route

`flex_attention_autograd.attention` wraps the Kiln forward kernel in an
`autograd.Function`. Its backward recomputes attention for chunks of query rows,
holding at most 2^26 scores at a time, and differentiates them. It returns
`dq`, `dk`, `dv`, and the gradients of every tensor that `score_mod` reads,
such as learned ALiBi slopes or a relative position bias table. It finds those
tensors by walking the autograd graph of one `score_mod` call.

## Numerical conventions

These details decide whether a kernel that compiles also matches PyTorch.

*   **LSE units.** `flex_attention` returns the LSE in natural-log units. The
    Kiln kernel returns log2 units, so the redirect multiplies by `ln(2)`.
    SplashAttention returns natural-log units.
*   **Window size.** A sliding-window `mask_mod` with `q_idx - kv_idx < W` lets
    a query see `W` keys, itself included. SplashAttention's `LocalMask` counts
    only earlier keys, so the redirect passes `W - 1`.
*   **Scale.** The Splash kernel does not apply `sm_scale`. `splash_sdpa`
    multiplies the query by the scale before the call, which also keeps `dq`
    correct.
*   **Soft-capping.** `flex_attention` applies `score_mod` to the scaled score,
    and SplashAttention applies the cap to the logits of the scaled query, so
    both compute `cap * tanh(q k^T * scale / cap)`.
*   **Empty rows.** A row with no visible key returns zeros. The recomputing
    backward also returns zero gradients for it instead of `NaN`.
*   **Dynamic shapes.** Pallas kernels do not support bounded dynamic shapes.
    Pad to a multiple of the block size and mask the padding.

## Test and benchmark

These tests run on CPU:

*   `tests/compile/flex_pattern_test.py`: the classifier.
*   `tests/compile/flex_attention_routing_test.py`: the routing rules.
*   `tests/compile/flex_attention_autograd_test.py`: the recomputing backward,
    against autograd of a dense reference.
*   `tests/pallas/splash_attention_jax_test.py`: SplashAttention with
    soft-capping and windows, in Pallas interpret mode.

These tests need a TPU:

*   `tests/compile/flex_attention_test.py`: the Kiln kernels.
*   `tests/compile/flex_attention_redirect_test.py`: each route end to end,
    eager and compiled, including gradients.

`examples/flex_attention/flex_attention_benchmark.py` compares forward and
backward against an fp32 reference and reports tokens per second and MFU on a
Llama-style GQA block. See its
[README](../../examples/flex_attention/README.md).

## Remaining work

1.  Replace the recomputing backward with a fused Kiln dQ kernel next to
    `_flex_attention_bwd_dkv`, with `score_mod` differentiated in the tile.
2.  Run the Kiln route inside the `torch.compile` graph instead of outside it.
3.  Tune SplashAttention block sizes per sequence length from benchmark runs.
4.  Route ALiBi to a SplashAttention variant with an additive bias.
