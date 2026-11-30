# FlexAttention parity and throughput benchmark

`flex_attention_benchmark.py` runs the attention sublayer of a Llama-style GQA
block (Llama 3 8B shapes by default) through
`torch.nn.attention.flex_attention` for five variants: causal, sliding window,
packed documents, logit soft-capping and ALiBi.

For each variant it reports:

*   **Parity**: the error of the output and of the gradients against an fp32
    reference, relative to the error of `scaled_dot_product_attention` in the
    same dtype. The check fails if FlexAttention is more than twice as far from
    the reference as SDPA is.
*   **Throughput**: tokens per second and MFU of the block's forward and
    backward pass. Masked-out blocks do not count towards FLOPs.

```shell
# One TPU chip.
python flex_attention_benchmark.py --device=tpu --seq_len=8192

# A CUDA GPU as a reference. PyTorch needs the compiled FlexAttention here.
python flex_attention_benchmark.py --device=cuda --dtype=float16 \
    --compile_flex --seq_len=2048 --dim=2048 --num_heads=16 \
    --num_kv_heads=4 --head_dim=64

# Without an accelerator. Checks only the forward output.
python flex_attention_benchmark.py --device=cpu --dtype=float32 \
    --seq_len=256 --dim=128 --num_heads=4 --num_kv_heads=2 --head_dim=32
```

Use `--json=results.json` to save the numbers.
