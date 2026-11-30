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

"""Numerical parity and throughput of flex_attention in a Llama-style block.

For each attention variant (causal, sliding window, packed documents, logit
soft-cap, ALiBi) this runs the attention sublayer of a GQA transformer block
(q/k/v projections, flex_attention, output projection) forward and backward and
reports:

* Parity: the error of the output and of the gradients of the input, the
  weights and the activations, against an fp32 reference built from plain
  tensor ops. The flex_attention error must not exceed a small multiple of the
  error that bf16 scaled_dot_product_attention has against the same reference,
  so the gate scales with the dtype instead of using a hard-coded tolerance.
* Throughput: tokens per second and model FLOPs utilization (MFU) of the block.
  The FLOPs of masked-out blocks are not counted, as in the FlexAttention paper.

Example (Llama 3 8B attention shapes on one TPU chip):

  python flex_attention_benchmark.py --device=tpu --seq_len=8192

On a machine without an accelerator, use `--device=cpu` with small shapes.
"""

import argparse
import dataclasses
import json
import math
import sys
import time

import torch
from torch.nn.attention import flex_attention as fa
import torch.nn.functional as F

# Peak dense bf16 FLOP/s per chip, matched by substring of the device name.
_PEAK_FLOPS = {
    "v5 lite": 197e12,
    "v5e": 197e12,
    "v6e": 918e12,
    "v7": 2307e12,
    "t4": 65e12,
    "l4": 121e12,
    "a100": 312e12,
    "h100": 989e12,
}
# Allowed ratio between flex_attention's error and bf16 SDPA's error.
_PARITY_SLACK = 2.0

VARIANTS = ("causal", "sliding_window", "document", "soft_cap", "alibi")


@dataclasses.dataclass(frozen=True)
class Config:
  """Shapes of the attention sublayer (defaults: Llama 3 8B)."""

  batch: int = 1
  seq_len: int = 2048
  dim: int = 4096
  num_heads: int = 32
  num_kv_heads: int = 8
  head_dim: int = 128
  window: int = 1024
  num_docs: int = 4
  soft_cap: float = 50.0


def make_variant(name: str, cfg: Config, device: torch.device):
  """Returns (mask_mod, score_mod) of an attention variant."""
  seq = cfg.seq_len
  if name == "causal":
    return (lambda b, h, q, kv: q >= kv), None
  if name == "sliding_window":
    window = cfg.window
    return (lambda b, h, q, kv: (q >= kv) & (q - kv < window)), None
  if name == "document":
    ids = torch.repeat_interleave(
        torch.arange(cfg.num_docs, device=device),
        math.ceil(seq / cfg.num_docs),
    )[:seq].to(torch.int32)
    return (
        lambda b, h, q, kv: (ids[q.long()] == ids[kv.long()]) & (q >= kv)
    ), None
  if name == "soft_cap":
    cap = cfg.soft_cap
    return (lambda b, h, q, kv: q >= kv), (
        lambda s, b, h, q, kv: cap * torch.tanh(s / cap)
    )
  if name == "alibi":
    heads = cfg.num_heads
    slopes = -(
        2.0 ** (-8.0 * (torch.arange(heads, device=device) + 1) / heads)
    ).float()
    return (lambda b, h, q, kv: q >= kv), (
        lambda s, b, h, q, kv: s + slopes[h.long()] * (q - kv)
    )
  raise ValueError(f"unknown variant {name!r}; expected one of {VARIANTS}")


def reference_attention(q, k, v, mask_mod, score_mod, scale):
  """fp32 attention from plain tensor ops, with the mods applied densely."""
  batch, heads, q_len, _ = q.shape
  kv_len = k.shape[-2]
  k = k.repeat_interleave(heads // k.shape[1], dim=1)
  v = v.repeat_interleave(heads // v.shape[1], dim=1)
  scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
  dev = q.device
  b = torch.arange(batch, device=dev, dtype=torch.int32).view(-1, 1, 1, 1)
  h = torch.arange(heads, device=dev, dtype=torch.int32).view(1, -1, 1, 1)
  q_idx = torch.arange(q_len, device=dev, dtype=torch.int32).view(1, 1, -1, 1)
  kv_idx = torch.arange(kv_len, device=dev, dtype=torch.int32).view(1, 1, 1, -1)
  if score_mod is not None:
    scores = score_mod(scores, b, h, q_idx, kv_idx)
  mask = mask_mod(b, h, q_idx, kv_idx).broadcast_to(scores.shape)
  scores = scores.masked_fill(~mask, float("-inf"))
  probs = torch.softmax(scores.float(), dim=-1).to(v.dtype)
  return torch.einsum("bhqk,bhkd->bhqd", probs, v)


class Block(torch.nn.Module):
  """Attention sublayer of a GQA transformer block."""

  def __init__(self, cfg: Config, dtype: torch.dtype):
    super().__init__()
    self.cfg = cfg
    kw = dict(bias=False, dtype=dtype)
    hq, hkv, d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    self.wq = torch.nn.Linear(cfg.dim, hq * d, **kw)
    self.wk = torch.nn.Linear(cfg.dim, hkv * d, **kw)
    self.wv = torch.nn.Linear(cfg.dim, hkv * d, **kw)
    self.wo = torch.nn.Linear(hq * d, cfg.dim, **kw)

  def forward(self, x, attention):
    cfg = self.cfg
    bsz, seq, _ = x.shape

    def split(t, heads):
      return t.view(bsz, seq, heads, cfg.head_dim).transpose(1, 2)

    q = split(self.wq(x), cfg.num_heads)
    k = split(self.wk(x), cfg.num_kv_heads)
    v = split(self.wv(x), cfg.num_kv_heads)
    out = attention(q, k, v)
    return self.wo(out.transpose(1, 2).reshape(bsz, seq, -1))


def _sync(device: torch.device):
  if device.type != "cpu":
    torch.accelerator.synchronize()


def _grads(block, x, attention, grad_out, forward_only=False):
  """Returns (out, dx, weight grads); the grads are empty if forward_only."""
  if forward_only:
    with torch.no_grad():
      return block(x, attention).float(), x.new_zeros(0).float(), []
  block.zero_grad(set_to_none=True)
  x = x.detach().requires_grad_(True)
  out = block(x, attention)
  out.backward(grad_out)
  weights = [p.grad.float() for p in block.parameters()]
  return out.detach().float(), x.grad.float(), weights


def check_parity(cfg, variant, device, dtype, seed=0):
  """Returns the per-tensor error ratios of flex_attention vs bf16 SDPA."""
  torch.manual_seed(seed)
  mask_mod, score_mod = make_variant(variant, cfg, device)
  block = Block(cfg, dtype).to(device)
  x = torch.randn(cfg.batch, cfg.seq_len, cfg.dim, device=device, dtype=dtype)
  grad_out = torch.randn_like(x)
  scale = cfg.head_dim**-0.5
  block_mask = fa.create_block_mask(
      mask_mod, None, None, cfg.seq_len, cfg.seq_len, device=device
  )

  def flex(q, k, v):
    return fa.flex_attention(
        q, k, v, score_mod=score_mod, block_mask=block_mask,
        scale=scale, enable_gqa=True,
    )

  # The mods capture device tensors, so the CPU reference gets its own.
  ref_mask_mod, ref_score_mod = make_variant(variant, cfg, torch.device("cpu"))

  def ref32(q, k, v):
    return reference_attention(q, k, v, ref_mask_mod, ref_score_mod, scale)

  def sdpa_ref(q, k, v):
    return reference_attention(q, k, v, mask_mod, score_mod, scale)

  def sdpa(q, k, v):
    if score_mod is not None:  # SDPA cannot express score_mod.
      return sdpa_ref(q, k, v)
    mask = fa.create_mask(
        mask_mod, 1, 1, cfg.seq_len, cfg.seq_len, device=device
    )
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale, enable_gqa=True
    )

  # fp32 reference on CPU from the same bf16 parameters and inputs.
  ref_block = Block(cfg, torch.float32)
  ref_block.load_state_dict(
      {n: p.detach().float().cpu() for n, p in block.state_dict().items()}
  )
  # Upstream flex_attention has no CPU backward, so CPU checks only the output.
  fwd = device.type == "cpu"
  ref = _grads(ref_block, x.cpu().float(), ref32, grad_out.cpu().float(), fwd)
  flex_res = _grads(block, x, flex, grad_out, fwd)
  sdpa_res = _grads(block, x, sdpa, grad_out, fwd)

  names = ["out", "dx"] + [f"d{n}" for n, _ in block.named_parameters()]
  if fwd:
    names = names[:1]

  def flat(res):
    return [res[0], res[1], *res[2]][: len(names)]

  report = {}
  for name, r, f_, s_ in zip(names, flat(ref), flat(flex_res), flat(sdpa_res)):
    scale_ref = r.abs().max().clamp_min(1e-6)
    flex_err = ((f_.cpu() - r).abs().max() / scale_ref).item()
    sdpa_err = ((s_.cpu() - r).abs().max() / scale_ref).item()
    report[name] = {
        "flex_rel_err": flex_err,
        "sdpa_bf16_rel_err": sdpa_err,
        "ok": flex_err <= _PARITY_SLACK * max(sdpa_err, 1e-6),
    }
  return report


def attention_flops(cfg: Config, density: float) -> float:
  """Forward FLOPs of the attention matmuls over the unmasked fraction."""
  return 4.0 * cfg.batch * cfg.num_heads * cfg.seq_len**2 * cfg.head_dim * density


def block_flops(cfg: Config, density: float) -> float:
  """FLOPs of one forward + backward step (backward = 2x forward matmuls)."""
  proj = 2.0 * cfg.batch * cfg.seq_len * cfg.dim * cfg.head_dim * (
      2 * cfg.num_heads + 2 * cfg.num_kv_heads
  )
  # Attention backward recomputes scores: 2.5x the forward (5 vs 2 matmuls).
  return 3.0 * proj + 3.5 * attention_flops(cfg, density)


def peak_flops(device: torch.device) -> float | None:
  if device.type == "cpu":
    return None
  name = (
      torch.cuda.get_device_name(0)
      if device.type == "cuda"
      else str(torch.accelerator.current_accelerator())
  ).lower()
  for key, value in _PEAK_FLOPS.items():
    if key in name:
      return value
  return None


def benchmark(cfg, variant, device, dtype, steps, warmup, compile_flex):
  """Returns step time, tokens/s and MFU of the block's fwd + bwd."""
  mask_mod, score_mod = make_variant(variant, cfg, device)
  block = Block(cfg, dtype).to(device)
  x = torch.randn(
      cfg.batch, cfg.seq_len, cfg.dim, device=device, dtype=dtype,
      requires_grad=True,
  )
  block_mask = fa.create_block_mask(
      mask_mod, None, None, cfg.seq_len, cfg.seq_len, device=device
  )
  density = 1.0 - block_mask.sparsity() / 100.0
  flex = (
      torch.compile(fa.flex_attention) if compile_flex else fa.flex_attention
  )

  def attention(q, k, v):
    return flex(
        q, k, v, score_mod=score_mod, block_mask=block_mask,
        scale=cfg.head_dim**-0.5, enable_gqa=True,
    )

  def step():
    block(x, attention).sum().backward()

  for _ in range(warmup):
    step()
  _sync(device)
  start = time.perf_counter()
  for _ in range(steps):
    step()
  _sync(device)
  seconds = (time.perf_counter() - start) / steps
  peak = peak_flops(device)
  flops = block_flops(cfg, density)
  return {
      "step_ms": seconds * 1e3,
      "tokens_per_s": cfg.batch * cfg.seq_len / seconds,
      "density": density,
      "mfu": flops / seconds / peak if peak else None,
  }


def main(argv=None) -> int:
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("--device", default="tpu")
  parser.add_argument("--dtype", default="bfloat16")
  parser.add_argument("--variants", default=",".join(VARIANTS))
  parser.add_argument("--seq_len", type=int, default=2048)
  parser.add_argument("--batch", type=int, default=1)
  parser.add_argument("--dim", type=int, default=4096)
  parser.add_argument("--num_heads", type=int, default=32)
  parser.add_argument("--num_kv_heads", type=int, default=8)
  parser.add_argument("--head_dim", type=int, default=128)
  parser.add_argument("--window", type=int, default=1024)
  parser.add_argument("--steps", type=int, default=10)
  parser.add_argument("--warmup", type=int, default=3)
  parser.add_argument("--skip_parity", action="store_true")
  parser.add_argument("--skip_benchmark", action="store_true")
  parser.add_argument("--compile_flex", action="store_true",
                      help="torch.compile flex_attention (needed on CUDA).")
  parser.add_argument("--json", default=None, help="Write results here.")
  args = parser.parse_args(argv)

  cfg = Config(
      batch=args.batch, seq_len=args.seq_len, dim=args.dim,
      num_heads=args.num_heads, num_kv_heads=args.num_kv_heads,
      head_dim=args.head_dim, window=args.window,
  )
  device = torch.device(args.device)
  dtype = getattr(torch, args.dtype)
  results, failed = {}, False
  for variant in args.variants.split(","):
    entry = results.setdefault(variant, {})
    if not args.skip_parity:
      entry["parity"] = check_parity(cfg, variant, device, dtype)
      bad = [n for n, r in entry["parity"].items() if not r["ok"]]
      failed |= bool(bad)
      print(f"[{variant}] parity {'FAIL ' + str(bad) if bad else 'ok'}")
    if not args.skip_benchmark and device.type != "cpu":
      entry["perf"] = benchmark(
          cfg, variant, device, dtype, args.steps, args.warmup,
          args.compile_flex,
      )
      print(f"[{variant}] {json.dumps(entry['perf'])}")
  if args.json:
    with open(args.json, "w") as f:
      json.dump({"config": dataclasses.asdict(cfg), "results": results}, f,
                indent=2)
  return 1 if failed else 0


if __name__ == "__main__":
  sys.exit(main())
