"""Naive attention against scaled_dot_product_attention, on this model's shapes.

The training path never needs the attention matrix; only the co-activation
extraction does. If SDPA is materially cheaper the two can be split, and the
memory it frees decides whether a longer window is affordable.
"""
import math, time
import numpy as np
import torch
import torch.nn.functional as F

B, H, D = 20, 12, 64          # batch, heads, dim per head
dev = "cuda"


def naive(q, k, v, mask, p):
    s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(D)
    s = s + (1.0 - mask) * -10000.0   # mask already matches q dtype
    a = F.softmax(s, dim=-1)
    a = F.dropout(a, p, training=True)
    return torch.matmul(a, v)


def sdpa(q, k, v, mask, p):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask.bool(), dropout_p=p)


def run(fn, L, iters=12):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    q, k, v = (torch.randn(B, H, L, D, device=dev, dtype=torch.float16, requires_grad=True)
               for _ in range(3))
    mask = torch.ones(B, 1, 1, L, device=dev, dtype=torch.float16)
    mask[:, :, :, int(L * 0.73):] = 0            # the real padding fraction
    for _ in range(3):
        fn(q, k, v, mask, 0.1).sum().backward()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(iters):
        fn(q, k, v, mask, 0.1).sum().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3, torch.cuda.max_memory_allocated() / 1e9


print(f"batch {B}, {H} heads, {D} dim/head, fp16, fwd+bwd, one layer")
print(f"{'seq len':>9}{'naive ms':>11}{'SDPA ms':>10}{'speedup':>9}"
      f"{'naive GB':>11}{'SDPA GB':>10}{'saved':>8}")
for L in (1024, 2048, 4096):
    try:
        tn, mn = run(naive, L)
    except torch.cuda.OutOfMemoryError:
        tn = mn = float("nan")
    ts, ms = run(sdpa, L)
    sp = tn / ts if tn == tn else float("nan")
    print(f"{L:>9,}{tn:>11.2f}{ts:>10.2f}{sp:>8.2f}x{mn:>11.2f}{ms:>10.2f}{mn - ms:>8.2f}")
