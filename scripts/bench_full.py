"""Peak memory and step time for the real 169M model, fused attention.

One GPU, forward + backward + optimizer step, so the number is what one DDP
rank will actually hold. Training uses fp16 autocast, as the run does.
"""
import sys, time
sys.path.insert(0, ".")
import torch
from torch.amp import autocast, GradScaler
from src.model.ees_transformer_v2 import create_ees_v2_model
from src.model.set_completion import set_completion_loss

dev = "cuda"
V, T = 63121, 31
model = create_ees_v2_model(vocab_size=V, num_tissues=T, model_size="large",
                            output_attentions=False).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
scaler = GradScaler("cuda")
print(f"  params {sum(p.numel() for p in model.parameters()):,}")
print(f"{'seq':>7}{'batch':>7}{'peak GB':>10}{'ms/step':>10}{'samples/s':>11}")

for L, B in ((1024, 20), (2048, 20), (4096, 20), (4096, 10), (2048, 40)):
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ids = torch.randint(5, V, (B, L), device=dev)
        am = torch.ones(B, L, dtype=torch.long, device=dev)
        am[:, int(L * 0.73):] = 0
        lab = torch.full((B, L), -100, device=dev)
        k = max(1, int(L * 0.15))
        lab[:, :k] = ids[:, :k]
        tis = torch.randint(0, T, (B,), device=dev)
        ex = torch.full((B, 8), -1, device=dev)

        def step():
            opt.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=am, labels=lab,
                            tissue_labels=tis, set_completion=True, extra_ids=ex)
                loss = out["mlm_loss"] + out["tissue_loss"]
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()

        for _ in range(3): step()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(6): step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 6 * 1e3
        gb = torch.cuda.max_memory_allocated() / 1e9
        print(f"{L:>7,}{B:>7}{gb:>10.1f}{ms:>10.0f}{B/(ms/1e3):>11.1f}")
    except torch.cuda.OutOfMemoryError:
        print(f"{L:>7,}{B:>7}{'OOM':>10}")
        torch.cuda.empty_cache()
