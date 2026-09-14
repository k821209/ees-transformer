"""The fused and materialised attention paths must be the same function.

Dropout is off (eval mode) so the only differences allowed are floating-point.
The two masks are not identical by construction -- the materialised path adds
-10000 to masked scores while the fused one uses true -inf -- so padded key
positions receive a weight of exp(-10000) in one and exactly 0 in the other.
That difference is checked to be negligible at the real positions, which are
the only ones anything downstream reads.
"""
import sys
sys.path.insert(0, ".")
import torch
from src.model.ees_transformer_v2 import create_ees_v2_model

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
model = create_ees_v2_model(vocab_size=1000, num_tissues=5, model_size="small",
                            output_attentions=False).to(dev).eval()

B, L = 4, 96
ids = torch.randint(5, 1000, (B, L), device=dev)
am = torch.ones(B, L, dtype=torch.long, device=dev)
am[:, int(L * 0.7):] = 0                      # padding, as in training
ids[am == 0] = 0
tis = torch.randint(0, 5, (B,), device=dev)

with torch.no_grad():
    fused = model(input_ids=ids, attention_mask=am, tissue_labels=tis)
    exact = model(input_ids=ids, attention_mask=am, tissue_labels=tis,
                  output_attentions=True)

real = am.bool()
for key in ("tissue_logits", "tissue_pooled"):
    a, b = fused[key], exact[key]
    d = (a - b).abs().max().item()
    rel = d / b.abs().max().item()
    print(f"  {key:<16} max abs diff {d:.3e}   relative {rel:.3e}")
    assert rel < 1e-4, f"{key} differs between the two paths"

# the classification decision must be identical, not merely close
assert torch.equal(fused["tissue_logits"].argmax(-1), exact["tissue_logits"].argmax(-1)), \
    "the two paths disagree on the predicted class"

# and the analysis path must still hand back weights the extraction can read
assert exact["shared_attentions"] is not None and len(exact["shared_attentions"]) > 0
w = exact["shared_attentions"][0]
print(f"  analysis path returns weights {tuple(w.shape)}, rows sum to "
      f"{w.sum(-1).mean().item():.4f}")
assert fused.get("shared_attentions") is None, "the fused path should not build weights"

print("fused and materialised attention agree")
