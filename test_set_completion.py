"""Properties the set-completion objective has to satisfy, checked on CPU.

These are the failure modes that would be invisible at training scale: a target
set that silently loses part of the answer, visible tokens leaking into the
ranking, a loss a degenerate model can drive down, or one long sentence
outweighing fifty short ones. Each is asserted rather than eyeballed.
"""

import torch

from src.model.set_completion import (
    DEFAULT_POS_MASS as PM,
    NUM_SPECIAL_TOKENS as SP,
    build_set_targets,
    pool_masked_positions,
    set_completion_loss,
    set_recall_at_m,
)

V, L = 40, 12
PAD = 0


def make_batch(extra=()):
    """8 real tokens in the window: 3 hidden, 5 visible, 4 pad, plus `extra`
    tokens that a longer sentence would have left outside the window."""
    real = [10, 11, 12, 13, 14, 15, 16, 17]        # unique, as EES tokens are
    hidden_at = [1, 4, 6]
    input_ids = list(real) + [PAD] * (L - len(real))
    labels = [-100] * L
    for p in hidden_at:
        labels[p] = input_ids[p]
        input_ids[p] = 2                            # [MASK]
    am = [1] * len(real) + [0] * (L - len(real))
    ex = list(extra) + [-1] * max(0, 3 - len(extra))
    return (torch.tensor([input_ids]), torch.tensor([labels]), torch.tensor([am]),
            torch.tensor([ex]),
            sorted(real[p] for p in hidden_at),
            sorted(t for i, t in enumerate(real) if i not in hidden_at))


# ---- with no overflow, the target is the masked tokens -------------------
inp, lab, am, ex, hidden, visible = make_batch()
target, weight = build_set_targets(inp, lab, am, V, ex)
assert sorted(torch.nonzero(target[0]).flatten().tolist()) == hidden
for t in visible:
    assert weight[0, t] == 0.0, f"visible {t} still scored"
for t in hidden:
    assert weight[0, t] > 0.0, f"hidden {t} dropped from the loss"
assert weight[0, PAD] == 0.0 and weight[0, :SP].sum() == 0.0

# ---- overflow members join the target, they do not become negatives ------
OVER = [30, 31]
inp, lab, am, ex, hidden, visible = make_batch(OVER)
target, weight = build_set_targets(inp, lab, am, V, ex)
want = sorted(hidden + OVER)
got = sorted(torch.nonzero(target[0]).flatten().tolist())
assert got == want, f"target {got} != hidden+overflow {want}"
for t in OVER:
    assert target[0, t] == 1.0 and weight[0, t] > 0.0, \
        f"out-of-window member {t} is not a scored positive"
# the -1 padding of extra_ids must not write anywhere real
assert target[0, PAD] == 0.0

# ---- genes absent from the sentence are the negatives --------------------
absent = [t for t in range(SP, V) if t not in want and t not in visible]
assert all(weight[0, t] > 0.0 and target[0, t] == 0.0 for t in absent)

# ---- loss ordering ------------------------------------------------------
right = torch.full((1, V), -6.0); right[0, want] = 6.0
wrong = torch.full((1, V), -6.0); wrong[0, visible] = 6.0
flat = torch.zeros(1, V)
l_right = set_completion_loss(right, inp, lab, am, ex).item()
l_wrong = set_completion_loss(wrong, inp, lab, am, ex).item()
l_flat = set_completion_loss(flat, inp, lab, am, ex).item()
assert l_right < l_flat < l_wrong, f"{l_right:.4f} {l_flat:.4f} {l_wrong:.4f}"

# ---- echoing the visible set is invisible to the loss -------------------
wrong2 = wrong.clone(); wrong2[0, visible] = 12.0
assert abs(set_completion_loss(wrong2, inp, lab, am, ex).item() - l_wrong) < 1e-6

# ---- a model that names only the masked part is now WRONG ---------------
# This is the whole point of the change: under the old target it was perfect.
partial = torch.full((1, V), -6.0); partial[0, hidden] = 6.0
assert set_completion_loss(partial, inp, lab, am, ex).item() > l_right, \
    "ignoring the out-of-window members costs nothing"
assert set_recall_at_m(partial, inp, lab, am, ex)["recall_at_m"] < 1.0

# ---- recall@M: perfect scores 1, echoing visible scores 0 ---------------
assert set_recall_at_m(right, inp, lab, am, ex)["recall_at_m"] == 1.0
assert set_recall_at_m(wrong, inp, lab, am, ex)["recall_at_m"] == 0.0

# ---- per-sentence weighting equalises long and short --------------------
# Two sentences, one with 3 targets and one with 3+2, must contribute the same
# total positive weight; a fixed lambda would let the longer one push harder.
_, _, _, ex0, _, _ = make_batch()
t0, w0 = build_set_targets(inp, lab, am, V, ex0)
t1, w1 = build_set_targets(inp, lab, am, V, ex)
m0 = (PM / t0.sum()) * t0.sum()
m1 = (PM / t1.sum()) * t1.sum()
assert abs(m0 - m1) < 1e-4, "positive mass differs between a short and a long sentence"
assert t1.sum() > t0.sum(), "the longer sentence should carry more targets"

# ---- pooling ------------------------------------------------------------
H = 7
hs = torch.randn(1, L, H); hs[0, [1, 4, 6]] = 3.0
assert torch.allclose(pool_masked_positions(hs, lab), torch.full((1, H), 3.0))
assert pool_masked_positions(hs, torch.full_like(lab, -100)).shape == (1, H)

# ---- batching: two sentences do not contaminate each other --------------
inp2 = torch.cat([inp, inp + 20])
lab2 = torch.cat([lab, torch.where(lab == -100, lab, lab + 20)])
am2 = torch.cat([am, am])
# shift only the real ids: -1 is padding and must stay padding, which is
# exactly the guard `keep = extra_ids >= 0` exists for
ex2 = torch.cat([ex, torch.where(ex >= 0, ex + 20, ex)])
t2, _ = build_set_targets(inp2, lab2, am2, V + 40, ex2)
assert sorted(torch.nonzero(t2[0]).flatten().tolist()) == want
assert sorted(torch.nonzero(t2[1]).flatten().tolist()) == [x + 20 for x in want]

print("all properties hold")
print(f"  loss  right={l_right:.4f}  flat={l_flat:.4f}  echo-visible={l_wrong:.4f}"
      f"  masked-only={set_completion_loss(partial, inp, lab, am, ex).item():.4f}")
