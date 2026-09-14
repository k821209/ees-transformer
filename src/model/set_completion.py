"""Set-completion objective for the EES generative branch.

THE TASK. A pseudo-bulk's EES sentence is the set of genes at the extremes of
its expression profile. We show the model part of that set and ask for the rest.

WHY NOT A PER-POSITION OBJECTIVE. The encoder has no positional encoding and the
dataset reshuffles token order at every access, so the masked positions of a
sentence are exchangeable: each carries the same input embedding and the same
visible context, and they emit one distribution between them. A per-position
loss would supply the same gradient at every one of them, and a per-position
accuracy would score one prediction repeated across positions -- with EES tokens
unique inside a sentence, at most one such position could be right.

THE TARGET IS EVERY UNSEEN MEMBER, not only the positions that were masked.
A sentence longer than the model input is cut to a window each epoch, and the
tokens left outside that window are members of the set the model has not been
shown. Treating them as negatives tells the model a gene is absent when it is
present; treating them as targets asks the question the data can answer.

The difference is not cosmetic. With the target restricted to the masked
positions, a truncated sentence poses an underdetermined question -- name the
153 members that happened to land in this window, out of the 6,217 you have not
seen -- and nothing in the input distinguishes them, so the attainable recall@M
falls to 0.313 on average for the 30% of sentences that are truncated, and to
0.025 in the worst case. Making the target every unseen member restores it to 1.

WHAT IS NOT SCORED. Visible tokens leave the loss rather than counting as
negatives: a visible gene *is* a member of the set, and training the model to
deny it would teach it to deny the data. Genes absent from the sentence
altogether are the negatives.

POSITIVE WEIGHT. Positives are outnumbered by roughly 500 to 1, so they carry a
weight. Because the target now varies from about 20 members to 6,000, a fixed
weight would let one long sentence push 55 times as hard as a short one; the
weight is therefore set per sentence as `pos_mass / |H|`, which holds each
sentence's total positive gradient equal regardless of how much of its set is
hidden.
"""

from typing import Dict, Optional

import torch
import torch.nn.functional as F

# Token ids below this are [PAD]/[MASK]/[UNK]/[CLS]/[SEP]; never genes.
NUM_SPECIAL_TOKENS = 5

# Total positive weight per sentence. 3390 = 113 x 30 keeps a median-length
# sentence at the weight the pos_weight sweep selected, so the sweep's result
# carries over and only the long sentences change.
DEFAULT_POS_MASS = 3390.0


def build_set_targets(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    vocab_size: int,
    extra_ids: Optional[torch.Tensor] = None,
    num_special: int = NUM_SPECIAL_TOKENS,
):
    """Per-sentence target set and loss mask, from tensors the dataset provides.

        hidden  = labels[labels != -100]            masked inside the window
        extra   = extra_ids                         members cut off by the window
        visible = input_ids at real, unmasked positions

    target = hidden + extra; weight = 0 on visible and on the special tokens.

    `extra_ids` is padded with -1. Correct only when masking uses mask_prob=1.0:
    under BERT's 80/10/10 the keep-original positions would appear in
    `input_ids` as themselves, so a hidden token would also read as visible and
    then be dropped from the loss -- the answer deleted from its own objective.
    """
    batch = input_ids.size(0)
    device = input_ids.device
    hidden = labels != -100

    # Index 0 is [PAD], never a gene, so it parks the entries that should not be
    # written; the column is cleared afterwards with the other special tokens.
    target = torch.zeros(batch, vocab_size, device=device)
    idx = torch.where(hidden, labels, torch.zeros_like(labels))
    target.scatter_(1, idx, hidden.to(target.dtype))

    if extra_ids is not None and extra_ids.numel():
        keep = extra_ids >= 0
        eidx = torch.where(keep, extra_ids, torch.zeros_like(extra_ids))
        target.scatter_(1, eidx, keep.to(target.dtype))

    weight = torch.ones(batch, vocab_size, device=device)
    visible = (attention_mask == 1) & (~hidden)
    vidx = torch.where(visible, input_ids, torch.zeros_like(input_ids))
    weight.scatter_(1, vidx, 0.0)

    target[:, :num_special] = 0.0
    weight[:, :num_special] = 0.0
    return target, weight


def set_completion_loss(
    set_logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    extra_ids: Optional[torch.Tensor] = None,
    pos_mass: float = DEFAULT_POS_MASS,
    num_special: int = NUM_SPECIAL_TOKENS,
) -> torch.Tensor:
    """Binary cross-entropy over the vocabulary, once per sentence.

    `set_logits` is (batch, vocab): ONE distribution per sentence, not one per
    position. Pooling before the head is what makes this cheap -- per-position
    logits would be (batch, length, vocab), 5.2 GB per GPU at batch 20 against
    5 MB here -- and it is exact, since the masked positions are exchangeable.

    The positive weight is folded into the element weights rather than passed as
    `pos_weight`, because it has to vary per sentence and `pos_weight` broadcasts
    over classes only. The two are algebraically identical: weighting a positive
    element by lambda is the same as scaling its term by lambda.
    """
    vocab_size = set_logits.size(1)
    target, weight = build_set_targets(
        input_ids, labels, attention_mask, vocab_size, extra_ids, num_special
    )
    n_pos = target.sum(dim=1, keepdim=True).clamp(min=1.0)
    lam = pos_mass / n_pos                       # (batch, 1)
    weight = weight * torch.where(target > 0, lam, torch.ones_like(lam))
    return F.binary_cross_entropy_with_logits(set_logits, target, weight=weight)


@torch.no_grad()
def set_recall_at_m(
    set_logits: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    extra_ids: Optional[torch.Tensor] = None,
    num_special: int = NUM_SPECIAL_TOKENS,
) -> Dict[str, float]:
    """recall@M with visible tokens removed from contention, M = |target|.

    Because the number of guesses equals the number of answers, precision and
    recall coincide and a perfect model scores 1. M now varies from about 20 to
    6,000 across sentences, so a blind draw does not score equally on all of
    them; report the random baseline alongside rather than reading recall@M as
    comparable between a short sentence and a truncated one.
    """
    vocab_size = set_logits.size(1)
    target, weight = build_set_targets(
        input_ids, labels, attention_mask, vocab_size, extra_ids, num_special
    )
    scores = set_logits.masked_fill(weight == 0, float("-inf"))

    recalls, randoms = [], []
    for b in range(set_logits.size(0)):
        m = int(target[b].sum().item())
        if m == 0:
            continue
        n_cand = int((weight[b] > 0).sum().item())
        top = scores[b].topk(min(m, n_cand)).indices
        recalls.append(target[b, top].sum().item() / m)
        randoms.append(min(1.0, m / max(n_cand, 1)))

    if not recalls:
        return {"recall_at_m": 0.0, "random_at_m": 0.0, "n": 0}
    return {
        "recall_at_m": sum(recalls) / len(recalls),
        "random_at_m": sum(randoms) / len(randoms),
        "n": len(recalls),
    }


def pool_masked_positions(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Collapse the masked positions of each sentence to one vector.

    Those positions already hold the same representation, so the mean is one of
    them; it is taken rather than an arbitrary pick only so the result stays
    defined when the invariance is approximate, which it is after
    finite-precision accumulation. Sentences with nothing masked fall back to the
    mean over all positions, which keeps the batch shape rather than dropping
    rows.
    """
    scored = (labels != -100).unsqueeze(-1).to(hidden_states.dtype)
    denom = scored.sum(dim=1)
    empty = (denom.squeeze(-1) == 0)
    pooled = (hidden_states * scored).sum(dim=1) / denom.clamp(min=1e-9)
    if empty.any():
        pooled[empty] = hidden_states[empty].mean(dim=1)
    return pooled
