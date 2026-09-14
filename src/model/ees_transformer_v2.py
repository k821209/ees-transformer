"""
EES Transformer V2: Dual-Path Architecture for Fair Tissue Classification.

Key improvement over V1:
- Tissue classifier NEVER sees tissue embedding (fixes circular evaluation)
- MLM branch still uses tissue conditioning (valid design)
- Shared encoder learns general gene expression patterns
- Separate branches specialize for each task

Architecture:
    Gene Embeddings -> Shared Encoder (N layers)
                         |
           +-------------+-------------+
           |                           |
    Tissue Encoder (M layers)    [+ Tissue Embedding]
           |                           |
    Tissue Head                  MLM Encoder (K layers)
           |                           |
    Predict Tissue               MLM Head
    (from genes only!)           (tissue-conditioned)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .set_completion import pool_masked_positions, set_completion_loss
import math
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass


@dataclass
class EESV2Config:
    """Configuration for EES Transformer V2 Dual-Path model."""
    vocab_size: int = 70000
    num_tissues: int = 57
    hidden_size: int = 768
    num_attention_heads: int = 12
    intermediate_size: int = 3072
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 4096
    layer_norm_eps: float = 1e-6
    pad_token_id: int = 0
    contrastive_dim: int = 128
    output_attentions: bool = False
    # Dual-path layer distribution
    num_shared_layers: int = 4
    num_tissue_layers: int = 2
    num_mlm_layers: int = 4


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with optional attention weight output."""

    def __init__(self, config: EESV2Config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.output_attentions = config.output_attentions

        self.query = nn.Linear(config.hidden_size, self.all_head_size)
        self.key = nn.Linear(config.hidden_size, self.all_head_size)
        self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_length, _ = x.size()
        x = x.view(batch_size, seq_length, self.num_attention_heads, self.attention_head_size)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        residual = hidden_states

        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))

        want_weights = output_attentions or self.output_attentions

        if want_weights:
            # Materialising the score matrix is the only way to hand back the
            # per-pair weights the co-activation extraction reads, so this path
            # stays for analysis. It costs O(L^2) memory: at 12 heads and
            # L = 4,096 that is 33 GB of activations per layer against 1.7 GB
            # for the fused kernel, which is why training does not use it.
            attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
            attention_scores = attention_scores / math.sqrt(self.attention_head_size)

            if attention_mask is not None:
                extended_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_mask = (1.0 - extended_mask.to(attention_scores.dtype)) * -10000.0
                attention_scores = attention_scores + extended_mask

            attention_probs = F.softmax(attention_scores, dim=-1)
            context_layer = torch.matmul(self.dropout(attention_probs), value_layer)
        else:
            # Fused attention: same function, never forms the L x L matrix.
            # A key-side boolean mask keeps padding out; no sentence is entirely
            # padding, so no query row is fully masked and no NaN arises.
            attn_mask = None
            if attention_mask is not None:
                attn_mask = attention_mask.bool().unsqueeze(1).unsqueeze(2)
            context_layer = F.scaled_dot_product_attention(
                query_layer, key_layer, value_layer,
                attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            attention_probs = None

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(
            context_layer.size(0), context_layer.size(1), self.all_head_size
        )

        hidden_states = self.dense(context_layer)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + residual)

        if want_weights:
            return hidden_states, attention_probs
        return hidden_states, None


class FeedForward(nn.Module):
    """Feed-forward network with residual connection."""

    def __init__(self, config: EESV2Config):
        super().__init__()
        self.dense1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.dense2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.activation = nn.GELU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.dense1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.dense2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + residual)
        return hidden_states


class TransformerLayer(nn.Module):
    """Single transformer layer with optional attention output."""

    def __init__(self, config: EESV2Config):
        super().__init__()
        self.attention = MultiHeadSelfAttention(config)
        self.feed_forward = FeedForward(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        hidden_states, attn_weights = self.attention(
            hidden_states, attention_mask, output_attentions
        )
        hidden_states = self.feed_forward(hidden_states)
        return hidden_states, attn_weights


class EESTransformerV2(nn.Module):
    """
    EES Transformer V2 with Dual-Path Architecture.

    Key design:
    - Shared encoder processes gene embeddings (NO tissue information)
    - Tissue branch: separate encoder -> tissue classifier (NEVER sees tissue embedding)
    - MLM branch: tissue embedding added -> separate encoder -> MLM head
    - NO positional encoding (permutation invariant for genes)

    This ensures tissue classification accuracy is FAIR (based on gene expression only),
    while MLM predictions remain tissue-conditioned.
    """

    def __init__(self, config: EESV2Config):
        super().__init__()
        self.config = config

        # Gene token embeddings - NO position embeddings
        self.token_embeddings = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id
        )

        # Tissue embeddings - only used in MLM branch
        self.tissue_embeddings = nn.Embedding(
            config.num_tissues,
            config.hidden_size
        )

        # Embedding norm and dropout
        self.embedding_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.embedding_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        # Shared encoder layers (no tissue information)
        self.shared_layers = nn.ModuleList([
            TransformerLayer(config)
            for _ in range(config.num_shared_layers)
        ])

        # Tissue branch layers (still no tissue information)
        self.tissue_branch_layers = nn.ModuleList([
            TransformerLayer(config)
            for _ in range(config.num_tissue_layers)
        ])

        # MLM branch layers (tissue-conditioned)
        self.mlm_branch_layers = nn.ModuleList([
            TransformerLayer(config)
            for _ in range(config.num_mlm_layers)
        ])

        # Layer norm for tissue embedding fusion in MLM branch
        self.mlm_fusion_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        # MLM head
        self.mlm_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
            nn.Linear(config.hidden_size, config.vocab_size)
        )

        # Tissue classification head (operates on tissue branch output)
        self.tissue_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.num_tissues)
        )

        # Contrastive projection head (from tissue branch - expression only)
        self.contrastive_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.contrastive_dim)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def get_pooled_output(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Mean-pooled representation (masked positions excluded)."""
        mask = attention_mask.unsqueeze(-1).float()
        sum_hidden = (hidden_states * mask).sum(dim=1)
        num_tokens = mask.sum(dim=1).clamp(min=1e-9)
        return sum_hidden / num_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        tissue_labels: Optional[torch.Tensor] = None,
        return_contrastive: bool = False,
        output_attentions: bool = False,
        set_completion: bool = False,
        set_pos_weight: float = 100.0,
        extra_ids: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with dual-path architecture.

        Args:
            input_ids: Gene token IDs (batch, seq_len)
            attention_mask: Attention mask (batch, seq_len)
            labels: MLM labels (batch, seq_len), -100 for non-masked
            tissue_labels: Tissue class indices (batch,)
            return_contrastive: Whether to return contrastive embeddings
            output_attentions: Whether to return attention weights

        Returns:
            Dictionary with mlm_logits, tissue_logits, losses, etc.
        """
        batch_size, seq_len = input_ids.shape

        if attention_mask is None:
            attention_mask = (input_ids != self.config.pad_token_id).long()

        # === Gene embeddings (NO tissue info) ===
        gene_embeddings = self.token_embeddings(input_ids)
        hidden_states = self.embedding_norm(gene_embeddings)
        hidden_states = self.embedding_dropout(hidden_states)

        # === Shared encoder (NO tissue info) ===
        shared_attentions = [] if output_attentions else None
        for layer in self.shared_layers:
            hidden_states, attn_weights = layer(
                hidden_states, attention_mask, output_attentions
            )
            if output_attentions and attn_weights is not None:
                shared_attentions.append(attn_weights)

        # Save shared output for both branches
        shared_output = hidden_states

        # === TISSUE BRANCH (NO tissue embedding - FAIR!) ===
        tissue_hidden = shared_output
        tissue_attentions = [] if output_attentions else None
        for layer in self.tissue_branch_layers:
            tissue_hidden, attn_weights = layer(
                tissue_hidden, attention_mask, output_attentions
            )
            if output_attentions and attn_weights is not None:
                tissue_attentions.append(attn_weights)

        # Tissue classification from pooled expression-only representation
        tissue_pooled = self.get_pooled_output(tissue_hidden, attention_mask)
        tissue_logits = self.tissue_head(tissue_pooled)

        # === MLM BRANCH (with tissue conditioning) ===
        mlm_hidden = shared_output
        if tissue_labels is not None:
            tissue_emb = self.tissue_embeddings(tissue_labels)  # (batch, hidden)
            tissue_emb = tissue_emb.unsqueeze(1)  # (batch, 1, hidden)
            mlm_hidden = self.mlm_fusion_norm(mlm_hidden + tissue_emb)

        mlm_attentions = [] if output_attentions else None
        for layer in self.mlm_branch_layers:
            mlm_hidden, attn_weights = layer(
                mlm_hidden, attention_mask, output_attentions
            )
            if output_attentions and attn_weights is not None:
                mlm_attentions.append(attn_weights)

        # MLM prediction (tissue-conditioned).
        #
        # Set-completion mode collapses the masked positions to ONE vector
        # before the head. The encoder has no positional encoding and the
        # dataset reshuffles token order every access, so those positions
        # already hold the same representation -- the per-position logits
        # are ~1,024 copies of one distribution, 5.2 GB per GPU at batch 20
        # to carry 5 MB of information.
        if set_completion:
            pooled_mlm = (pool_masked_positions(mlm_hidden, labels)
                          if labels is not None
                          else self.get_pooled_output(mlm_hidden, attention_mask))
            set_logits = self.mlm_head(pooled_mlm)   # (batch, vocab)
            mlm_logits = None
        else:
            set_logits = None
            mlm_logits = self.mlm_head(mlm_hidden)

        # === Build result ===
        result = {
            'set_logits': set_logits,
            'mlm_logits': mlm_logits,
            'tissue_logits': tissue_logits,
            'tissue_pooled': tissue_pooled,
            'logits': mlm_logits,  # Backward compatibility
        }

        # MLM loss
        if labels is not None:
            if set_completion:
                mlm_loss = set_completion_loss(
                    set_logits, input_ids, labels, attention_mask,
                    extra_ids=extra_ids, pos_mass=set_pos_weight
                )
            else:
                mlm_loss = F.cross_entropy(
                    mlm_logits.view(-1, self.config.vocab_size),
                    labels.view(-1),
                    ignore_index=-100
                )
            result['mlm_loss'] = mlm_loss
            result['loss'] = mlm_loss

        # Tissue classification loss
        if tissue_labels is not None:
            tissue_loss = F.cross_entropy(tissue_logits, tissue_labels)
            result['tissue_loss'] = tissue_loss

        # Contrastive embeddings (from tissue branch - expression only)
        if return_contrastive:
            contrastive_emb = self.contrastive_head(tissue_pooled)
            contrastive_emb = F.normalize(contrastive_emb, p=2, dim=-1)
            result['contrastive_emb'] = contrastive_emb

        # Attention weights
        if output_attentions:
            result['shared_attentions'] = shared_attentions
            result['tissue_attentions'] = tissue_attentions
            result['mlm_attentions'] = mlm_attentions
            # Combined attentions list for backward compatibility
            result['attentions'] = (shared_attentions or []) + (tissue_attentions or [])

        return result

    def get_attention_matrix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tissue_labels: Optional[torch.Tensor] = None,
        layer_idx: int = -1,
        head_reduction: str = 'mean',
        branch: str = 'tissue'
    ) -> torch.Tensor:
        """
        Extract attention matrix for gene regulation network inference.

        Args:
            input_ids: Gene token IDs (batch, seq_len)
            attention_mask: Attention mask (batch, seq_len)
            tissue_labels: Tissue class indices (batch,) - only needed for mlm branch
            layer_idx: Which layer's attention to use (-1 = last layer)
            head_reduction: How to combine heads ('mean', 'max', 'none')
            branch: Which branch attention to use ('tissue', 'mlm', 'shared')

        Returns:
            Attention matrix (batch, seq_len, seq_len) or
            (batch, num_heads, seq_len, seq_len) if head_reduction='none'
        """
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tissue_labels=tissue_labels,
            output_attentions=True
        )

        if branch == 'tissue':
            attentions = (outputs.get('shared_attentions', []) or []) + \
                         (outputs.get('tissue_attentions', []) or [])
        elif branch == 'mlm':
            attentions = (outputs.get('shared_attentions', []) or []) + \
                         (outputs.get('mlm_attentions', []) or [])
        elif branch == 'shared':
            attentions = outputs.get('shared_attentions', []) or []
        else:
            attentions = outputs.get('attentions', []) or []

        if not attentions:
            raise ValueError(f"No attention weights available for branch '{branch}'")

        if layer_idx < 0:
            layer_idx = len(attentions) + layer_idx
        attn = attentions[layer_idx]  # (batch, heads, seq, seq)

        if head_reduction == 'mean':
            attn = attn.mean(dim=1)
        elif head_reduction == 'max':
            attn = attn.max(dim=1)[0]

        return attn

    def infer_regulation_network(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tissue_labels: Optional[torch.Tensor],
        token_to_gene: Dict[int, str],
        threshold: float = 0.1,
        layer_idx: int = -1,
        branch: str = 'tissue'
    ) -> List[Tuple[str, str, float]]:
        """
        Infer gene regulation network from attention patterns.

        Args:
            input_ids: Gene token IDs (1, seq_len) - single sample
            attention_mask: Attention mask (1, seq_len)
            tissue_labels: Tissue class index (1,)
            token_to_gene: Mapping from token ID to gene name
            threshold: Minimum attention weight to consider
            layer_idx: Which layer's attention to use
            branch: Which branch ('tissue' or 'mlm')

        Returns:
            List of (source_gene, target_gene, attention_weight) tuples
        """
        assert input_ids.shape[0] == 1, "Use single sample for GRN inference"

        attn = self.get_attention_matrix(
            input_ids, attention_mask, tissue_labels,
            layer_idx=layer_idx, head_reduction='mean', branch=branch
        )
        attn = attn.squeeze(0).cpu().numpy()

        mask = attention_mask.squeeze(0).cpu().numpy()
        ids = input_ids.squeeze(0).cpu().numpy()

        edges = []
        seq_len = int(mask.sum())

        for i in range(seq_len):
            for j in range(seq_len):
                if i == j:
                    continue

                weight = attn[i, j]
                if weight < threshold:
                    continue

                source_token = int(ids[j])
                target_token = int(ids[i])

                source_gene = token_to_gene.get(source_token, f'token_{source_token}')
                target_gene = token_to_gene.get(target_token, f'token_{target_token}')

                edges.append((source_gene, target_gene, float(weight)))

        edges.sort(key=lambda x: -x[2])
        return edges


def create_ees_v2_model(
    vocab_size: int,
    num_tissues: int,
    model_size: str = 'large',
    output_attentions: bool = False,
    **kwargs
) -> EESTransformerV2:
    """
    Create EES Transformer V2 with Dual-Path Architecture.

    Args:
        vocab_size: Size of gene+state token vocabulary
        num_tissues: Number of tissue/cell type classes
        model_size: 'small', 'medium', or 'large'
        output_attentions: Whether to output attention weights by default

    Returns:
        EESTransformerV2 model
    """
    configs = {
        'small': {
            'hidden_size': 256,
            'num_attention_heads': 4,
            'intermediate_size': 1024,
            'num_shared_layers': 2,
            'num_tissue_layers': 1,
            'num_mlm_layers': 2,
        },
        'medium': {
            'hidden_size': 512,
            'num_attention_heads': 8,
            'intermediate_size': 2048,
            'num_shared_layers': 3,
            'num_tissue_layers': 2,
            'num_mlm_layers': 3,
        },
        'large': {
            'hidden_size': 768,
            'num_attention_heads': 12,
            'intermediate_size': 3072,
            'num_shared_layers': 4,
            'num_tissue_layers': 2,
            'num_mlm_layers': 4,
        }
    }

    if model_size not in configs:
        raise ValueError(f"Unknown model_size: {model_size}")

    config = EESV2Config(
        vocab_size=vocab_size,
        num_tissues=num_tissues,
        output_attentions=output_attentions,
        **configs[model_size],
        **kwargs
    )

    return EESTransformerV2(config)


def nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.5
) -> torch.Tensor:
    """NT-Xent loss for contrastive learning."""
    batch_size = z1.shape[0]
    device = z1.device

    z = torch.cat([z1, z2], dim=0)
    sim = torch.mm(z, z.t()) / temperature

    mask = torch.eye(2 * batch_size, device=device).bool()
    sim.masked_fill_(mask, -float('inf'))

    labels = torch.cat([
        torch.arange(batch_size, 2 * batch_size, device=device),
        torch.arange(0, batch_size, device=device)
    ])

    return F.cross_entropy(sim, labels)
