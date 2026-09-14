"""
EES Transformer with Tissue-Conditioned MLM (Option B: Tissue Embedding Addition).

Key features:
1. Tissue embedding is ADDED to gene embeddings before attention
2. MLM predictions are conditioned on tissue context
3. Attention weights can be extracted for gene regulation network inference

Architecture:
    Gene tokens + Tissue embedding → Encoder (with attention tracking) → MLM Head

For gene regulation networks:
    - Self-attention between genes captures co-regulation patterns
    - Tissue conditioning means attention is tissue-specific
    - Can extract attention matrices to infer gene-gene relationships
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass


@dataclass
class EESTissueConditionedConfig:
    """Configuration for Tissue-Conditioned EES Transformer."""
    vocab_size: int = 70000
    num_tissues: int = 57
    hidden_size: int = 512
    num_hidden_layers: int = 6
    num_attention_heads: int = 8
    intermediate_size: int = 2048
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 4096  # Not used for positional encoding
    layer_norm_eps: float = 1e-6
    pad_token_id: int = 0
    # Contrastive learning
    contrastive_dim: int = 128
    # Attention extraction
    output_attentions: bool = False


class MultiHeadSelfAttentionWithOutput(nn.Module):
    """Multi-head self-attention that can output attention weights for regulation network."""

    def __init__(self, config: EESTissueConditionedConfig):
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
        """Reshape for multi-head attention."""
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

        # QKV projections
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))

        # Attention scores
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        # Apply attention mask
        if attention_mask is not None:
            extended_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_mask = (1.0 - extended_mask.float()) * -10000.0
            attention_scores = attention_scores + extended_mask

        # Softmax and dropout
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs_dropped = self.dropout(attention_probs)

        # Context
        context_layer = torch.matmul(attention_probs_dropped, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(
            context_layer.size(0), context_layer.size(1), self.all_head_size
        )

        # Output projection
        hidden_states = self.dense(context_layer)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + residual)

        # Return attention weights if requested (for regulation network)
        if output_attentions or self.output_attentions:
            return hidden_states, attention_probs
        return hidden_states, None


class FeedForward(nn.Module):
    """Feed-forward network."""

    def __init__(self, config: EESTissueConditionedConfig):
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


class TransformerLayerWithAttention(nn.Module):
    """Transformer layer that can output attention weights."""

    def __init__(self, config: EESTissueConditionedConfig):
        super().__init__()
        self.attention = MultiHeadSelfAttentionWithOutput(config)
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


class EESTransformerTissueConditioned(nn.Module):
    """
    EES Transformer with Tissue-Conditioned MLM (Option B).

    Key design:
    - Tissue embedding is ADDED to each gene token embedding
    - MLM predictions are conditioned on tissue context
    - Attention weights can be extracted for gene regulation networks
    - NO positional encoding (permutation invariant for genes)

    For regulation network inference:
    - Call forward with output_attentions=True
    - Use get_attention_matrix() to extract aggregated attention
    - Attention[i,j] indicates how gene i "attends to" gene j
    """

    def __init__(self, config: EESTissueConditionedConfig):
        super().__init__()
        self.config = config

        # Gene token embeddings - NO position embeddings
        self.token_embeddings = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id
        )

        # Tissue embeddings - will be added to gene embeddings
        self.tissue_embeddings = nn.Embedding(
            config.num_tissues,
            config.hidden_size
        )

        # Layer norm and dropout after embedding fusion
        self.embedding_dropout = nn.Dropout(config.hidden_dropout_prob)
        self.embedding_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        # Transformer layers with attention output capability
        self.layers = nn.ModuleList([
            TransformerLayerWithAttention(config)
            for _ in range(config.num_hidden_layers)
        ])

        # MLM head
        self.mlm_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
            nn.Linear(config.hidden_size, config.vocab_size)
        )

        # Tissue classification head (for auxiliary supervision)
        self.tissue_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.num_tissues)
        )

        # Contrastive projection head
        self.contrastive_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, config.contrastive_dim)
        )

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Initialize weights."""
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
        """Get mean-pooled representation."""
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
        output_attentions: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with tissue-conditioned MLM.

        Args:
            input_ids: Gene token IDs (batch, seq_len)
            attention_mask: Attention mask (batch, seq_len)
            labels: MLM labels (batch, seq_len), -100 for non-masked
            tissue_labels: Tissue class indices (batch,)
            return_contrastive: Whether to return contrastive embeddings
            output_attentions: Whether to return attention weights (for GRN)

        Returns:
            Dictionary with:
            - mlm_logits: MLM prediction logits (tissue-conditioned!)
            - tissue_logits: Tissue prediction logits
            - pooled: Pooled representation
            - mlm_loss: MLM loss (if labels provided)
            - tissue_loss: Tissue loss (if tissue_labels provided)
            - contrastive_emb: Contrastive embeddings (if return_contrastive)
            - attentions: List of attention weights per layer (if output_attentions)
        """
        batch_size, seq_len = input_ids.shape

        # Gene token embeddings
        gene_embeddings = self.token_embeddings(input_ids)  # (batch, seq, hidden)

        # Tissue embeddings - broadcast to all positions
        if tissue_labels is not None:
            tissue_emb = self.tissue_embeddings(tissue_labels)  # (batch, hidden)
            tissue_emb = tissue_emb.unsqueeze(1)  # (batch, 1, hidden)

            # ADD tissue embedding to gene embeddings (Option B)
            # This conditions all gene representations on tissue context
            hidden_states = gene_embeddings + tissue_emb
        else:
            hidden_states = gene_embeddings

        hidden_states = self.embedding_norm(hidden_states)
        hidden_states = self.embedding_dropout(hidden_states)

        # Collect attention weights if requested
        all_attentions = [] if output_attentions else None

        # Transformer layers
        for layer in self.layers:
            hidden_states, attn_weights = layer(
                hidden_states, attention_mask, output_attentions
            )
            if output_attentions and attn_weights is not None:
                all_attentions.append(attn_weights)

        # MLM logits (now tissue-conditioned!)
        mlm_logits = self.mlm_head(hidden_states)

        # Pooled representation
        pooled = self.get_pooled_output(hidden_states, attention_mask)

        # Tissue logits
        tissue_logits = self.tissue_head(pooled)

        result = {
            'mlm_logits': mlm_logits,
            'tissue_logits': tissue_logits,
            'pooled': pooled,
            'logits': mlm_logits,  # Backward compatibility
        }

        # MLM loss
        if labels is not None:
            mlm_loss = F.cross_entropy(
                mlm_logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100
            )
            result['mlm_loss'] = mlm_loss
            result['loss'] = mlm_loss

        # Tissue loss
        if tissue_labels is not None:
            tissue_loss = F.cross_entropy(tissue_logits, tissue_labels)
            result['tissue_loss'] = tissue_loss

        # Contrastive embeddings
        if return_contrastive:
            contrastive_emb = self.contrastive_head(pooled)
            contrastive_emb = F.normalize(contrastive_emb, p=2, dim=-1)
            result['contrastive_emb'] = contrastive_emb

        # Attention weights for regulation network
        if output_attentions:
            result['attentions'] = all_attentions

        return result

    def get_attention_matrix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tissue_labels: torch.Tensor,
        layer_idx: int = -1,
        head_reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Extract attention matrix for gene regulation network inference.

        Args:
            input_ids: Gene token IDs (batch, seq_len)
            attention_mask: Attention mask (batch, seq_len)
            tissue_labels: Tissue class indices (batch,)
            layer_idx: Which layer's attention to use (-1 = last layer)
            head_reduction: How to combine attention heads ('mean', 'max', 'none')

        Returns:
            Attention matrix (batch, seq_len, seq_len) or
            (batch, num_heads, seq_len, seq_len) if head_reduction='none'

        Usage for GRN:
            attention[i,j] = how much gene i attends to gene j
            High attention suggests gene j influences gene i's prediction
            This is tissue-specific because tissue embedding was added
        """
        # Forward pass with attention output
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tissue_labels=tissue_labels,
            output_attentions=True
        )

        # Get attention from specified layer
        attentions = outputs['attentions']
        if layer_idx < 0:
            layer_idx = len(attentions) + layer_idx
        attn = attentions[layer_idx]  # (batch, heads, seq, seq)

        # Reduce heads
        if head_reduction == 'mean':
            attn = attn.mean(dim=1)  # (batch, seq, seq)
        elif head_reduction == 'max':
            attn = attn.max(dim=1)[0]  # (batch, seq, seq)
        # else: keep all heads

        return attn

    def infer_regulation_network(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tissue_labels: torch.Tensor,
        token_to_gene: Dict[int, str],
        threshold: float = 0.1,
        layer_idx: int = -1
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

        Returns:
            List of (source_gene, target_gene, attention_weight) tuples
            where attention_weight indicates regulatory strength

        Note: This is a simplified approach. For robust GRN inference,
        average over multiple samples and compare across tissues.
        """
        assert input_ids.shape[0] == 1, "Use single sample for GRN inference"

        # Get attention matrix
        attn = self.get_attention_matrix(
            input_ids, attention_mask, tissue_labels,
            layer_idx=layer_idx, head_reduction='mean'
        )
        attn = attn.squeeze(0).cpu().numpy()  # (seq, seq)

        # Get valid positions (non-padding, non-mask)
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

                # Get gene names (token_id -> gene)
                source_token = int(ids[j])
                target_token = int(ids[i])

                source_gene = token_to_gene.get(source_token, f'token_{source_token}')
                target_gene = token_to_gene.get(target_token, f'token_{target_token}')

                # attention[i,j] means token i attends to token j
                # interpretation: j regulates/influences i
                edges.append((source_gene, target_gene, float(weight)))

        # Sort by weight
        edges.sort(key=lambda x: -x[2])

        return edges


def create_ees_tissue_conditioned_model(
    vocab_size: int,
    num_tissues: int,
    model_size: str = 'medium',
    output_attentions: bool = False,
    **kwargs
) -> EESTransformerTissueConditioned:
    """
    Create Tissue-Conditioned EES Transformer.

    Args:
        vocab_size: Size of gene+state token vocabulary
        num_tissues: Number of tissue classes
        model_size: 'small', 'medium', or 'large'
        output_attentions: Whether to output attention weights by default

    Returns:
        EESTransformerTissueConditioned model
    """
    configs = {
        'small': {
            'hidden_size': 256,
            'num_hidden_layers': 4,
            'num_attention_heads': 4,
            'intermediate_size': 1024,
        },
        'medium': {
            'hidden_size': 512,
            'num_hidden_layers': 6,
            'num_attention_heads': 8,
            'intermediate_size': 2048,
        },
        'large': {
            'hidden_size': 768,
            'num_hidden_layers': 8,
            'num_attention_heads': 12,
            'intermediate_size': 3072,
        }
    }

    if model_size not in configs:
        raise ValueError(f"Unknown model_size: {model_size}")

    config = EESTissueConditionedConfig(
        vocab_size=vocab_size,
        num_tissues=num_tissues,
        output_attentions=output_attentions,
        **configs[model_size],
        **kwargs
    )

    return EESTransformerTissueConditioned(config)


def nt_xent_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.5
) -> torch.Tensor:
    """
    NT-Xent loss for contrastive learning.
    """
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
