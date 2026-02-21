"""
EES Transformer V2: Dual-Path Architecture.

Key design changes from V1:
1. Tissue classifier NEVER sees tissue embedding (solves circular evaluation issue)
2. MLM branch still uses tissue conditioning (valid design)
3. Shared encoder for gene representations

Architecture:
    Gene Embeddings → Shared Encoder (4 layers)
                         ↓
           ┌─────────────┴─────────────┐
           ↓                           ↓
    Tissue Encoder (2 layers)    [+ Tissue Embedding]
           ↓                           ↓
    Tissue Head                  MLM Encoder (4 layers)
           ↓                           ↓
    Predict Tissue               MLM Head
    (from genes only!)           (tissue-conditioned)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass


@dataclass
class EESV2Config:
    """Configuration for EES Transformer V2."""
    vocab_size: int = 53423
    num_tissues: int = 54
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_attention_heads: int = 12

    # Layer distribution for dual-path architecture
    num_shared_layers: int = 4      # Shared gene encoder
    num_tissue_layers: int = 2      # Tissue classification branch
    num_mlm_layers: int = 4         # MLM branch

    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    layer_norm_eps: float = 1e-6
    pad_token_id: int = 0

    # Contrastive learning
    contrastive_dim: int = 128

    # Attention extraction
    output_attentions: bool = False


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with optional attention weight output."""

    def __init__(self, config: EESV2Config):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size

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

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        if attention_mask is not None:
            extended_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            extended_mask = (1.0 - extended_mask.float()) * -10000.0
            attention_scores = attention_scores + extended_mask

        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs_dropped = self.dropout(attention_probs)

        context_layer = torch.matmul(attention_probs_dropped, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        context_layer = context_layer.view(
            context_layer.size(0), context_layer.size(1), self.all_head_size
        )

        hidden_states = self.dense(context_layer)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + residual)

        if output_attentions:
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
    """Single transformer layer."""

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


class TransformerEncoder(nn.Module):
    """Stack of transformer layers."""

    def __init__(self, config: EESV2Config, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerLayer(config) for _ in range(num_layers)
        ])

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        all_attentions = []

        for layer in self.layers:
            hidden_states, attn_weights = layer(
                hidden_states, attention_mask, output_attentions
            )
            if output_attentions and attn_weights is not None:
                all_attentions.append(attn_weights)

        return hidden_states, all_attentions


class EESTransformerV2(nn.Module):
    """
    EES Transformer V2: Dual-Path Architecture.

    Key design:
    - Shared encoder processes gene embeddings (NO tissue)
    - Tissue classifier branch: NEVER sees tissue embedding
    - MLM branch: gets tissue embedding ADDED after shared encoder

    This solves the circular evaluation issue in V1:
    - V1: Tissue given as input → Classifier predicts same tissue (circular!)
    - V2: Tissue classifier only sees gene representations (fair!)
    """

    def __init__(self, config: EESV2Config):
        super().__init__()
        self.config = config

        # Gene token embeddings (NO positional encoding - permutation invariant)
        self.token_embeddings = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id
        )

        # Tissue embeddings (only used for MLM branch)
        self.tissue_embeddings = nn.Embedding(
            config.num_tissues,
            config.hidden_size
        )

        # Embedding normalization
        self.embedding_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.embedding_dropout = nn.Dropout(config.hidden_dropout_prob)

        # ========== SHARED ENCODER ==========
        # Processes gene embeddings only (no tissue)
        self.shared_encoder = TransformerEncoder(config, config.num_shared_layers)

        # ========== TISSUE CLASSIFICATION BRANCH ==========
        # NEVER receives tissue embedding - this is the key fix!
        self.tissue_encoder = TransformerEncoder(config, config.num_tissue_layers)
        self.tissue_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(config.hidden_size, config.num_tissues)
        )

        # ========== MLM BRANCH ==========
        # Receives tissue embedding (valid design)
        self.mlm_encoder = TransformerEncoder(config, config.num_mlm_layers)
        self.mlm_head = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps),
            nn.Linear(config.hidden_size, config.vocab_size)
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
        """Mean-pooled representation over non-padding tokens."""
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
        Forward pass with dual-path architecture.

        Args:
            input_ids: Gene token IDs (batch, seq_len)
            attention_mask: Attention mask (batch, seq_len)
            labels: MLM labels (batch, seq_len), -100 for non-masked
            tissue_labels: Tissue class indices (batch,) - used for MLM conditioning only!
            return_contrastive: Whether to return contrastive embeddings
            output_attentions: Whether to return attention weights

        Returns:
            Dictionary with:
            - tissue_logits: Tissue prediction from GENE ONLY (fair!)
            - mlm_logits: MLM prediction (tissue-conditioned)
            - tissue_loss: Tissue classification loss
            - mlm_loss: MLM loss
            - pooled: Pooled gene representation (from tissue branch)
            - attentions: Attention weights (if requested)
        """
        batch_size, seq_len = input_ids.shape

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        # ========== GENE EMBEDDINGS (shared) ==========
        gene_embeddings = self.token_embeddings(input_ids)
        gene_embeddings = self.embedding_norm(gene_embeddings)
        gene_embeddings = self.embedding_dropout(gene_embeddings)

        # ========== SHARED ENCODER ==========
        # Process genes only - NO tissue input
        shared_hidden, shared_attentions = self.shared_encoder(
            gene_embeddings, attention_mask, output_attentions
        )

        # ========== TISSUE CLASSIFICATION BRANCH ==========
        # NEVER sees tissue embedding - this is the fix!
        tissue_hidden, tissue_attentions = self.tissue_encoder(
            shared_hidden, attention_mask, output_attentions
        )
        tissue_pooled = self.get_pooled_output(tissue_hidden, attention_mask)
        tissue_logits = self.tissue_head(tissue_pooled)

        # ========== MLM BRANCH ==========
        # Add tissue embedding (valid design - conditioning MLM on tissue)
        if tissue_labels is not None:
            # During training: use true tissue labels
            tissue_emb = self.tissue_embeddings(tissue_labels).unsqueeze(1)
            mlm_input = shared_hidden + tissue_emb
        else:
            # During inference: use predicted tissue
            pred_tissue = tissue_logits.argmax(dim=-1)
            tissue_emb = self.tissue_embeddings(pred_tissue).unsqueeze(1)
            mlm_input = shared_hidden + tissue_emb

        mlm_hidden, mlm_attentions = self.mlm_encoder(
            mlm_input, attention_mask, output_attentions
        )
        mlm_logits = self.mlm_head(mlm_hidden)

        # ========== BUILD OUTPUT ==========
        result = {
            'tissue_logits': tissue_logits,
            'mlm_logits': mlm_logits,
            'pooled': tissue_pooled,
            'logits': mlm_logits,  # Backward compatibility
        }

        # Tissue classification loss
        if tissue_labels is not None:
            tissue_loss = F.cross_entropy(tissue_logits, tissue_labels)
            result['tissue_loss'] = tissue_loss

        # MLM loss
        if labels is not None:
            mlm_loss = F.cross_entropy(
                mlm_logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100
            )
            result['mlm_loss'] = mlm_loss
            result['loss'] = mlm_loss

        # Contrastive embeddings (from tissue branch - gene-only representations)
        if return_contrastive:
            contrastive_emb = self.contrastive_head(tissue_pooled)
            contrastive_emb = F.normalize(contrastive_emb, p=2, dim=-1)
            result['contrastive_emb'] = contrastive_emb

        # Attention weights
        if output_attentions:
            result['shared_attentions'] = shared_attentions
            result['tissue_attentions'] = tissue_attentions
            result['mlm_attentions'] = mlm_attentions

        return result

    def get_attention_matrix(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tissue_labels: Optional[torch.Tensor] = None,
        branch: str = 'mlm',
        layer_idx: int = -1,
        head_reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Extract attention matrix for analysis.

        Args:
            input_ids: Gene token IDs
            attention_mask: Attention mask
            tissue_labels: Tissue labels (optional, used if branch='mlm')
            branch: Which branch to get attention from ('shared', 'tissue', 'mlm')
            layer_idx: Which layer (-1 = last)
            head_reduction: How to combine heads ('mean', 'max', 'none')

        Returns:
            Attention matrix
        """
        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tissue_labels=tissue_labels,
            output_attentions=True
        )

        if branch == 'shared':
            attentions = outputs['shared_attentions']
        elif branch == 'tissue':
            attentions = outputs['tissue_attentions']
        else:  # mlm
            attentions = outputs['mlm_attentions']

        if layer_idx < 0:
            layer_idx = len(attentions) + layer_idx
        attn = attentions[layer_idx]

        if head_reduction == 'mean':
            attn = attn.mean(dim=1)
        elif head_reduction == 'max':
            attn = attn.max(dim=1)[0]

        return attn


def create_ees_v2_model(
    vocab_size: int,
    num_tissues: int,
    model_size: str = 'large',
    output_attentions: bool = False,
    **kwargs
) -> EESTransformerV2:
    """
    Create EES Transformer V2 model.

    Args:
        vocab_size: Size of gene+state token vocabulary
        num_tissues: Number of tissue classes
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
            'num_tissue_layers': 1,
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
