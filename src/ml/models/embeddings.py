"""
Champion Embedding Model.

Neural network for learning champion representations in a latent space.
Champions similar in playstyle, role, and synergy should be close together.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import numpy as np


class ChampionEmbedding(nn.Module):
    """
    Champion embedding model using a combination of:
    - Learned embeddings for champion identity
    - Attribute embeddings for roles, tags, stats
    - Contextual embeddings from draft sequences
    
    Architecture inspired by Word2Vec CBOW and Skip-gram models,
    adapted for champion draft context.
    """
    
    def __init__(
        self,
        num_champions: int,
        embedding_dim: int = 128,
        num_roles: int = 5,
        num_tags: int = 10,
        stat_dim: int = 18,
        dropout: float = 0.1
    ):
        """
        Initialize champion embedding model.
        
        Args:
            num_champions: Total number of champions
            embedding_dim: Dimension of champion embeddings
            num_roles: Number of possible roles (Top, Jungle, Mid, ADC, Support)
            num_tags: Number of champion tags (Fighter, Mage, etc.)
            stat_dim: Dimension of champion base stats
            dropout: Dropout rate
        """
        super().__init__()
        
        self.num_champions = num_champions
        self.embedding_dim = embedding_dim
        
        # Core champion embedding (learnable)
        self.champion_embedding = nn.Embedding(
            num_embeddings=num_champions,
            embedding_dim=embedding_dim,
            padding_idx=0
        )
        
        # Role embedding
        self.role_embedding = nn.Embedding(
            num_embeddings=num_roles + 1,  # +1 for padding
            embedding_dim=32,
            padding_idx=0
        )
        
        # Tag embedding (multi-hot encoded)
        self.tag_projection = nn.Linear(num_tags, 32)
        
        # Stats projection
        self.stats_projection = nn.Sequential(
            nn.Linear(stat_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32)
        )
        
        # Combine all features
        combined_dim = embedding_dim + 32 + 32 + 32  # 224
        
        self.feature_fusion = nn.Sequential(
            nn.Linear(combined_dim, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )
        
        # Context encoder (for draft sequence)
        self.context_encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=8,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True
            ),
            num_layers=3
        )
        
        # Output projection for contrastive learning
        self.output_projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
    
    def forward(
        self,
        champion_ids: torch.Tensor,
        roles: Optional[torch.Tensor] = None,
        tags: Optional[torch.Tensor] = None,
        stats: Optional[torch.Tensor] = None,
        return_sequence: bool = False
    ) -> torch.Tensor:
        """
        Forward pass to get champion embeddings.
        
        Args:
            champion_ids: Champion IDs [batch_size] or [batch_size, seq_len]
            roles: Role indices [batch_size] or [batch_size, seq_len]
            tags: Multi-hot tag encoding [batch_size, num_tags]
            stats: Champion base stats [batch_size, stat_dim]
            return_sequence: If True, return sequence embeddings
            
        Returns:
            Champion embeddings [batch_size, embedding_dim]
        """
        # Get base champion embedding
        champ_emb = self.champion_embedding(champion_ids)
        
        # Handle sequence vs single champion
        is_sequence = champion_ids.dim() > 1
        
        if not is_sequence:
            # Single champion case
            features = [champ_emb]
            
            if roles is not None:
                role_emb = self.role_embedding(roles)
                features.append(role_emb)
            else:
                features.append(torch.zeros(
                    champ_emb.size(0), 32, device=champ_emb.device
                ))
            
            if tags is not None:
                tag_emb = self.tag_projection(tags.float())
                features.append(tag_emb)
            else:
                features.append(torch.zeros(
                    champ_emb.size(0), 32, device=champ_emb.device
                ))
            
            if stats is not None:
                stat_emb = self.stats_projection(stats)
                features.append(stat_emb)
            else:
                features.append(torch.zeros(
                    champ_emb.size(0), 32, device=champ_emb.device
                ))
            
            combined = torch.cat(features, dim=-1)
            output = self.feature_fusion(combined)
            
        else:
            # Sequence case (for context-aware embeddings)
            batch_size, seq_len = champion_ids.shape
            
            # Apply transformer for context
            context_emb = self.context_encoder(champ_emb)
            
            if return_sequence:
                output = context_emb
            else:
                # Pool sequence to single vector
                output = context_emb.mean(dim=1)
        
        return output
    
    def get_embedding(self, champion_id: int) -> torch.Tensor:
        """Get embedding for a single champion (inference mode)."""
        with torch.no_grad():
            ids = torch.tensor([champion_id], dtype=torch.long)
            return self.champion_embedding(ids).squeeze(0)
    
    def get_all_embeddings(self) -> torch.Tensor:
        """Get embeddings for all champions."""
        with torch.no_grad():
            ids = torch.arange(self.num_champions, dtype=torch.long)
            return self.champion_embedding(ids)
    
    def similarity(
        self,
        champion_1: int,
        champion_2: int
    ) -> float:
        """Compute cosine similarity between two champions."""
        with torch.no_grad():
            emb1 = self.get_embedding(champion_1)
            emb2 = self.get_embedding(champion_2)
            return F.cosine_similarity(
                emb1.unsqueeze(0),
                emb2.unsqueeze(0)
            ).item()
    
    def most_similar(
        self,
        champion_id: int,
        top_k: int = 10,
        exclude_self: bool = True
    ) -> list[Tuple[int, float]]:
        """Find most similar champions to a given champion."""
        with torch.no_grad():
            target_emb = self.get_embedding(champion_id)
            all_emb = self.get_all_embeddings()
            
            similarities = F.cosine_similarity(
                target_emb.unsqueeze(0),
                all_emb
            )
            
            if exclude_self:
                similarities[champion_id] = -float('inf')
            
            top_indices = similarities.argsort(descending=True)[:top_k]
            
            return [
                (idx.item(), similarities[idx].item())
                for idx in top_indices
            ]


class ChampionEmbeddingContrastive(nn.Module):
    """
    Contrastive learning wrapper for champion embeddings.
    
    Uses InfoNCE loss to learn:
    - Champions that appear together in winning drafts are similar (positive pairs)
    - Champions that counter each other are dissimilar (hard negatives)
    """
    
    def __init__(
        self,
        embedding_model: ChampionEmbedding,
        temperature: float = 0.07
    ):
        super().__init__()
        self.embedding = embedding_model
        self.temperature = temperature
    
    def forward(
        self,
        anchor_ids: torch.Tensor,
        positive_ids: torch.Tensor,
        negative_ids: torch.Tensor,
        anchor_roles: Optional[torch.Tensor] = None,
        anchor_tags: Optional[torch.Tensor] = None,
        anchor_stats: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute contrastive loss.
        
        Args:
            anchor_ids: Anchor champion IDs [batch_size]
            positive_ids: Positive pair IDs [batch_size]
            negative_ids: Negative pair IDs [batch_size, num_negatives]
            
        Returns:
            Loss tensor and metrics dict
        """
        # Get embeddings
        anchor_emb = self.embedding(anchor_ids, anchor_roles, anchor_tags, anchor_stats)
        positive_emb = self.embedding(positive_ids)
        
        # Project for contrastive learning
        anchor_proj = self.embedding.output_projection(anchor_emb)
        positive_proj = self.embedding.output_projection(positive_emb)
        
        # Normalize
        anchor_proj = F.normalize(anchor_proj, dim=-1)
        positive_proj = F.normalize(positive_proj, dim=-1)
        
        # Positive similarity
        pos_sim = torch.sum(anchor_proj * positive_proj, dim=-1) / self.temperature
        
        # Negative similarities
        batch_size, num_negatives = negative_ids.shape
        negative_emb = self.embedding(negative_ids.view(-1))
        negative_proj = self.embedding.output_projection(negative_emb)
        negative_proj = F.normalize(negative_proj, dim=-1)
        negative_proj = negative_proj.view(batch_size, num_negatives, -1)
        
        neg_sim = torch.bmm(
            negative_proj,
            anchor_proj.unsqueeze(-1)
        ).squeeze(-1) / self.temperature
        
        # InfoNCE loss
        logits = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
        
        loss = F.cross_entropy(logits, labels)
        
        # Metrics
        with torch.no_grad():
            accuracy = (logits.argmax(dim=-1) == 0).float().mean()
            avg_pos_sim = pos_sim.mean() * self.temperature
            avg_neg_sim = neg_sim.mean() * self.temperature
        
        metrics = {
            'loss': loss.item(),
            'accuracy': accuracy.item(),
            'avg_pos_similarity': avg_pos_sim.item(),
            'avg_neg_similarity': avg_neg_sim.item()
        }
        
        return loss, metrics


class ChampionEmbeddingWithContext(nn.Module):
    """
    Context-aware champion embeddings using Transformer.
    
    Given a partial draft sequence, predicts:
    - Next optimal pick
    - Synergy with existing picks
    - Counter value against enemy team
    """
    
    def __init__(
        self,
        num_champions: int,
        embedding_dim: int = 128,
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_len: int = 10,  # 5 picks per team
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.num_champions = num_champions
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        
        # Champion embedding
        self.champion_embedding = nn.Embedding(
            num_champions + 2,  # +2 for padding and mask tokens
            embedding_dim,
            padding_idx=0
        )
        self.mask_token_id = num_champions + 1
        
        # Side embedding (blue=1, red=2)
        self.side_embedding = nn.Embedding(3, embedding_dim, padding_idx=0)
        
        # Position embedding
        self.position_embedding = nn.Embedding(max_seq_len, embedding_dim)
        
        # Draft phase embedding
        self.phase_embedding = nn.Embedding(4, embedding_dim)  # 4 phases
        
        # Transformer encoder
        self.transformer = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=num_heads,
                dim_feedforward=embedding_dim * 4,
                dropout=dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True  # Pre-norm for better training
            ),
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
            enable_nested_tensor=False
        )
        
        # Prediction heads
        self.pick_predictor = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 2, num_champions)
        )
        
        self.synergy_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.GELU(),
            nn.Linear(embedding_dim, 1),
            nn.Sigmoid()
        )
        
        self.win_probability_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
                if module.padding_idx is not None:
                    module.weight.data[module.padding_idx].zero_()
    
    def forward(
        self,
        champion_ids: torch.Tensor,
        side_ids: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        phase_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Forward pass.
        
        Args:
            champion_ids: Champion IDs [batch, seq_len]
            side_ids: Side indicators [batch, seq_len] (1=blue, 2=red)
            positions: Pick order positions [batch, seq_len]
            phase_ids: Draft phase indicators [batch]
            attention_mask: Mask for padding [batch, seq_len]
            
        Returns:
            Dictionary with predictions
        """
        batch_size, seq_len = champion_ids.shape
        device = champion_ids.device
        
        # Build embeddings
        champ_emb = self.champion_embedding(champion_ids)
        side_emb = self.side_embedding(side_ids)
        
        if positions is None:
            positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embedding(positions)
        
        # Combine embeddings
        x = champ_emb + side_emb + pos_emb
        
        if phase_ids is not None:
            phase_emb = self.phase_embedding(phase_ids).unsqueeze(1)
            x = x + phase_emb
        
        # Create attention mask for transformer
        if attention_mask is not None:
            # Convert to float mask (0 for attend, -inf for ignore)
            src_key_padding_mask = ~attention_mask.bool()
        else:
            src_key_padding_mask = None
        
        # Apply transformer
        hidden = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        
        # Pool hidden states
        if attention_mask is not None:
            # Masked mean pooling
            mask_expanded = attention_mask.unsqueeze(-1).float()
            sum_hidden = (hidden * mask_expanded).sum(dim=1)
            pooled = sum_hidden / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            pooled = hidden.mean(dim=1)
        
        # Predictions
        pick_logits = self.pick_predictor(hidden[:, -1])  # Predict from last position
        win_prob = self.win_probability_head(pooled).squeeze(-1)
        
        return {
            'hidden_states': hidden,
            'pooled': pooled,
            'pick_logits': pick_logits,
            'win_probability': win_prob
        }
    
    def predict_next_pick(
        self,
        champion_ids: torch.Tensor,
        side_ids: torch.Tensor,
        available_champions: Optional[torch.Tensor] = None,
        top_k: int = 5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict next optimal pick.
        
        Args:
            champion_ids: Current draft sequence
            side_ids: Side for each pick
            available_champions: Mask of available champions
            top_k: Number of recommendations
            
        Returns:
            Top-k champion IDs and their scores
        """
        with torch.no_grad():
            outputs = self.forward(champion_ids, side_ids)
            logits = outputs['pick_logits']
            
            # Mask unavailable champions
            if available_champions is not None:
                logits = logits.masked_fill(~available_champions, float('-inf'))
            
            probs = F.softmax(logits, dim=-1)
            top_probs, top_ids = probs.topk(top_k, dim=-1)
            
            return top_ids, top_probs
