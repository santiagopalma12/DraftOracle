"""
Synergy and Counter Prediction Models.

Neural network models for predicting:
- Champion pair synergy scores
- Counter matchup advantages
- Role-specific interactions
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List
import math


class SynergyPredictionModel(nn.Module):
    """
    Neural network for predicting champion synergy scores.
    
    Uses champion embeddings and interaction features to predict
    how well two champions work together when on the same team.
    
    Architecture:
    - Shared champion encoder
    - Bilinear interaction layer
    - Role-aware attention
    - Final synergy score prediction
    """
    
    def __init__(
        self,
        num_champions: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_roles: int = 5,
        num_tags: int = 12,  # Fighter, Mage, etc.
        dropout: float = 0.1,
        pretrained_embeddings: Optional[torch.Tensor] = None
    ):
        super().__init__()
        
        self.num_champions = num_champions
        self.embedding_dim = embedding_dim
        
        # Champion embeddings
        if pretrained_embeddings is not None:
            self.champion_embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings,
                freeze=False,
                padding_idx=0
            )
        else:
            self.champion_embedding = nn.Embedding(
                num_champions + 1,
                embedding_dim,
                padding_idx=0
            )
        
        # Role embeddings
        self.role_embedding = nn.Embedding(num_roles + 1, 32, padding_idx=0)
        
        # Tag encoder (multi-hot to dense)
        self.tag_encoder = nn.Sequential(
            nn.Linear(num_tags, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # Combine champion features
        combined_dim = embedding_dim + 32 + 32  # champ + role + tags
        
        self.champion_encoder = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        # Bilinear interaction (captures pairwise interactions)
        self.bilinear = nn.Bilinear(embedding_dim, embedding_dim, hidden_dim)
        
        # Symmetric interaction (order-independent)
        self.symmetric_interaction = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # Role compatibility matrix (learnable)
        self.role_compatibility = nn.Parameter(
            torch.randn(num_roles, num_roles) * 0.1
        )
        
        # Final prediction
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),  # +1 for role compat
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh()  # Output in [-1, 1]
        )
        
        # Confidence head
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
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
            elif isinstance(module, nn.Bilinear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def encode_champion(
        self,
        champion_id: torch.Tensor,
        role_id: Optional[torch.Tensor] = None,
        tags: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Encode a single champion with all features."""
        batch_size = champion_id.size(0)
        device = champion_id.device
        
        champ_emb = self.champion_embedding(champion_id)
        
        if role_id is not None:
            role_emb = self.role_embedding(role_id)
        else:
            role_emb = torch.zeros(batch_size, 32, device=device)
        
        if tags is not None:
            tag_emb = self.tag_encoder(tags.float())
        else:
            tag_emb = torch.zeros(batch_size, 32, device=device)
        
        combined = torch.cat([champ_emb, role_emb, tag_emb], dim=-1)
        return self.champion_encoder(combined)
    
    def forward(
        self,
        champion_1_id: torch.Tensor,
        champion_2_id: torch.Tensor,
        role_1: Optional[torch.Tensor] = None,
        role_2: Optional[torch.Tensor] = None,
        tags_1: Optional[torch.Tensor] = None,
        tags_2: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Predict synergy between two champions.
        
        Args:
            champion_1_id: First champion ID [batch]
            champion_2_id: Second champion ID [batch]
            role_1: Role of first champion [batch]
            role_2: Role of second champion [batch]
            tags_1: Tags of first champion [batch, num_tags]
            tags_2: Tags of second champion [batch, num_tags]
            
        Returns:
            Dictionary with synergy_score, confidence, embeddings
        """
        # Encode both champions
        enc_1 = self.encode_champion(champion_1_id, role_1, tags_1)
        enc_2 = self.encode_champion(champion_2_id, role_2, tags_2)
        
        # Bilinear interaction
        bilinear_out = self.bilinear(enc_1, enc_2)
        
        # Symmetric interaction (order doesn't matter)
        # Sort embeddings for consistency
        concat_forward = torch.cat([enc_1, enc_2], dim=-1)
        concat_backward = torch.cat([enc_2, enc_1], dim=-1)
        symmetric = (
            self.symmetric_interaction(concat_forward) +
            self.symmetric_interaction(concat_backward)
        ) / 2
        
        # Role compatibility
        batch_size = champion_1_id.size(0)
        device = champion_1_id.device
        
        if role_1 is not None and role_2 is not None:
            # Index into compatibility matrix
            role_compat = self.role_compatibility[role_1 - 1, role_2 - 1].unsqueeze(-1)
        else:
            role_compat = torch.zeros(batch_size, 1, device=device)
        
        # Combine all features
        combined = torch.cat([bilinear_out, symmetric, role_compat], dim=-1)
        
        # Predict synergy
        synergy_score = self.predictor(combined).squeeze(-1)
        
        # Predict confidence
        confidence = self.confidence_head(
            torch.cat([bilinear_out, symmetric], dim=-1)
        ).squeeze(-1)
        
        return {
            'synergy_score': synergy_score,
            'confidence': confidence,
            'champion_1_embedding': enc_1,
            'champion_2_embedding': enc_2
        }
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute training loss.
        
        Args:
            outputs: Model outputs
            targets: Ground truth synergy scores [-1, 1]
            weights: Optional sample weights
            
        Returns:
            Loss tensor
        """
        predictions = outputs['synergy_score']
        
        # Weighted MSE loss
        mse = (predictions - targets) ** 2
        
        if weights is not None:
            mse = mse * weights
        
        return mse.mean()


class CounterPredictionModel(nn.Module):
    """
    Neural network for predicting counter matchup scores.
    
    Given two champions in opposing lanes, predicts:
    - Overall counter score
    - Phase-specific advantages (early/mid/late)
    - Key interaction factors
    
    Architecture:
    - Separate encoders for champion and counter perspective
    - Asymmetric interaction modeling (order matters)
    - Lane-specific attention
    - Multi-output prediction
    """
    
    def __init__(
        self,
        num_champions: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_roles: int = 5,
        dropout: float = 0.1,
        pretrained_embeddings: Optional[torch.Tensor] = None
    ):
        super().__init__()
        
        self.num_champions = num_champions
        self.embedding_dim = embedding_dim
        
        # Separate embeddings for different perspectives
        if pretrained_embeddings is not None:
            self.champion_embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings.clone(),
                freeze=False,
                padding_idx=0
            )
            self.counter_embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings.clone(),
                freeze=False,
                padding_idx=0
            )
        else:
            self.champion_embedding = nn.Embedding(
                num_champions + 1,
                embedding_dim,
                padding_idx=0
            )
            self.counter_embedding = nn.Embedding(
                num_champions + 1,
                embedding_dim,
                padding_idx=0
            )
        
        # Role embedding
        self.role_embedding = nn.Embedding(num_roles + 1, 64, padding_idx=0)
        
        # Champion attribute encoder
        self.attribute_encoder = nn.Sequential(
            nn.Linear(20, 64),  # Stats, scaling, etc.
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # Interaction modeling
        combined_dim = embedding_dim + 64 + 32
        
        self.champion_transform = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.counter_transform = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        # Attention for key interactions
        self.interaction_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Phase-specific encoders
        self.early_encoder = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64)
        )
        
        self.mid_encoder = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64)
        )
        
        self.late_encoder = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64)
        )
        
        # Final predictions
        self.counter_head = nn.Sequential(
            nn.Linear(64 * 3 + embedding_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh()  # [-1, 1]
        )
        
        self.early_head = nn.Linear(64, 1)
        self.mid_head = nn.Linear(64, 1)
        self.late_head = nn.Linear(64, 1)
        
        # Explanation factors (what makes this a counter)
        self.factor_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 8)  # 8 factor scores
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        champion_id: torch.Tensor,
        counter_id: torch.Tensor,
        role: torch.Tensor,
        champion_attrs: Optional[torch.Tensor] = None,
        counter_attrs: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Predict counter matchup.
        
        Args:
            champion_id: Champion being played [batch]
            counter_id: Potential counter pick [batch]
            role: Lane role [batch]
            champion_attrs: Champion attributes [batch, 20]
            counter_attrs: Counter attributes [batch, 20]
            
        Returns:
            Dictionary with counter_score, phase_advantages, factors
        """
        batch_size = champion_id.size(0)
        device = champion_id.device
        
        # Get base embeddings
        champ_emb = self.champion_embedding(champion_id)
        counter_emb = self.counter_embedding(counter_id)
        role_emb = self.role_embedding(role)
        
        # Process attributes
        if champion_attrs is not None:
            champ_attr = self.attribute_encoder(champion_attrs)
        else:
            champ_attr = torch.zeros(batch_size, 32, device=device)
        
        if counter_attrs is not None:
            counter_attr = self.attribute_encoder(counter_attrs)
        else:
            counter_attr = torch.zeros(batch_size, 32, device=device)
        
        # Transform with role context
        champ_combined = torch.cat([champ_emb, role_emb, champ_attr], dim=-1)
        counter_combined = torch.cat([counter_emb, role_emb, counter_attr], dim=-1)
        
        champ_trans = self.champion_transform(champ_combined)
        counter_trans = self.counter_transform(counter_combined)
        
        # Interaction via attention
        # Stack for attention (treat as 2-element sequence)
        stacked = torch.stack([champ_trans, counter_trans], dim=1)
        attended, attn_weights = self.interaction_attention(
            stacked, stacked, stacked
        )
        
        champ_attended = attended[:, 0]
        counter_attended = attended[:, 1]
        
        # Phase-specific analysis
        matchup = torch.cat([champ_attended, counter_attended], dim=-1)
        
        early_feat = self.early_encoder(matchup)
        mid_feat = self.mid_encoder(matchup)
        late_feat = self.late_encoder(matchup)
        
        # Final predictions
        all_features = torch.cat([
            early_feat, mid_feat, late_feat,
            champ_attended, counter_attended
        ], dim=-1)
        
        counter_score = self.counter_head(all_features).squeeze(-1)
        early_advantage = torch.tanh(self.early_head(early_feat).squeeze(-1))
        mid_advantage = torch.tanh(self.mid_head(mid_feat).squeeze(-1))
        late_advantage = torch.tanh(self.late_head(late_feat).squeeze(-1))
        
        # Explanation factors
        factors = torch.sigmoid(self.factor_head(matchup))
        
        return {
            'counter_score': counter_score,
            'early_advantage': early_advantage,
            'mid_advantage': mid_advantage,
            'late_advantage': late_advantage,
            'factors': factors,
            'attention_weights': attn_weights,
            'champion_encoding': champ_attended,
            'counter_encoding': counter_attended
        }
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        phase_weight: float = 0.3
    ) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss.
        
        Args:
            outputs: Model outputs
            targets: Ground truth values
            phase_weight: Weight for phase-specific losses
            
        Returns:
            Dictionary with loss components
        """
        # Main counter score loss
        counter_loss = F.mse_loss(
            outputs['counter_score'],
            targets['counter_score']
        )
        
        losses = {'counter_loss': counter_loss}
        total_loss = counter_loss
        
        # Phase losses (if labels available)
        if 'early_advantage' in targets:
            early_loss = F.mse_loss(
                outputs['early_advantage'],
                targets['early_advantage']
            )
            total_loss = total_loss + phase_weight * early_loss
            losses['early_loss'] = early_loss
        
        if 'mid_advantage' in targets:
            mid_loss = F.mse_loss(
                outputs['mid_advantage'],
                targets['mid_advantage']
            )
            total_loss = total_loss + phase_weight * mid_loss
            losses['mid_loss'] = mid_loss
        
        if 'late_advantage' in targets:
            late_loss = F.mse_loss(
                outputs['late_advantage'],
                targets['late_advantage']
            )
            total_loss = total_loss + phase_weight * late_loss
            losses['late_loss'] = late_loss
        
        losses['total_loss'] = total_loss
        return losses


class FullDraftEvaluator(nn.Module):
    """
    Evaluates complete draft compositions.
    
    Combines synergy and counter models to provide
    a comprehensive draft analysis.
    """
    
    def __init__(
        self,
        synergy_model: SynergyPredictionModel,
        counter_model: CounterPredictionModel,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.synergy_model = synergy_model
        self.counter_model = counter_model
        
        embedding_dim = synergy_model.embedding_dim
        
        # Aggregate team synergies
        self.synergy_aggregator = nn.Sequential(
            nn.Linear(10, 64),  # 10 pairs per team
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # Aggregate lane matchups
        self.matchup_aggregator = nn.Sequential(
            nn.Linear(5 * 4, 64),  # 5 lanes, 4 values each
            nn.ReLU(),
            nn.Linear(64, 32)
        )
        
        # Final evaluation
        self.evaluator = nn.Sequential(
            nn.Linear(32 + 32 + 32 + 32, hidden_dim),  # synergies + matchups
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(
        self,
        blue_champions: torch.Tensor,
        red_champions: torch.Tensor,
        blue_roles: torch.Tensor,
        red_roles: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Evaluate complete draft.
        
        Args:
            blue_champions: [batch, 5] champion IDs
            red_champions: [batch, 5] champion IDs
            blue_roles: [batch, 5] role IDs
            red_roles: [batch, 5] role IDs
            
        Returns:
            Win probability and component scores
        """
        batch_size = blue_champions.size(0)
        device = blue_champions.device
        
        # Compute all blue team synergies (10 pairs)
        blue_synergies = []
        for i in range(5):
            for j in range(i + 1, 5):
                syn = self.synergy_model(
                    blue_champions[:, i],
                    blue_champions[:, j],
                    blue_roles[:, i],
                    blue_roles[:, j]
                )['synergy_score']
                blue_synergies.append(syn)
        blue_synergies = torch.stack(blue_synergies, dim=-1)
        
        # Same for red team
        red_synergies = []
        for i in range(5):
            for j in range(i + 1, 5):
                syn = self.synergy_model(
                    red_champions[:, i],
                    red_champions[:, j],
                    red_roles[:, i],
                    red_roles[:, j]
                )['synergy_score']
                red_synergies.append(syn)
        red_synergies = torch.stack(red_synergies, dim=-1)
        
        # Compute lane matchups (5 lanes)
        matchups = []
        for i in range(5):
            counter = self.counter_model(
                blue_champions[:, i],
                red_champions[:, i],
                blue_roles[:, i]
            )
            matchups.extend([
                counter['counter_score'],
                counter['early_advantage'],
                counter['mid_advantage'],
                counter['late_advantage']
            ])
        matchups = torch.stack(matchups, dim=-1)
        
        # Aggregate
        blue_syn_agg = self.synergy_aggregator(blue_synergies)
        red_syn_agg = self.synergy_aggregator(red_synergies)
        matchup_agg = self.matchup_aggregator(matchups)
        
        # Combine and predict
        combined = torch.cat([
            blue_syn_agg,
            red_syn_agg,
            matchup_agg,
            blue_syn_agg - red_syn_agg  # Synergy difference
        ], dim=-1)
        
        win_prob = self.evaluator(combined).squeeze(-1)
        
        return {
            'win_probability': win_prob,
            'blue_synergy': blue_synergies.mean(dim=-1),
            'red_synergy': red_synergies.mean(dim=-1),
            'synergy_difference': blue_synergies.mean(dim=-1) - red_synergies.mean(dim=-1)
        }
